# pre_feedforward_layernorm 硬體介面（方案 Q，任務 K，2026-11-11）

取代 `rmsnorm_interface.md` §3.6 / 附錄 B 的舊版（舊版已標記作廢；舊 kernel `hls/rmsnorm/pre_feedforward_layernorm_hls` 保留作回歸，未修改）。

## 1. 介面

```cpp
extern "C" void pre_feedforward_layernorm_hls(
    const pfn_acc1_t acc1_in[1536],   // ap_int<26> @ F=7，m_axi gmemS（每元素 32 bit 符號擴展）
    int              layer_idx,       // 0～34，runtime
    pfn_act8_t       y_out[1536]);    // ap_int<8>，m_axi gmemS
```

- **輸入**：acc1 = r_in + attn，即 `residual_addA(r_in, attn, mlp, has_mlp=0, tap_out)` 的 `tap_out`（acc2_t = ap_int<26> @ F=7），可直接接上，不捨入、不夾位。**這一段由 RMSNorm / Residual 端處理，MLP 端不用處理。**
  `has_mlp=0` 時 `mlp` 指標仍會被讀（維持 burst），**必須是合法位址**（規則見 `hls/residual/residual_interface_3add.md`）。
- **輸出**：gate_proj / up_proj 共用的 INT8 code，範圍 **[−128, 127]**（round_half_even 後夾位）。
  實數 = code × s_in[layer]，**s_in = checkpoint `mlp.gate_proj.input_activation_scale`**（與 `up_proj.input_activation_scale` 在 35 層 bit-identical；`data/gate_up_scales.json`）。MLP 負責人已確認使用同一份值。
  **MLP 的 gate_proj / up_proj 直接把 `y_out` 當 INT8 輸入使用，不要再量化**（量化已在這裡做完：round_half_even、夾 [−128, 127]）。
- 重新校準值（`global_max/127`，`--scale-source recalibrated`）只留在產生腳本裡**僅供比較，不交付**。

## 2. 演算法

```
ssq      = Σ x²                                     (ap_uint<61>，精確)
mean_raw = ssq × 10923 + eps_raw[L]                 (F=24；10923 = (ms_t)(1/1536)；eps_raw = 274,878)
mean_raw = min(mean_raw, 2^56−1)；max(mean_raw, 2^12)   (飽和、不繞回；下限 2^-12)
inv_raw  = fast_inv_unit<ms_t, rsq_t>(mean_raw)     (F=20，原樣使用)
code[c]  = clamp(round_half_even(x[c] × inv_raw × C[L][c] >> (20 + C_FRAC[L])), −128, 127)
C[L][c]  = round(γ[L][c] / s_in[L] × 2^C_FRAC[L])   (|C| < 2^31)
```

- 支援範圍：整數 rms < 65,536（實數 512.0）。實測 max |acc1| = 18,204、max rms = 1,368.6（layer 14），餘裕 47 倍；0 個 token 飽和。
- 常數表：`rmsnorm_pre_ffn_table.h` / `.npz`，由 `generate_pre_ffn_tables.py --scale-source checkpoint` 產生（預設）。`PFN_C[35×1536]`（int32，綁 ROM_1P BRAM，不得 URAM）、`PFN_C_FRAC[35]`、`PFN_EPS_RAW[35]`。

### 2.1 min|C| ≥ 2^15 的偏離（已接受）

pre_feedforward 的 γ 層內動態範圍最大約 2^18，32-bit C 無法讓所有通道都 ≥ 2^15。只有以下兩個通道低於 2^15，產生腳本以白名單放行（其他通道出現即失敗），並 assert C 捨入誤差上限 ≤ 2^-10 LSB（實際 ≤ 6 × 10⁻⁴ LSB）：

| layer | 通道 | γ | s_in | C_FRAC | C | \|C\| |
|---|---|---|---|---|---|---|
| 1 | 777 | 0.0022735596 | 0.0827525482 | 20 | 28,809 | 2^14.8 |
| 9 | 1295 | −0.0016708374 | 0.0283792280 | 17 | −7,717 | 2^12.9 |

## 3. 驗證

- C-sim（`tb_pre_ffn.cpp`）：3,080 cases、4,730,880 元素對整數 golden（`golden_model/rmsnorm_pre_ffn_golden.py`）0 mismatch（含 140 筆超出支援範圍的飽和 case）；requant 單元測試 15,750 組（含所有 .5 tie）0 mismatch。8 個突變全部抓到。
- 真實模型（WikiText-2 test 4 × 512，checkpoint scale）：
  - ours vs F=7 control：**99.749%**，全部是 ±1；夾位元素 99.969% 一致。
  - 原因（`analyze_c8a_mismatch.py`）：把 fast_inv_unit 換成精確 1/sqrt → 99.975%；再把 1/1536 換精確 → 99.9999%。錯誤率隨 |code| 上升（0–31：0.18%、32–63：0.64%、64–127：1.17%）。接受為 fast_inv_unit 的已知近似。
  - 與 input_layernorm（99.876%）的差：pre_ffn 的 s_in 較小 → 輸出 |code| 較大 → 同樣的 inv 相對誤差造成較多 ±1 翻轉。

## 4. 資源（csynth，xcu280-fsvh2892-2L-e，5 ns）

| 項目 | pre_ffn | 參考：input_layernorm |
|---|---|---|
| 估計時脈 | 3.650 ns | 3.650 ns |
| latency | 3,243 cycles | 3,244 |
| II（STAGE1 / STAGE3） | 1 / 1 | 1 / 1 |
| DSP | 35 | 34 |
| LUT | 14,145 | 14,664 |
| FF | 9,123 | 9,924 |
| BRAM_18K（實際，ceil(words/512)×ceil(bits/36)） | 109 = `PFN_C` 105（53,760 × 32）+ xbuf 4 | 107 |
| URAM | **0** | 0 |

- HLS 報告的 BRAM 估計是 20（大 ROM 只報 16，偏低，不要引用）。
- `PFN_C_FRAC` 為 LUTROM；`[uram-check]` 通過；Verilog（16 個 .v）內無 ram_style 為 ultra 的屬性。
- RMSNorm 常數表 BRAM 合計：818 − 舊 PRE γ 53 + pre_ffn C 105 = **870 BRAM_18K（U280 4,032 的 21.6%）**，URAM 0。
