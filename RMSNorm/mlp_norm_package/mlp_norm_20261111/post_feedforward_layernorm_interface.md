# post_feedforward_layernorm 硬體介面（方案 Q / SRQ 版，2026-11-11）

現行版本 = 任務 C（2026-11-03）的 `STEP0_MODE = 1`，任務 E（2026-11-04）把常數表全部改綁 BRAM ROM。程式碼：`rmsnorm/post_feedforward_layernorm_hls.cpp` + `rmsnorm/rmsnorm_kernel.h`。
舊路徑（`-DRMSNORM_POST_LEGACY_STEP0`：Step0 沒有 INT8 夾位、沒有 eps）**不要使用**。

## 1. 介面

```cpp
extern "C" void post_feedforward_layernorm_hls(
    const acc32_t down_proj_mac_out[1536],   // ap_int<32>，m_axi gmemS
    int           layer_idx,                 // 0～34，runtime
    delta24_t     y_out[1536]);              // ap_int<24> @ F=7，m_axi gmemS
```

### 1.1 輸入：down_proj 的 INT32 MAC 原始整數

```
mac[c] = Σ_k x_int8[k] × W_int[c][k]        c = 0..1535，k = 0..D_in−1
```

- **不含** bias、s_in、weight_scale、output scale，**不做任何 requantize**。
- `x_int8` 必須是 `clamp(round_half_even(x / s_in), −128, 127)`，`s_in = mlp.down_proj.input_activation_scale[layer]`。
  也就是 down_proj 的輸入必須落在 s_in 格點上，否則與真實模型的一致率會下降（Step0 的 M 表是用這個 s_in 算的）。
- **D_in = 6,144**（35 層相同；checkpoint `mlp.down_proj.weight` 為 U8 [1536, 3072]，4-bit 每 byte 兩個 → 6,144）。
- 理論上限：|mac| ≤ D_in × 128 × 8 = 6,144 × 128 × 8 = **6,291,456 < 2³¹**，INT32 足夠。tb 的 `mac_theory_max` case 就是 ±這個值。

### 1.2 輸出：delta24_t @ F=7

- 24-bit 有號，F=7（實數 = y / 128），給 RMSNorm/Residual 端的 `residual_addA(r_in, attn, mlp, has_mlp=1, tap_out)` 的 `mlp` 輸入。
- **不可飽和、不可再縮放**，原樣交給 residual。|y| ≤ √1536 × 128 × 2⁷ ≈ 6.4e5 < 2²³，不會溢位；真實資料最大 69,741（layer 14）。

### 1.3 Step0 的 INT8 SRQ 由 RMSNorm 做

真實模型中 down_proj 的輸出會先做 INT8 SRQ（per-tensor `S_out = mlp.down_proj.output_activation_scale`）。**這一步在 RMSNorm 的 Step0 裡做，MLP 端不要再做**，直接把 MAC 原始整數交進來。

## 2. 演算法

```
M[l][n] = round(s_in[l] × weight_scale[l][n] / S_out[l] × 2^34)          // RMSNORM_STEP0_M_SRQ_MLP，M_FRAC = 34
q[n]    = clamp(round_half_even(mac[n] × M[l][n] >> 34), −128, 127)        // Step0 = down_proj 輸出 SRQ
mean_sq = (ms_t)(Σq² × (ms_t)(1/1536)) + eps/S_out²[l]，下限 2^-12          // RMSNORM_EPS_OVER_S2_MLP，eps = 1e-6
inv_rms = fast_inv_unit<ms_t, rsq_t>(mean_sq)                              // F=20
y[n]    = round(q[n] × inv_raw × γ_POST[l][n] / 2^21)                     // γ F=8；21 = 20 + 8 − 7；不飽和
```

- **eps 不可省**：post_feedforward 的 eps/S_out² 最大 0.216，拿掉時真實資料有 2.3% 元素差 1～10 LSB。
- 常數表：
  | 表 | 檔案 | 型別 / 大小 | 綁定 |
  |---|---|---|---|
  | `RMSNORM_STEP0_M_SRQ_MLP[35][1536]` | `rmsnorm_srq_tables.h` | int32，\|M\| 2^24.4～2^30.6 | top 內 `ROM_1P impl=BRAM` |
  | `RMSNORM_EPS_OVER_S2_MLP[35]` | `rmsnorm_srq_tables.h` | uint32，0～3,617,036 | LUT ROM |
  | `RMSNORM_GAMMA_POST[35][1536]` | `rmsnorm_gamma_table.h` | int16，F=8，0～11,648 | `ROM_1P impl=BRAM` |
- 來源：`mlp.down_proj.{input_activation_scale, weight_scale, output_activation_scale}`（checkpoint，`safe_open`）、`post_feedforward_layernorm.weight`。

## 3. 驗證

- C-sim（`tb_post_feedforward_srq.cpp`）對整數 golden（`golden_model/rmsnorm_srq_postnorm_golden.py`）：2,695 cases、35 層、4,139,520 元素 0 mismatch。種類：隨機（真實分布）105、int32 全範圍 35、全零 35、單一非零 140、MAC 極值 105、**真實 MAC 2,240（64 token × 35 層）**、理論 MAC 上限 ±6,291,456 共 35。Step0 單元測試（含 .5 tie）20,000 組 0 mismatch。
- 真實模型（WikiText-2 4 × 512）：Step0 一致率 99.999900%（110 個不一致，全部 .5 臨界 ±1），最差 layer 11 99.99949%。

## 4. 資源（csynth，xcu280-fsvh2892-2L-e，5 ns；引用任務 E 報告 `e_mlp`，未重跑）

| clock | II | latency | DSP | LUT | FF | BRAM_18K（實際） | URAM |
|---|---|---|---|---|---|---|---|
| 4.823 ns | 1 / 1 / 1 | 3,230 | 27（0.30%） | 13,086（1.00%） | 8,339（0.32%） | **162（4.02%）** = M 105 + γ 53 + 緩衝 2 + 2 | **0** |

HLS 報告的 BRAM 估計是 28（大 ROM 只報 16 / 8，偏低，不要引用）。Verilog 無 ram_style 為 ultra 的屬性。
