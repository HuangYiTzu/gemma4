# Residual 三次加法介面（給整合者）

日期：2026-11-10（任務 K）　程式：`hls/residual/`　狀態：**C-sim 通過、csynth 通過；cosim、上板未做**

## 一層的時序（HF `Gemma4TextDecoderLayer.forward`）

```
r_in (INT16 @F=7)
 ├─ input_layernorm → attention → post_attention_layernorm → attn (INT24 @F=7)
 │
 ① A(r_in, attn, mlp=任意合法 buffer, has_mlp=0) → tap = acc1 = r_in + attn
 │      └─ pre_feedforward_layernorm(acc1) → gate/up → down → post_feedforward_layernorm → mlp (INT24 @F=7)
 ② A(r_in, attn, mlp, has_mlp=1)                  → tap = acc2 = r_in + attn + mlp
 │      └─ PLE gate(acc2) → … → post_per_layer_input_norm → ple (INT24 @F=7)
 ③ B(acc2, ple, layer_idx)                         → r_out = sat16(((acc2 + ple) × M[layer] + 2^15) >> 16)
                                                      （× layer_scalar，Q0.16，round half-up）
```

layer_scalar 只在最後乘一次。acc1、acc2 都是寬值，不捨入、不夾位。

## 函式

```cpp
void residual_addA(const hid16_t r_in[1536], const delta24_t attn[1536], const delta24_t mlp[1536],
                   int has_mlp, tap32_t tap_out[1536]);   // tap32_t = ap_int<32>（2026-11-28）
void residual_addB(const acc2_t acc2[1536], const delta24_t ple[1536], int layer_idx, hid16_t r_out[1536]);
```

| 型別 | 定義 | 格式 |
|---|---|---|
| `hid16_t` | `ap_int<16>` | stored residual，INT16 @ F=7 |
| `delta24_t` | `ap_int<24>` | post-norm 輸出，INT24 @ F=7 |
| `acc2_t` | `ap_int<26>` | tap 的值域，@ F=7（`TAP_F`）；addB 的 acc2 輸入 port 型別 |
| `tap32_t` | `ap_int<32>` | addA 的 `tap_out` port 型別：acc2_t 符號擴展的 int32（2026-11-28） |

### 記憶體格式（2026-11-28 修正，hw_emu 發現）

- **`tap_out`（addA）與 `y_out`（#8 post_per_layer_input_norm）為符號擴展的 int32**：port 型別是 `ap_int<32>`
  （`tap32_t` / `delta24_sx32_t`），kernel 內由 `acc2_t` / `delta24_t` 明確符號擴展後寫出，Host 可直接當 int32 讀。
  - 原因：m_axi 對非 2 的冪位寬（`ap_int<26>`、`ap_int<24>`）寫進 32-bit 欄位時，RTL **不保證**高位符號擴展
    （低 N bit 正確，負數的高位可能不是 1）。C-sim / sw_emu 看不到，只能在 hw_emu 或上板由 Host 讀回檢查。
  - 內部累加器 / 運算不變（addA 仍為 `acc2_t` 累加），輸出數值與修改前逐位元相同。
- **其他 `ap_int<24>` 輸出（post_attention_layernorm、post_feedforward_layernorm 的 `y_out`）高位不保證符號擴展**，
  下游（addA 的 attn / mlp、Host）**須只取低 24 bit**（以 `ap_int<24>` 讀，或 Host 端 `(v << 8) >> 8`）。
- 輸入 port 不變：addA 的 attn / mlp（`delta24_t`）、addB 的 acc2（`acc2_t`）/ ple（`delta24_t`）都只讀低位元，
  接上述 int32 或非擴展的 buffer 都正確。
- pre_feedforward_layernorm（`hls/pre_ffn/`）的 `acc1_in` 以 `ap_int<26>`（`pfn_acc1_t`）讀，只取低 26 bit，修正前後都正確。

**A 的兩種呼叫**

| | has_mlp = 0（第一次） | has_mlp = 1（第二次） |
|---|---|---|
| tap_out | **acc1** = r_in + attn | **acc2** = r_in + attn + mlp |
| 給誰 | pre_feedforward_layernorm（MLP 分支的輸入） | PLE gate 與 B |
| 範圍 | \|acc1\| ≤ 2¹⁵ + 2²³ | \|acc2\| ≤ 2¹⁵ + 2²⁴ |

- **mlp 指標規則**：has_mlp = 0 時 mlp 仍會被讀（為了維持 m_axi burst），**必須傳合法位址**，內容不影響結果。主機端可直接傳 attn 或任何同大小的 buffer。
- has_mlp = 1 的結果與加旗標前的 A 逐位元相同。
- 無 PLE 的層：B 的 ple 傳全 0。
- bundle：A 為 gmemA0～3（r_in、attn、mlp、tap_out 各一），B 為 gmemB0～2。

## 實測範圍（WikiText-2 4 × 512 token，硬體忠實路徑）

- acc1：max \|acc1\| = 18,204（142.2，layer 0），16-bit 有號，0 個超出 INT16。樣本小（acc2 在 40 chunk 量到 607.1），**acc1 是否縮成 INT16 尚未決定**，目前 pre_feedforward 的輸入用 `acc2_t`，不夾位。
- acc2：max \|acc2\| = 77,703（607.1，layer 14，40 chunk），18-bit 有號。

## 驗證

- has_mlp = 1：全部既有向量（1,681 + 35 邊界）的 tap_out SHA256 與修改前相同；A+B 與單段 kernel 1,681 / 1,681；35 層串接 mismatch 0。
- has_mlp = 0：隨機 140、邊界 245、真實 2,240 筆，acc1 / 兩次呼叫的 acc2 / B 輸出全部逐位元相同；突變（忽略 has_mlp、acc1 夾 INT16）都抓到。
- csynth（xcu280-fsvh2892-2L-e，5 ns）：A 為 3.650 ns、II = 1、latency 1,680、DSP 0、LUT 34,505、FF 22,687、BRAM 0、URAM 0，4 個 bundle 都有 burst。
- 2026-11-28 符號擴展修正後（2022.1 重跑）：A 的 FF 22,687 → 23,251（+564，tap_out 32-bit 寫出路徑），其餘（clock、II、latency、DSP、LUT、BRAM、URAM）不變；B 完全不變。C-sim 全部回歸 0 mismatch。

## 測試

`hls/build_csim.sh residual2`（A+B 回歸）、`residual_hasmlp`（has_mlp 測試）、`chain`（35 層串接）。
