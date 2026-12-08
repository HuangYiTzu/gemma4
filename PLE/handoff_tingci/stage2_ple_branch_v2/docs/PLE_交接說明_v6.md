# PLE 交接說明（RMSNorm / Residual v6.0，residual = INT16 @ F=7）

日期：2026-10-30（2026-11-04 更新第 3 節：Step0 改為方案 Q）　狀態：介面已定；post_per_layer_input_norm 新版 C-sim / csynth 通過，cosim 尚未做；標 ⚠️ 的項目尚未解決或尚未驗證。

## 1. 格式總表

| 位置 | 格式 |
|---|---|
| 每層輸出的 residual（傳給下一層） | INT16 @ F=7（real = int × 2⁻⁷），1536 元素 / token |
| 三個 post-norm 的輸出 delta | 24-bit 有號 @ F=7（`delta24_t`），實測至少需 18-bit，之後可能縮小 |
| residual 內部累加器 | 26-bit 有號（INT16 + 3 × INT24 的精確上界），中途不飽和 |
| layer_scalar | Q0.16（bf16 值 × 65536 為整數，exact），round-half-up，最後才 clip INT16 |

## 2. Residual 輸出（每層結束後）

`acc = r_in + attn_delta + mlp_delta + ple_delta` → `y = (acc × M + 2^15) >> 16` → 捨入回 F=7 → clip INT16。

實測最大值（乘 layer_scalar 之後）：WikiText 86.5（Layer 32），OOD 81.9；INT16 @ F=7 上限 256；clip = 0。
乘 layer_scalar 之前的中繼值最大 729（Layer 14），只存在於寬累加器內。

## 3. `post_per_layer_input_norm` 的輸入與輸出

| | 內容 |
|---|---|
| 輸入 | `per_layer_projection`（256 → 1536）的 INT32 MAC 原始累加值，1536 元素 |
| scale | `S_in` = `per_layer_projection.input_activation_scale`；`weight_scale` per-channel，shape (1536,1)；**`S_out` = `per_layer_projection.output_activation_scale`**。三者都已折進 Step0 的 M 表，scale 不同則輸出錯誤且不報錯 |
| Step0（2026-11-04 起，方案 Q） | 等於 `per_layer_projection` 的輸出 INT8 SRQ：`q = clamp(round_half_even(acc × M >> 36), −128, 127)`，`M = round(S_in × ws[n] / S_out × 2³⁶)`。**M 表的分母從舊的 S_STEP0·2⁻ᴷ 改為 `S_out`**。PLE 這邊不需要自己做輸出 SRQ，直接給 INT32 MAC 即可 |
| 輸出 | 24-bit 有號 @ F=7，直接送 residual 做 Add③，**不可自行飽和成 INT16** |
| 介面 | **不變**：`post_per_layer_input_norm_hls(const acc32_t per_layer_proj_mac_out[1536], int layer_idx, delta24_t y_out[1536])` |
| 檔案 | `post_per_layer_input_norm_hls.cpp`、`rmsnorm_kernel.h`、`rmsnorm_srq_tables.h`（新 M 表 `RMSNORM_STEP0_M_SRQ_PLE[35][1536]` 與 `RMSNORM_EPS_OVER_S2_PLE[35]`）、`rmsnorm_post_attn_ple_table.h`（γ 表不變）、`rmsnorm_types.h`（原 `kernel.h`，已改名） |
| ~~K 表~~ | **作廢**：`postnorm_step0_K_ple.json` 只供舊路徑（`-DRMSNORM_POST_LEGACY_STEP0`）使用 |
| 驗證 | C-sim 對新 golden 0 mismatch（35 層 × 2,695 筆，含真實向量）；真實模型 Step0 一致率 99.999787%（235 個不一致全部是 .5 臨界 ±1）；delta 實測最大 27,647（216.0）；csynth 4.823 ns、II = 1、latency 3,230 cycles、DSP 27、LUT 13,355、FF 8,321、**BRAM_18K 109（M 表實際 105，HLS 報告的 16 偏低）**、URAM 12 |
| ⚠️ 上板前待修 | γ 表（`RMSNORM_GAMMA_POST_PLE`）目前綁 URAM，上板時內容為 0，待 RMSNorm 端改為 BRAM ROM（另需約 105 BRAM_18K） |

注意：Layer 2 的 norm 輸出相對誤差約 7.4e-2，幾乎全部是 F=7 輸出格式的下限，不是 bug：新版實測值是「只做 F=7 量化」下限的 1.04 倍；該層 PLE 輸出 rms 約 0.025，只有 LSB 的 3 倍。舊版的記錄是 relMSE 約 5.5e-3，其中 5.11e-3 是同一個下限。

## 4. PLE 分支路徑與分工

```
Add② 後的 residual → per_layer_input_gate(1536→256) → GELU
  → × per_layer_input(256) → per_layer_projection(256→1536)   ← PLE 同學負責到此，輸出 INT32 MAC
  → [Step0 + post_per_layer_input_norm]（RMSNorm 模組）→ delta24 @F=7 → Add③ → × layer_scalar
```

## 5. Add② 之後的 tap（2026-11-03 已實作）

residual kernel 已拆成兩個無狀態 kernel，tap 由 A 段輸出：

```
A: residual_addA(r_in, attn, mlp)      → tap_out = acc2 = r_in + attn_delta + mlp_delta
      └─ tap_out ──► PLE：INT8 requantize → per_layer_input_gate → … → per_layer_projection → acc_p
      └─ tap_out ──► 外部暫存（1536 × acc2_t）
B: residual_addB(acc2, ple, layer_idx) → acc3 = acc2 + ple_delta → × layer_scalar → clip INT16 → r_out
```

| 項目 | 內容 |
|---|---|
| 位置 | Add② 之後、乘 layer_scalar 之前（不是上一層輸出，也不是 INT16 已存值） |
| 格式 | `acc2_t`，有號整數 @ F=7（real = int × 2⁻⁷），`TAP_F` = 7 |
| 位寬 | 設計 26-bit（最壞上界 \|2¹⁵ + 2·2²³\| < 2²⁵）；實測 \|acc2\| max = 77,703（607.1，Layer 14；WikiText 40 chunk），需 18-bit 有號，建議預留 19～20-bit（文件第 2 節的 729 是 Add③ 之後的值） |
| 傳輸 | 一次一個 token、1536 個元素、順序 [dim]；m_axi 上每元素佔 32-bit（int32 符號擴展） |
| Add③ | B 段讀**暫存的 acc2**（不是 r_in 重算），加上 PLE 回來的 `ple_delta` |
| INT8 requantize 與夾位 | **由 PLE 做（已確認）**：`q = clamp(round_half_even(acc2 × 2⁻⁷ / s_gate), -128, 127)`，`s_gate` 為各層 `inject_gate_in_scale_f32.bin` |

參考實作與向量：
- golden：`qat_verification/residual_fmt.py` 的 `gate_input_int8(acc2, s_gate)`（float64 計算，`np.rint` = round-half-even）。
- 向量：`outputs/ple_gate_input_vectors.bin`（格式見 `qat_verification/test_residual_two_stage.py` 開頭）：35 層 × 7 token；token 0～5 是 35 層串接的真實 tap，token 6 是合成（acc2 極值、夾位邊界附近）；每個 tap 附預期 INT8。

⚠️ 請核對：用 `inject_gate_in_scale_f32.bin` 量化真實 tap，**34 層都有元素被夾位**，合計 368 / 322,560（0.11%），每層 5～53 個（Layer 2 最多 53，s_gate = 0.0452，INT8 範圍只有 ±5.8）。這個 scale 是 QAT 校準值，真實模型在同一位置應該也會夾位，所以預期不是錯誤，但請在你那邊的真實模型上確認夾位比例相近。

## 6. ⚠️ 另一個全域呼叫點：`per_layer_projection_norm`（G1，D = 256）

PLE 同學決定：此 norm 的輸出與查表結果以浮點相加（在 Host）。對 RMSNorm 的影響：

- 輸出 scale 不必是 S_RES / F=7，可單獨選；F=7 的 LSB（0.0078）對 O(1) 以下的輸出偏粗，建議依實測輸出範圍選較細的 scale（約 F=10～12），Host 乘回即可。
- 相加之後的 `per_layer_inputs` 若要送進每層與 `GELU(gate)` 相乘（INT），Host 需再量化一次，scale 由 PLE 同學決定。
- `per_layer_model_projection` 的 weight_scale 校準尚未進行；若用 per-tensor，Step0 可整個省略。
- 此呼叫點尚無 golden / HLS，待上述確認後再做。

## 7. 尚未完成

- csynth / cosim（v6.0 全部未重跑）、U280 emulation 與上板。
- delta 位寬由 24-bit 縮小至實測所需（≥ 18-bit）。
- ~~Add② tap 的 residual kernel 拆分~~：2026-11-03 已完成（第 5 節），C-sim 全 bit-exact；csynth 數字見 `residual_verification.md` 第 16 節。
- 全硬體路徑 e2e：+3.60% [+1.83, +5.51]（40 chunk，Δppl vs float；F=5 為 +9.25%）。
