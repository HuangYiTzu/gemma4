# PLE 交接說明 v6.2（RMSNorm 更新：post_per_layer_input_norm 改為方案 Q）

日期：2026-11-04　狀態：C-sim、csynth 已過；cosim、上板尚未做。
取代：`PLE_交接說明_v6.md` 第 3 節（舊 Step0 / K 表）、第 6 節、第 7 節的 `apply_srq` 待確認項；其餘章節（格式總表、Residual、Add② tap、A/B kernel）**沒有變動**。

## 1. 這次更新了什麼（請整包替換）

| # | 變更 | 對你的影響 |
|---|---|---|
| 1 | `post_per_layer_input_norm` 的 Step0 折進 INT8 SRQ（方案 Q） | 輸出數值改變（與真實模型一致）；**介面不變** |
| 2 | 舊的 K 表（`postnorm_step0_K_ple.json`、`rmsnorm_post_attn_ple_table.h`）作廢 | 新常數表在 `rmsnorm_srq_tables.h`，舊表不要再用 |
| 3 | **舊版的 γ 表與 Step0 M 表綁在 URAM** | ⚠️ URAM 沒有 bitstream 初始值，**上板時表內容會是 0，輸出全錯**；C-sim 與 csynth 都看不出來。新版已改成 BRAM ROM。**請不要使用 v6.0 的舊檔案** |
| 4 | 型別檔 `kernel.h` 改名為 `rmsnorm_types.h`（型別名稱與位寬不變） | 避免與其他模組的 `kernel.h` 衝突；include 路徑要更新 |
| 5 | 提供 `G1_updated/`（`per_layer_projection_norm`） | 功能與你現有版本相同；選用，見第 6 節 |

## 2. 介面（與 v6.0 相同）

```cpp
// 概念簽名，實際以包內 post_per_layer_input_norm_hls.cpp 為準
acc32_t  acc[1536]      // 輸入：per_layer_projection 的 INT32 MAC
delta24_t delta[1536]   // 輸出：24-bit 有號 @ F=7，直接送 Add③，不可飽和
```

**MAC 的定義（請務必核對）**：`mac[c] = Σ_k x_int8[k] × W_int[c][k]`，INT32 累加。
- `x_int8`：`per_layer_projection` 的 INT8 輸入，即 `clamp(round_half_even(x / s_in), −128, 127)`，`s_in` = 該 Linear 的 `input_activation_scale`。**這個 INT8 必須落在 `s_in` 的格點上**，否則 Step0 與真實模型的一致率會下降。
- `W_int`：權重的整數值（4-bit 解包後 [−8, 7]）。
- **不含**偏移、bias、`s_in`、`weight_scale`、`S_out`；這些縮放全部在 RMSNorm 的 Step0 M 表內。
- 理論上限 |mac| ≤ 256 × 128 × 8 = 262,144（輸入維度 256）；介面型別仍是 `acc32_t`。

## 3. 內部做法（方案 Q，供你理解數值為何改變）

1. **Step0（= 真實模型 `per_layer_projection` 的輸出 SRQ）**：`q = clamp(round_half_even(mac × M[c] >> M_FRAC), −128, 127)`，`M[c] = round(s_in × ws[c] / S_out × 2^M_FRAC)`，`ws` = `weight_scale`（per-channel），`S_out` = `output_activation_scale`（per-tensor）。PLE 的 `M_FRAC = 36`。
2. **Stage1**：`mean_sq = Σq² / 1536 + eps / S_out²`（eps = 1e-6），下限 2⁻¹²。
3. **Stage2**：`fast_inv_unit`（共用單元，未改）。
4. **Stage3**：`delta = round(q × inv_rms × γ × 2^7)`，輸出 F=7，不飽和。S_out 在比值中消掉，所以輸出格式與 S_out 無關。

與舊版的差異：舊版 Step0 沒有 INT8 夾位、沒有 eps。真實模型這個 Linear 的輸出本來就經 INT8 SRQ，新版和它一致。

## 4. 驗證結果

| 項目 | 結果 |
|---|---|
| C-sim 對整數 golden | 35 層 × 2,695 筆（含 2,240 筆真實向量），**0 mismatch** |
| Step0 對真實模型（WikiText-2，4 × 512 token） | 一致率 **99.999787%**（110,100,480 個元素，235 個不一致，全部是 .5 臨界的 ±1） |
| delta 實測範圍 | 整數最大 27,647（實數 216.0）；e2e 40 chunk 範圍 [−23,693, +27,341]，遠小於 24-bit 上限 ±8,388,607 |
| 突變測試 | half-up、不夾位、M_FRAC 太小、分母用舊單位、不加 eps，皆被抓到（不加 eps 對 PLE 的影響最小，但仍保留） |
| csynth（xcu280-fsvh2892-2L-e，5 ns，Vitis HLS 2022.1） | est. clock 4.823 ns；各迴圈 II = 1；latency 3,230 cycles；DSP 27；LUT 13,055；FF 8,317；BRAM_18K **162**（實際值）；URAM 0 |
| e2e（40 chunk，三個 post-norm 皆改 Q） | Δppl +4.65% [+2.95, +6.37]；與舊路徑的配對差 +1.12% [−0.09, +2.26]，統計上不顯著 |

注意：PLE Layer 2 的 relMSE 約 5.7e-3，是 F=7 輸出格式的下限（該層 PLE 輸出 rms 約 0.026，只有 LSB 的 3 倍），不是 bug；也是整條路徑中 relMSE 最高的一層。

## 5. 常數表的存放位置（預設值，可由你們依整體設計自由調整）

我們這邊的表比較小，彈性也比較大；你們的資料量與運算量較大，整體做法尚未定案，所以**表放在哪裡由你們決定**，我們配合調整。

**目前預設（已驗證）：BRAM ROM**

| 表 | 內容 | 大小 | 預設位置 |
|---|---|---|---|
| Step0 M 表 | `M[layer][channel]`，int32（實際 31 bit），35 × 1536 = 53,760 筆，逐層串接，第 L 層的起點是 `L × 1536` | 約 1.67 Mbit | BRAM ROM（約 105 個 BRAM_18K） |
| γ 表 | `γ[layer][channel]`，int16，35 × 1536 = 53,760 筆 | 約 0.86 Mbit | BRAM ROM（約 53 個 BRAM_18K） |
| eps 表 | `eps / S_out²`，每層一個，uint32（`ms_t` 原始整數，F=24） | 35 筆 | 常數 |

合計約 162 個 BRAM_18K（U280 約 4%）。csynth 報告的 BRAM 數字偏低，請以此實際值為準。RMSNorm 全部常數表合計約 729 個 BRAM_18K（約 18%）。

**可以改的**
- 改放 HBM / DDR：每層開始前把該層的表（M 表 6 KB、γ 表 3 KB）串流載入片上，片上只需雙緩衝（約 3～6 個 BRAM_18K），總量可降到原本的幾十分之一。這時請在 top 加表的輸入埠，並保持上面的排列方式。
- 改放 LUTROM：在 PLE 單一呼叫點測過，LUT 增加約 13.7%，沒有通過我們的資源關卡，所以不是預設，但不是不能用。
- 改成別的切分（例如只放當前層的表、或與其他模組共用緩衝）都可以，**只要表的內容與排列方式不變，運算結果就不會變**。

**不能改的（硬性規則）**
- **常數表不可綁 URAM**，除非你們有在執行時從 Host 或 HBM 把內容寫進去的機制。URAM 沒有 bitstream 初始值，直接綁 URAM 的 ROM 在上板時內容是 0，輸出會整個錯，而且 C-sim 和 csynth 都看不出來。v6.0 的舊版就是這個問題。
- 檢查方式：對產生的 Verilog 搜尋 `ram_style = "ultra"`（見下），ROM 常數表不應該出現；Vivado 的 URAM 用量報告也要對照。
  `Select-String -Path "<project>\sol\syn\verilog\*.v" -Pattern 'ram_style\s*=\s*"ultra"'`
- 表的內容必須用我們提供的產生腳本與 checkpoint 產生（M 表、γ 表、eps 表彼此對應；`s_in`、`S_out` 或 `weight_scale` 不一致時輸出會錯，且不會報錯）。

**如果你們決定改放法，請告訴我們**：我們可以替你們把 top 改成「表由外部提供」的版本，並重新驗證（C-sim、csynth）。

## 6. G1（`per_layer_projection_norm`）

- `G1_updated/` 與你現有的版本**功能相同**：C-sim 22/22，輸出絕對誤差 1.07e-4、`inv_rms` 相對誤差 4.6e-6，數字與修改前一致。
- 差異只有兩點：`#include "kernel.h"` 改成 `#include "rmsnorm_types.h"`；加了兩個 `static_assert`（`RMSNORM_G1_MS_PRESHIFT == 8`、`ms_t` 為 56 位 / 整數 32 位）。常數表 `rmsnorm_g1_table.h` 沒有動。
- 建議採用，理由是不再依賴共用的 `kernel.h`（其他模組的 `kernel.h` 若定義了不同的 `ms_t`，舊版會悄悄改變 G1 的行為）。若你現在編譯沒有問題，也可以暫時不換。

## 7. 需要你確認的事

1. `per_layer_projection` 的 INT8 輸入是否由你這邊以 `clamp(round_half_even(x / s_in), −128, 127)` 產生，中間沒有其他量化步驟？
2. 送進 RMSNorm 的 INT32 是否是純整數累加（不含偏移與縮放）？
3. 整合時使用新的 `rmsnorm_types.h`，不要同時 include 別的 `kernel.h`；若你的專案已有 `kernel.h`，請告知，我們一起確認型別是否衝突。

## 8. 尚未完成

- cosim、U280 emulation 與上板。
- delta 位寬縮小（目前 24-bit，實測 17-bit 內，OOD 大樣本確認後再定）；`acc2_t` 縮到 19～20-bit 的判斷同 v6.0。
- 全硬體路徑 e2e 的最終數字（160 chunk）與專案的 ppl 預算，待團隊討論。
