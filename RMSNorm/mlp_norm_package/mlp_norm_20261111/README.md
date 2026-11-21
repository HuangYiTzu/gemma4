# MLP 前後的 RMSNorm HLS 包（mlp_norm_20261111）

版本：2026-11-11。給 MLP 整合用，自成一體：只靠這包就能編譯、跑 C-sim、用 golden 重算。

| kernel | 位置 | 接在 |
|---|---|---|
| `pre_feedforward_layernorm_hls`（方案 Q，任務 K 新版） | `pre_ffn/` | residual Add① → **本 kernel** → gate_proj / up_proj |
| `post_feedforward_layernorm_hls`（方案 Q / SRQ 版，任務 C + E） | `rmsnorm/` | down_proj → **本 kernel** → residual Add② |

介面細節：`pre_feedforward_layernorm_interface.md`、`post_feedforward_layernorm_interface.md`。待你確認的事項：`notes_for_MLP.md`。

## ⚠️ 舊版同名檔

舊版 `pre_feedforward_layernorm_hls`（輸入 `hid16_t`、重新校準 scale）**同名但簽名不同**。本包只放新版：
```cpp
void pre_feedforward_layernorm_hls(const ap_int<26> acc1_in[1536], int layer_idx, ap_int<8> y_out[1536]);   // 新版
```
**若你的專案裡有舊版同名檔（例如舊的 `pre_feedforward_layernorm_hls.cpp`），請移除，否則 link 會 multiple definition。**
`post_feedforward_layernorm_hls` 的簽名沒有改（`const ap_int<32>[1536], int, ap_int<24>[1536]`）。

## 內容

| 路徑 | 內容 |
|---|---|
| `common/` | `rmsnorm_types.h`、`fast_inv_unit.h`（共用，型別與位寬不可改；與給 Attention 的包內容相同） |
| `pre_ffn/pre_feedforward_layernorm_hls.cpp`、`rmsnorm_pre_ffn_kernel.h` | pre_ffn top 與核心 |
| `pre_ffn/rmsnorm_pre_ffn_table.h` / `.npz` | 常數表（**checkpoint 版**：`PFN_C`、`PFN_C_FRAC`、`PFN_EPS_RAW`） |
| `pre_ffn/generate_pre_ffn_tables.py` | 表產生腳本（預設 `--scale-source checkpoint`） |
| `pre_ffn/tb_pre_ffn.cpp`、`tb_data/pfn_vectors.bin`、`tb_data/pfn_requant_unit.bin` | C-sim |
| `pre_ffn/gen_pre_ffn_tb_vectors.py`、`data/acc1_real_samples.npz`、`data/acc1_stats.json` | 向量產生腳本與其輸入（真實 acc1，64 token × 35 層） |
| `pre_ffn/data/gate_up_scales.json` | gate/up 的 s_in 逐層核對（35 層 bit-identical） |
| `pre_ffn/run_mutation.sh`、`pre_ffn/csynth/run_csynth.tcl` | 突變測試（表突變部分需要 checkpoint）、csynth 腳本 |
| `rmsnorm/post_feedforward_layernorm_hls.cpp`、`rmsnorm_kernel.h` | post_ffn top 與核心 |
| `rmsnorm/rmsnorm_srq_tables.h` / `.npz` | Step0 M 表 `RMSNORM_STEP0_M_SRQ_MLP`、eps 表 `RMSNORM_EPS_OVER_S2_MLP`（另含 ATTN / PLE 的表，未使用） |
| `rmsnorm/rmsnorm_gamma_table.h` | `RMSNORM_GAMMA_POST`（post_ffn 的 γ） |
| `rmsnorm/rmsnorm_layer_scale_table.h`、`rmsnorm_step0_table.h` | **只為了讓 `rmsnorm_kernel.h` 能編譯**（見下方「不使用的表」） |
| `rmsnorm/tb_post_feedforward_srq.cpp`、`tb_data/postsrq_MLP_vectors.bin`、`tb_data/qkv_step0_unit.bin` | C-sim |
| `rmsnorm/gen_postnorm_srq_tb_vectors.py` | 向量產生腳本（需要 checkpoint 與真實 MAC 樣本，見下方） |
| `golden_model/` | 整數 golden：`rmsnorm_pre_ffn_golden.py`、`rmsnorm_srq_postnorm_golden.py`，及它們用到的 requant 與 fast_inv_unit 位元精確模型（`rmsnorm_input_ln_golden.py`、`rmsnorm_qkv_srq_golden.py`、`rmsnorm_golden_model.py`）；post-norm 表產生腳本 `generate_rmsnorm_srq_tables.py`（+ 它 import 的 `generate_rmsnorm_qkv_const_tables.py`）；`recheck_tb_vectors.py` |
| `SHA256SUMS` | 所有檔案的 SHA256 |

## 編譯與 C-sim（g++ + Vitis HLS 標頭；`<Vitis_HLS>` 換成安裝路徑，例如 `C:/Xilinx/Vitis_HLS/2022.1`）

```
$ cd pre_ffn && g++ -std=c++14 -O1 -I. -I../common -I<Vitis_HLS>/include tb_pre_ffn.cpp pre_feedforward_layernorm_hls.cpp -o tb_pre_ffn && ./tb_pre_ffn
[requant] 15750 pairs (with .5 ties): 0 mismatch
[pre_ffn] 3080 cases, 35 layers, 4730880 elements: 0 mismatch（golden 的 -128 93520 個、+127 93153 個）
      rand       420 cases  0 fail
      outlier    140 cases  0 fail
      extreme    280 cases  0 fail
      real      2240 cases  0 fail
      超出支援範圍（mean_sq 飽和）140 cases  0 fail
*** PASS

$ cd rmsnorm && g++ -std=c++14 -O1 -DTB_NO_PLE -DTB_NO_ATTN -I. -I../common -I<Vitis_HLS>/include tb_post_feedforward_srq.cpp post_feedforward_layernorm_hls.cpp -o tb_post_feedforward_srq && ./tb_post_feedforward_srq MLP
[step0 vs task-D golden] M_FRAC=34: 10000 pairs (incl. 2000 exact .5 ties), 0 mismatch
[step0 vs task-D golden] M_FRAC=36: 10000 pairs (incl. 2000 exact .5 ties), 0 mismatch
[MLP] 2695 cases, 35 layers, 4139520 elements: 0 mismatch, 0 failing cases, |y| max=126003 (delta24 limit 8388607)
      rand             105 cases  0 fail
      rand_int32        35 cases  0 fail
      zero              35 cases  0 fail
      single           140 cases  0 fail
      mac_extreme      105 cases  0 fail
      real            2240 cases  0 fail
      mac_theory_max    35 cases  0 fail
*** PASS
```

- `-I.` 要放在最前面（表頭檔就在 kernel 同目錄）。
- `-DTB_NO_PLE -DTB_NO_ATTN`：tb 原本三個 post-norm 共用，這兩個 top 不在包內，必須排除。
- golden 重算（只需 numpy，不需 checkpoint）：在包根目錄 `python golden_model/recheck_tb_vectors.py` → 兩個向量檔都 0 mismatch、`*** PASS`。
- 重新產生向量（`gen_*_tb_vectors.py`）與表（`generate_*`）需要 checkpoint，且腳本內的相對路徑是依我們 repo 的目錄結構（`../../golden_model` 等）；一般整合不需要重產，若要重產請先告訴我們。post_ffn 的真實 MAC 樣本（`postnorm_real_mac_samples.npz`，51 MB）沒有放進包，真實向量已在 `postsrq_MLP_vectors.bin` 內。

## csynth

- `pre_ffn/csynth/`：`vitis_hls -f run_csynth.tcl`。
- post_ffn：在 `rmsnorm/` 下另建 csynth 目錄，`add_files post_feedforward_layernorm_hls.cpp -cflags "-I<rmsnorm> -I<common>"`，top `post_feedforward_layernorm_hls`。
- 設定：xcu280-fsvh2892-2L-e、5 ns，flow target `vitis`。

## 資源（引用現有報告，未重跑；括號為 U280 占比）

| kernel | clock | II | latency | DSP | LUT | FF | BRAM_18K（實際） | URAM |
|---|---|---|---|---|---|---|---|---|
| pre_ffn（任務 K） | 3.650 ns | 1 / 1 | 3,243 | 35（0.39%） | 14,145（1.09%） | 9,123（0.35%） | 109（2.70%） | 0 |
| post_ffn（任務 E `e_mlp`） | 4.823 ns | 1 / 1 / 1 | 3,230 | 27（0.30%） | 13,086（1.00%） | 8,339（0.32%） | 162（4.02%） | 0 |
| **合計** | | | | 62 | 27,231 | 17,462 | **271（6.72%）** | **0** |

BRAM 實際值 = ceil(words/512) × ceil(bits/36)（HLS 報告的估計對大 ROM 偏低：pre_ffn 報 20、post_ffn 報 28，不要引用）。

## 常數表規則（不能改）

1. **不可綁 URAM**：URAM 沒有 bitstream 初始值，常數表放 URAM 上板時內容會是 0，輸出整個錯，而且 C-sim 與 csynth 都看不出來。產生的 Verilog 不應出現 ram_style 為 ultra 的屬性。
2. **表內容必須用附的產生腳本與 checkpoint 產生**，不可手改、不可換成重新校準的 scale。
3. 預設放法：大表（`PFN_C`、`RMSNORM_STEP0_M_SRQ_MLP`、`RMSNORM_GAMMA_POST`）在 top 內綁 `ROM_1P impl=BRAM`；小表（`PFN_C_FRAC`、`PFN_EPS_RAW`、`RMSNORM_EPS_OVER_S2_MLP`）由 HLS 放 LUT ROM。
4. 可以改成 HBM 串流：表放 HBM，逐層載入片上緩衝（每層 1,536 筆，可雙緩衝）。**只要內容與排列不變（`[layer][channel]`），結果就不變**；片上緩衝是執行時寫入，可以用 BRAM 或 URAM（URAM 只能用在這種執行時寫入的緩衝區，不能放 ROM）。

## 不使用的表

`rmsnorm_kernel.h` 是三個 post-norm 與舊路徑共用的標頭，會無條件 include `rmsnorm_gamma_table.h`、`rmsnorm_layer_scale_table.h`、`rmsnorm_step0_table.h`。其中 `RMSNORM_GAMMA_PRE`、`RMSNORM_INV_GATE_UP_SCALE*`（**舊版 pre_ffn 的重新校準 scale**）、`RMSNORM_PRE_DROP_BITS`、`RMSNORM_STAGE3_SHIFT_PRE`、`RMSNORM_STEP0_M_POST`（舊 Step0）**post_ffn 的 SRQ 路徑完全不使用**，只是為了讓標頭能編譯而附上；未被引用的 static 表不會被綜合。請不要使用它們，也不要用 `-DRMSNORM_POST_LEGACY_STEP0`（舊路徑：Step0 沒有 INT8 夾位、沒有 eps）。

## 向量檔格式（全部 little-endian）

**`pre_ffn/tb_data/pfn_vectors.bin`**
```
int32 n_case
重複 n_case 次：
  int32  layer            0～34
  int32  kind             0 rand、1 outlier、2 extreme（含支援界限兩側與飽和）、3 real（真實 acc1）
  int32  saturated        1 = mean_sq 超出支援範圍、已飽和（只會出現在 extreme）
  int32  x[1536]          acc1 @ F=7（ap_int<26> 的值，符號擴展到 32 bit）
  int8   expected[1536]   golden 輸出 INT8 code
```
**`pre_ffn/tb_data/pfn_requant_unit.bin`**：`int32 n`；每筆 `int64 p`（全寬乘積）、`int32 shift`、`int32 expected code`。

**`rmsnorm/tb_data/postsrq_MLP_vectors.bin`**
```
int32 n_case
重複 n_case 次：
  int32  layer
  int32  kind             0 隨機（真實分布）、1 int32 全範圍、2 全零、3 單一非零、4 MAC 極值、5 真實 MAC、6 理論 MAC 上限 ±6,291,456
  int32  mac[1536]        down_proj INT32 MAC 原始整數
  int32  expected[1536]   golden 輸出 delta24（@ F=7）
```
**`rmsnorm/tb_data/qkv_step0_unit.bin`**（Step0 單元測試）：`int32 n_group`；每組 `int32 M_FRAC`、`int32 n`、`int32 mac[n]`、`int32 M[n]`、`int32 expected_q[n]`。

## 已驗證 / 未驗證

- 已驗證：在全新空目錄只用包內檔案，兩個 tb C-sim 全部 0 mismatch；golden 重算向量 0 mismatch；csynth 通過（clock < 5 ns、所有迴圈 II = 1、URAM 0、Verilog 無 ram_style 為 ultra 的屬性）。
- **未做**：cosim、上板、與 MLP.cpp 實際串接。
