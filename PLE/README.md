# PLE（Per-Layer Embedding）融合模組 + Decoder 內 PLE 注入 — U280 硬體

Gemma-4-E2B-IT FPGA 加速器（Alveo U280）中，PLE 相關的硬體、Host 程式、golden model 與測資。
負責人：林庭慈（PLE 融合模組、Host、golden）。G1（中段 RMSNorm）、注入、addA / #8 / addB 是 RMSNorm 同學寫的（見第 6 節）。

- 工具：Vitis / Vitis HLS **2023.2**（hw build、上板）；本機 csim / cosim 用過 2022.1
- 平台：`xilinx_u280_gen3x16_xdma_1_202211_1`（上板裝置名稱 `xilinx_u280_gen3x16_xdma_base_1`）
- 時脈：200 MHz
- 狀態（2026-12-12）：PLE 融合模組 + 注入（+ 第二包）的 xclbin **上板全部 PASS**；**和 MLP（含 pre/post_ffn）合併成一個 xclbin（v8）也已完成，上板兩邊都 PASS**（第 7 節）

---

## 1. 這個模組做什麼

```
Host：token_id ─► Embedding LUT ─► INT2 碼 [1536]（∈{-2,-1,0,1}）+ tok_scale → tok_q
               └► PLE LUT       ─► float32 [35][256]

PLE 融合模組（每個 token 一次，3 個 kernel）：
  前段 ple_proj_top                 碼 × INT8 權重（MUX，不用乘法器）→ acc int32 [8960]
  中段 per_layer_projection_norm_hls（G1）acc × w_scale × tok_scale → RMSNorm(256) × γ → float32 [8960]
  後段 ple_add_top                  (norm + PLE) × float32(1/√2) → INT16 @2^-10（RNE、飽和）= per_layer_inputs (pli)

Decoder 每一層（35 層）：
  addA(has_mlp=0) → acc1 → pre_ffn → MLP → post_ffn → delta24 → addA(has_mlp=1) → acc2 (= h)
  注入 ple_inject_hls：h、pli[layer] → gate(1536→256) → GELU → × pli → projection(256→1536) → acc_p
  #8 post_per_layer_input_norm_hls：acc_p → ple
  addB residual_addB：(acc2 + ple) × layer_scalar → INT16 r_out（下一層的 residual）
```

kernel 之間全部用記憶體 buffer 傳（m_axi，位址由 Host 啟動時給），順序一律 `[layer][dim]`，`k = layer*256 + dim`。

## 2. 資料夾

保留開發時的相對路徑，腳本不用改路徑就能跑。

| 路徑 | 內容 |
|---|---|
| `ple_fusion/ple_proj_golden.py`、`ple_add_golden.py`、`ple_fusion_golden.py` | 前段 / 後段 / 整條的 golden（Python，`--selftest` 可自我檢查） |
| `ple_fusion/plmp_quantize_and_repack.py` | 投影權重 bf16 → INT8 per-channel 量化 + 依 NPC 打包 |
| `ple_fusion/export_chain_inputs.py` | （Colab，需要模型）從 safetensors 匯出測試 token 的碼 / tok_scale / 前段 acc |
| `ple_fusion/proj_hls/` | **前段 HLS**（`ple_proj.cpp/.h`、testbench、`run_hls.tcl`、`ple_proj_使用說明.md`） |
| `ple_fusion/add_hls/` | **後段 HLS**（`ple_add.cpp/.h`、testbench、`run_hls.tcl`） |
| `ple_fusion/g1_cosim/run_hls.tcl` | G1 單獨 csim/csynth/cosim 的腳本（引用 `ple_fusion/rmsnorm/G1_package` 的原始檔） |
| `ple_fusion/chain/` | 三段串接 C-sim（`run_chain.sh`）、測資產生、注入結果比對（`check_inj_chain.py`） |
| `ple_fusion/layer15/` | 第 15 層單層串接 golden：pli 與注入 acc_p（4 個 token，見第 5.4 節） |
| `ple_fusion/system/` | **v++ build 腳本與 Host**（第 4 節）；`build_merged.sh` 與檢查用 tcl 是 MLP 合併版用的（第 7 節） |
| `ple_fusion/system/merged_v8/` | 合併版 v8 的 xclbin（`merged_pub.xclbin`，由 `join_large_files.sh` 合併出來）與當時產生的 link 設定檔（參考用） |
| `ple_fusion/bdry/` | 5 個邊界 token 的測資（碼、tok_q、前段 acc golden …） |
| `ple_fusion/chain_data/` | 串接 C-sim 的測資與 C-sim 輸出（sw_emu 會和它逐值比） |
| `ple_fusion/plmp_bin_output/` | 前段 INT8 權重：`plmp_weight_int8_logical.bin`（[8960][1536]）+ NPC=32 的 PC 檔、w_scale、G1 的 γ |
| `ple_lut/` | PLE LUT golden（`ple_lut_golden.py`、`export_ple_bins.py`、C++ 版 `ple_lut.cpp/.h`）與 `lut_bin/` |
| `embedding_bin/` | Embedding LUT 的 bin（INT2 碼 + scale）與 C++ 版 `embed_lut.cpp/.h` |
| `ple_decoder_layer/`、`ple_inject_golden.py` | 注入的 golden（**上板驗證用的是根目錄這份** `ple_inject_golden.py`） |
| `export_inject_scales.py`、`inject_scales/`、`inj_const/` | 注入的 M+shift、GELU LUT 等常數 |
| `ple_inject_bin_output_npc2/` | 注入的 INT8 權重（gate、projection，邏輯陣列 + NPC=2 打包） |
| `inj_dump/` | 浮點模型 dump 的注入測資（124 token × 35 層：h、pli、acc_p …） |
| `inj_chain/` | 「PLE → 注入」串接測試的 124 個 token 輸入 |
| `large_parts/`、`join_large_files.sh` | 超過 45 MB 的檔案切塊存放，**clone 後先跑一次合併**（第 3 節） |
| `SHA256SUMS` | 所有檔案（大檔除外）的 SHA256 |

所有 `.bin` 都是 little-endian 原始陣列、沒有檔頭。

## 3. clone 之後先做

```bash
cd PLE
bash join_large_files.sh       # 合併 ple_lut/lut_bin/ple_quantized.bin（1.17 GB）、embedding_bin/embed_quantized.bin（100 MB）、
                               # ple_fusion/system/merged_v8/merged_pub.xclbin（86 MB，合併版），會核對 SHA256
sha256sum -c SHA256SUMS | grep -v ': OK$'   # 沒有輸出 = 全部正確
```

Python 需要 numpy。執行時加 `-X utf8`（或 `PYTHONUTF8=1`），因為輸出有中文。

## 4. 怎麼 build、怎麼跑

### 4.1 本機（不需要板子）

```bash
# golden 自我檢查
python -X utf8 ple_fusion/ple_proj_golden.py --selftest
python -X utf8 ple_fusion/ple_add_golden.py --selftest
python -X utf8 ple_fusion/chain/check_inj_chain.py --selftest     # 注入 golden：35 層 × 124 token 要 0 個不同

# 三段串接 C-sim（g++ + Vitis HLS 的 include，G1 原始檔在 ple_fusion/rmsnorm/G1_package）
cd ple_fusion/chain && XILINX_HLS_INC=<Vitis_HLS>/include ./run_chain.sh

# 單一 kernel 的 csim / csynth / cosim
cd ple_fusion/proj_hls && vitis_hls -f run_hls.tcl        # 環境變數 PLE_STEPS="csim csynth cosim"
cd ple_fusion/add_hls  && vitis_hls -f run_hls.tcl
```

### 4.2 Linux + U280（`ple_fusion/system/`）

先 `source <Vitis>/settings64.sh` 和 `source /opt/xilinx/xrt/setup.sh`。

**PLE + 注入 + 第二包（最終版，上板全 PASS）**：

```bash
cd ple_fusion/system
TAG=v2 BR_SRC=../../handoff_tingci/stage2_ple_branch_v2 PLR=1 BR=1 INJ=1 MEM=DDR NPC=2 bash build_xclbin.sh hw
# → build_hw_npc2_ddr_inj_br_plr_v2/ple.xclbin（hw link 約 2 小時）
```

`build_xclbin.sh` 開頭的註解列出所有選項（`sw_emu|hw_emu|hw`、`NPC`、`MEM=DDR`、`INJ`、`BR`、`PLR`、`PROFILE` …）。
加了 `INJ=1` 會多編 `host_ple_inject`，加了 `BR=1` 會多編 `host_ple_branch`。

**Host 程式**（OpenCL；參數 `Xilinx <device> <xclbin> [PLE 根目錄]`，在 build 資料夾裡執行時根目錄預設 `../../..`）：

| 程式 | 測什麼 |
|---|---|
| `host_ple` | PLE 三段，5 個邊界 token：前段 acc 逐值相同、INT16 對 golden ≤ 1 LSB、對 C-sim 逐值相同；量 XRT 開銷 |
| `INJ_MODE=dump host_ple_inject` | 注入單獨：h、pli 用 dump，acc_p 必須和 `inj_dump/inject_acc_p_int32.bin` 逐值相同 |
| `INJ_MODE=chain host_ple_inject` | PLE 三段真的跑 → out_b → 注入直接讀同一塊 buffer；之後用 `chain/check_inj_chain.py --run-dir <資料夾>` 比對 |
| `BR_MODE=vec host_ple_branch` | 第二包（addA、#8、addB）用同學的測資單獨驗 |
| `BR_MODE=inj` / `chain host_ple_branch` | 注入 → #8 → addB 串接 / addA → 注入 → #8 → addB 四個串接 |

上板時建議 `stdbuf -oL ./host_xxx ... | tee run.log`（不然輸出會被緩衝），一次只跑一個 host。
某些機器（glibc 2.31）跑別台編的 host 要加 `LD_PRELOAD=/lib/x86_64-linux-gnu/libpthread.so.0`。

### 4.3 記憶體配置（最終版 PLR）

| 記憶體 | 接什麼 |
|---|---|
| DDR[1]（SLR1）| 前段權重 w0/w1、後段 out（= 注入 pli）、注入 9 個 port、addA.tap_out（= 注入 h = addB.acc2）、addB acc2/ple、#8 兩個 port。**共 12 個 m_axi master**（DDR[1] 上限 15） |
| PLRAM[2] | 前段 codes_in / acc_out、G1 acc / y_out、後段 norm（PLE 內部 buffer） |
| PLRAM[3] | 後段 ple、addA r_in / attn / mlp、addB r_out（只和 Host 交換的 port） |
| HBM、DDR[0] | **不用**（HBM 32 個 PC 給 MLP；DDR[0] 會在已經很滿的 SLR0 多生一個 DDR4 控制器） |

注意：HBM 子系統總共 33 個 AXI 連接口，每個 kernel m_axi port 佔一個（和 sp= 接哪個 PC 無關），所以前段 NPC 最大 16；最終版用 DDR、NPC=2。

## 5. 驗證結果

### 5.1 數值規格

| 項目 | 規格 |
|---|---|
| 投影權重 | bf16 [8960,1536] → INT8 per-output-channel 對稱量化：`scale[n] = max|W[n]|/127`，`Wq = clip(rint(W/scale), -127, 127)` |
| 前段累加器 | 內部 `ap_int<20>`（理論最壞 390,144 < 2^19），輸出符號擴展成 int32 |
| tok_q | `round_half_even(tok_scale × 2^26)`，ap_uint<24>，全詞表範圍 [830319, 7353222]，走 AXI-Lite |
| 後段 | `(norm + ple) × float32(1/√2)` → `clamp(rint(y × 1024), -32768, 32767)`（RNE） |
| 比對標準 | 整數段（MUX、acc、注入）逐值相同；G1 浮點誤差 ≤ 2^-12；INT16 對 float32 替身 RMSNorm ≤ 1 LSB |

注意：上板的 pli（INT16）和浮點模型的 pli 只有約 63% 逐值相同（G1 是整數 RMSNorm），所以**注入的答案要用硬體算出的 pli 重算**（`check_inj_chain.py` 就是這樣做）。

### 5.2 上板結果（PLR 版，全部 PASS）

| 測試 | 結果 |
|---|---|
| PLE 三段（5 個邊界 token） | 前段 acc 逐值相同；INT16 對 golden 99.94% 逐值相同、其餘 1 LSB；對 C-sim 逐值相同 |
| 注入 dump（124 token × 35 層） | acc_p 0 個不同 |
| PLE → 注入 串接（124 token × 35 層） | out_b 99.88%（其餘 1 LSB）、注入 acc_p 對重算答案 0 / 6,666,240 不同；輸出檔和 sw_emu 逐 byte 相同 |
| 第二包 vec | #8 → addB 140/140、addA ×2 → addB 455/455 |
| 注入 → #8 → addB、addA → 注入 → #8 → addB | 140/140、140/140 |

時序 200 MHz：WNS +0.016 ns、TNS 0、WHS +0.006 ns。

時間（event 中位數）：

| kernel | 時間 |
|---|---|
| PLE 前段（DDR，NPC=2）/ G1 / 後段 | 約 807 / 154~266 / 62~138 µs（每個 token 一次；G1 放 PLRAM[2] 時較慢） |
| 注入 / #8 / addA / addB（每層） | 83.7 / 38.4 / 26.2 / 24.9 µs |
| 35 層背靠背 注入 → #8 → addB | 5.15 ms / token |
| 35 層背靠背 addA → 注入 → #8 → addB | 6.10 ms / token |

資源（kernel_util_routed，BRAM36）：前段 45、G1 56、後段 23、注入 70、#8 106、addB 16、addA 16（限 64-bit m_axi 後 3）。

### 5.3 已知的 2023.2 問題（hw_emu / 上板才看得到，C-sim / cosim 看不到）

1. `ap_int<24>/<26>` 經 m_axi 寫 32-bit 欄位時負數高位沒補 1 → 同學 v2 版改成 `ap_int<32>` 符號擴展。
2. 非 2 的次方位寬（i24）的寫出 burst 被取消（HLS 214-120、`Inferred burst reverted`）→ #8 從 172 µs 變 38 µs（v2 修好）。

### 5.4 第 15 層單層串接 golden（`ple_fusion/layer15/`）

RMSNorm 同學給到 acc2（4 個 token：id 2 / 109 / 1031 / 32469），這裡補 pli 和注入的 acc_p：

```bash
python -X utf8 ple_fusion/layer15/gen_layer15_inputs.py --embed-dir embedding_bin   # 先對 124 個舊 token 驗證解碼 0 差異
g++ -std=c++14 -O2 -w -Iple_fusion/proj_hls -Iple_fusion/rmsnorm/G1_package -Iple_fusion/add_hls -I<Vitis_HLS>/include -DPROJ_NPC=32 \
    ple_fusion/layer15/tb_layer15_pli.cpp ple_fusion/proj_hls/ple_proj.cpp \
    ple_fusion/rmsnorm/G1_package/per_layer_projection_norm_hls.cpp ple_fusion/add_hls/ple_add.cpp -o tb_layer15_pli
./tb_layer15_pli ple_fusion ple_fusion/layer15/data                                   # 4/4 PASS，寫 pli_csim_i16.bin
python -X utf8 ple_fusion/layer15/gen_layer15_accp.py --handoff <同學交接資料夾> --selftest-first
```

結果在 `ple_fusion/layer15/out/`（`acc_p_tokNN.bin`、`pli_tokNN.bin`、README）。

## 6. 其他同學的程式

這些檔案已經一起放在本資料夾（經作者同意，程式原封不動，只把說明文件裡的姓名改成角色），build 腳本直接讀這些位置：

| 預設路徑 | 內容 | 作者 |
|---|---|---|
| `ple_fusion/rmsnorm/G1_package/` | G1：`per_layer_projection_norm_hls`（說明：`G1_使用說明.md`） | RMSNorm 同學 |
| `handoff_tingci/stage1_inject/` | 注入：`ple_inject_hls`（說明：`README.md`、`ple_inject_interface.md`） | RMSNorm 同學 |
| `handoff_tingci/stage2_ple_branch_v2/` | addA、#8、addB（v2；`rmsnorm_kernel.h` md5 a86ef5ca，**不要和 MLP 資料夾裡 sx32 版的同名檔互相覆蓋**） | RMSNorm 同學 |

## 7. 和 MLP 合併成一個 xclbin（v8，2026-12-12）

MLP 同學的 MLP（含 pre_ffn / post_ffn RMSNorm，sx32 版）+ PLE 三段 + 注入 + 第二包（addA ×2、#8、addB），一個 xclbin、19 個 CU。

### 7.1 直接用（不用 build）

```bash
cd PLE && bash join_large_files.sh      # 得到 ple_fusion/system/merged_v8/merged_pub.xclbin（sha256 6f840a9d…）
```

- `merged_pub.xclbin` = v8 的 merged.xclbin 拿掉 `BUILD_METADATA` section（裡面有 build 機器的絕對路徑；XRT 執行不需要它）。UUID 不變（`0358a95b-5385-14a0-8f3e-2762184b3956`），上板結果和原檔逐 byte 相同。`xclbinutil --info` 的 `Kernels:` 會顯示 `<unknown>`，不影響執行。
- PLE 這邊的 host（第 4.2 節，`build_xclbin.sh` 編出來的 `host_ple_inject`、`host_ple_branch`）直接把 xclbin 參數換成它就能跑。`host_ple_branch_ocl.cpp` 已更新：xclbin 裡有 `residual_addA_1`、`residual_addA_2` 兩個 CU 時，has_mlp=0 用 addA_1、has_mlp=1 用 addA_2；舊的 PLE xclbin（只有一個 addA）照舊能跑。
- MLP 用 MLP 同學的 host（`MLP_RMS_Norm/gemma4_mlp_rmsnorm_u280_sx32_20261206_code.zip` 裡的 `host.cpp`），測資是 `MLP_RMS_Norm/mlp_bin_output.zip` 和 `RMSNorm/mlp_norm_package/mlp_norm_20261111.zip`（解開後 `sha256sum -c` 核對）：

```bash
./mlp_host Xilinx xilinx_u280_gen3x16_xdma_base_1 merged_pub.xclbin 11 mlp_bin_output/layer_15 -1 mlp_norm_20261111/pre_ffn/tb_data/pfn_vectors.bin
```

### 7.2 自己 build

```bash
# 1. 先照第 4.2 節 build PLE 的 PLR 版（要用到它的 .xo）：build_hw_npc2_ddr_inj_br_plr_v2/
# 2. 解開 MLP 同學的 sx32 版程式（不要和 handoff_tingci/stage2_ple_branch_v2 放在同一個資料夾）
unzip MLP_RMS_Norm/gemma4_mlp_rmsnorm_u280_sx32_20261206_code.zip -d <某個資料夾>
# 3. 先只產生設定檔檢查（幾秒鐘），再正式 build（v++ link 約 5 小時，請放背景跑）
cd PLE/ple_fusion/system
TAG=v8 MLP_DIR=<某個資料夾>/gemma4_mlp_rmsnorm_u280_sx32_20261206_code bash build_merged.sh cfg
TAG=v8 MLP_DIR=<同上> setsid nohup bash build_merged.sh all > build_v8.log 2>&1 < /dev/null &
# → build_hw_merged_mlp_v8/merged.xclbin（已經存在就拒絕執行，不覆蓋）
```

- `build_merged.sh` 的預設值就是 v8 的設定；開頭註解有每個選項與歷次失敗的原因。它不會改 MLP 資料夾和同學的原始檔：MLP 的 cfg 會複製到 `<OUT>/cfg/` 再改路徑。
- `merged_v8/` 裡的 cfg / tcl 是 v8 當時產生的檔案，給你對照用；build 機器的絕對路徑已改成 `<OUT>`（輸出資料夾）、`<MLP_DIR>`。

### 7.3 配置

| CU | SLR | 記憶體 |
|---|---|---|
| MLP 11 個 CU（ctrl、mover ×4、engine ×3、collect、pre/post_ffn） | 照 MLP 的 `mlp_link.cfg`（大多在 SLR0；engine_2、pre/post_ffn 在 SLR1；engine_3 在 SLR2） | HBM[0..31]、PLRAM[0]/[1] |
| `ple_proj_top_1`（PLE 前段） | SLR1 | 權重 w0/w1 → DDR[1]；codes_in / acc_out → PLRAM[4] |
| `ple_inject_hls_1`（注入） | **SLR2** | 權重 → DDR[1]；pli / h / acc_p → PLRAM[5] |
| G1、後段、addA ×2、#8、addB | SLR2 | PLE 內部 PLRAM[4]；kernel 之間 PLRAM[5]；只和 Host 交換的 PLRAM[3] |
| addA_1（has_mlp=0）/ addA_2（has_mlp=1） | SLR2 | tap_out → PLRAM[0]（= pre_ffn 的 acc1）/ PLRAM[5]；mlp → PLRAM[1]（post_ffn 的 delta24） |

- DDR[1] 只留 4 個 master（前段 w0/w1、注入權重），v4 以前是 12 個。
- 在 place 之前，從 MLP 的 `pb_mlp_engine_2` 挖掉 X4Y5、X4Y6（DDR[1] 控制器旁邊）：見 `merged_v8/merged_pre_place.tcl`。
- 時脈：kernel 200 MHz（沒有降頻）。
- **DDR[1] 控制器時鐘（mmcm_clkout0，300 MHz）setup 餘裕只有 +0.004 ns**：在 DDR[1] 附近再加 kernel 或 master 都很可能時序失敗。

各 SLR 用量（整顆，含平台 shell，`report_utilization -slr`）：

| | SLR0 | SLR1 | SLR2 |
|---|---|---|---|
| CLB | 84.5% | 76.0% | 79.6% |
| LUT | 48.9% | 46.9% | 45.4% |
| BRAM tile | 421（62.7%） | 459（68.3%） | 572（85.1%） |
| DSP | 53.7% | 51.9% | 61.8% |

SLL：SLR0↔SLR1 16,501 / 23,040（71.6%）、SLR1↔SLR2 14,874 / 23,040（64.6%）。

### 7.4 上板結果（全部 PASS）

| 測試 | 結果 |
|---|---|
| PLE → 注入串接（124 token × 35 層） | 前段 acc 逐值相同、out_b ≤ 1 LSB；輸出檔和 PLR 版（第 5.2 節）**逐 byte 相同** |
| 第二包 vec / inj / chain | 140/140、455/455；140/140；140/140 |
| MLP（MLP 同學的 host，layer 15） | `Test Successful (99/99 cases)` |

時間（中位數）：PLE 前段 / G1 / 後段 810.3 / 168.5 / 72.2 µs；注入 102.1 µs/層（PLR 版 83.7 µs，慢約 22%，推測是注入在 SLR2、跨 SLR 讀 DDR[1] 的權重）；注入 35 層背靠背 3.52 ms/token；MLP 99 個 case 的 kernel 時間 58.8 ms。

### 7.5 已知訊息與檢查用腳本

- v++ link 最後會出現 `[VPL-IMPL-100] SLR0 was specified for compute unit mlp_mover_3, but it appears to span more than one SLR`。這只是 v++ 的 SLR 歸屬檢查：mlp_mover_3 有 33,102 個 cell 在 SLR0，只有 2 個在 SLR1（X3Y4 的 register slice，slack +1.0 ns）。MLP 同學單獨 build 時也有同樣訊息，上板結果正確。
- 失敗過的做法（寫在 `build_merged.sh` 開頭註解）：
  - post-route phys_opt 對 DDR[1] 時序沒有改善；
  - X4 欄不能整欄挖掉（SLR1 Y5～Y7 的 BUFGCE 只在 X4 欄，會 DRC HDPR-18）。
- 檢查用 tcl（Vivado batch，只讀 dcp，不寫 dcp）：

| 腳本 | 用途 |
|---|---|
| `check_cu_slr.tcl <dcp> <cu> <slr> <out>` | 某個 CU 的 cell 在各 SLR 的數量，列出跑到別的 SLR 的 cell 與 slack |
| `util_dynamic.tcl` | 每個 dynamic region pblock 的 `report_utilization` |
| `diag_ddr1_region.tcl <dcp> <out>` | DDR[1] 時序失敗路徑所在的 clock region、各區 cell 屬於哪個 CU、`report_utilization -slr` |
