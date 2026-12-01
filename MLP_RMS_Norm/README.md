# Gemma-4-E2B MLP + RMSNorm Accelerator on Alveo U280

以 Vitis HLS 實作的 LLM 解碼（decode）階段 FFN 區塊硬體加速器，目標平台為 Xilinx Alveo U280（3 個 SLR、32 個 HBM pseudo-channel）。
一個 token 在同一個 xclbin 內依序經過三段：

```
acc1 ──pre_feedforward_layernorm──► x_q ──MLP（gate/up → GELU → down）──► p ──post_feedforward_layernorm──► delta24
```

目前實作的是 Gemma-4-E2B **第 15 層**：INT2 權重（QAT 量化訓練取得）、INT8 activation，整條資料路徑全部為整數運算。

| 項目 | 內容 |
|---|---|
| 工具 | Vitis / Vitis HLS / Vivado **2023.2**、XRT 2.16 |
| 平台 | `xilinx_u280_gen3x16_xdma_1_202211_1` |
| Kernel 時脈 | 200 MHz |
| 模型 | Gemma-4-E2B，`hidden_size` = 1536，`intermediate_size` = 12288，第 15 層 |
| 精度 | 權重 INT2、activation INT8；MLP 輸出 down_proj 原始 INT32 MAC；整條鏈輸出 delta24（INT24 @ F=7） |
| 狀態 | build 14：上板 99/99 組測試 **bit-exact**（逐位元一致），200 MHz 時序通過 |

---

## 目錄

1. [架構](#1-架構)
2. [目前成果（build 14）](#2-目前成果build-14)
3. [檔案說明](#3-檔案說明)
4. [環境準備（第一次必做）](#4-環境準備第一次必做)
5. [C simulation（不需 FPGA）](#5-c-simulation不需-fpga)
6. [建置：kernel → link → host](#6-建置kernel--link--host)
7. [執行：sw_emu / hw_emu / 上板](#7-執行sw_emu--hw_emu--上板)
8. [結果判讀](#8-結果判讀)
9. [改用 Vitis IDE 建置](#9-改用-vitis-ide-建置)
10. [報告位置](#10-報告位置)
11. [常見問題](#11-常見問題)
12. [限制與注意事項](#12-限制與注意事項)

---

## 1. 架構

### 1.1 運算

```
acc1（1536，INT26 @ F=7）
 └─ pre_feedforward_layernorm → x_q（1536，INT8）
      ├─ gate_proj（12288 × 1536）→ g
      └─ up_proj  （12288 × 1536）→ u
                 h = GELU(g) × u            （12288，INT8）
       down_proj（1536 × 12288）→ p         （1536，原始 INT32 MAC，未 requant）
 └─ post_feedforward_layernorm（含 down_proj 的 INT8 SRQ）→ delta24（1536，INT24 @ F=7）
```

down_proj 的 requant 由 post_feedforward_layernorm 負責，所以 MLP 本身**不做**輸出量化，直接交出原始 MAC。

### 1.2 Kernel 與 CU

硬體由 **6 種 kernel、共 11 個 compute unit（CU）** 組成：

```mermaid
flowchart LR
    PL0[(PLRAM 0\nacc1 / x_q / r_g / r_u)] --> PRE[pre_ffn\nSLR1]
    PRE --> PL0
    HBM[(HBM\n32 pseudo-channels\n14.16 MB 權重)] --> MV[mlp_mover ×4\nSLR0]
    PL0 --> CT[mlp_ctrl\nSLR0]
    CT -- ctrl --> E1[mlp_engine_1\nSLR0]
    CT -- ctrl --> E2[mlp_engine_2\nSLR1]
    CT -- ctrl --> E3[mlp_engine_3\nSLR2]
    MV -- 4 條權重 lane --> E1
    MV -- 4 條權重 lane --> E2
    MV -- 4 條權重 lane --> E3
    E1 -- 部分和 --> CL[mlp_collect\nSLR0]
    E2 -- 部分和 --> CL
    E3 -- 部分和 --> CL
    CL --> PL1[(PLRAM 1\np / delta24)]
    PL1 --> POST[post_ffn\nSLR1]
    POST --> PL1
```

| Kernel | CU 數 | 位置 | 功能 |
|---|---|---|---|
| `pre_feedforward_layernorm_hls` | 1 | SLR1 | RMSNorm：讀 acc1，輸出 INT8 的 `x_q`（緊密排列，1536 B） |
| `mlp_mover` | 4 | SLR0 | 每個 CU 讀 8 個 HBM pseudo-channel（循序 burst 讀取），經 AXI-Stream 把權重送給 3 個 engine（每個 engine 收 4 條 lane） |
| `mlp_ctrl` | 1 | SLR0 | 從 PLRAM[0] 讀 `x_q`（packed INT8，每 128-bit word 16 個）與 `r_g` / `r_u`（gate / up 的 INT32 requant 乘數），廣播給 3 個 engine |
| `mlp_engine` | 3 | SLR0 / 1 / 2 | 每個有 1,545 個 DSP 的 MAC 陣列，依序計算 gate/up、GELU、down；權重 job 在同一塊 URAM 內雙緩衝。**free-running**（`ap_ctrl_none`），host 不會啟動它 |
| `mlp_collect` | 1 | SLR0 | 把 3 個 engine 的 INT32 部分和相加，寫出原始 MAC `p` 到 PLRAM[1] |
| `post_feedforward_layernorm_hls` | 1 | SLR1 | 讀 `p`，做 down_proj SRQ + RMSNorm，輸出 delta24 |

每個 DSP48E2 一次做 2 個 INT2 × INT8 乘加（權重打包，見 `mlp_dsp_mac.v`）。累加器必須留在 DSP 內部，HLS C++ 寫不出來，所以這部分用 RTL blackbox 撰寫。

### 1.3 記憶體配置（`mlp_link.cfg`）

| 記憶體 | 內容 | 使用者 |
|---|---|---|
| HBM[0..31] | 權重（每個 pseudo-channel 一份映像），host 只上傳一次 | `mlp_mover_1..4`（各 8 個） |
| PLRAM[0] | `acc1`、`x_q`、`r_g`、`r_u` | pre_ffn、`mlp_ctrl` |
| PLRAM[1] | `p`、delta24 | `mlp_collect`、post_ffn |

兩個 RMSNorm kernel 放在 SLR1、它們的 PLRAM 在 SLR0，所以 `rmsnorm_compile.cfg` + `rmsnorm_hls_pre.tcl` 把它們的 m_axi 從預設 512 bit 縮成 64 bit，減少跨 SLR0/SLR1 的 SLL。

### 1.4 RMSNorm 原始碼來源

兩個 RMSNorm kernel 來自 RMSNorm 組的 `mlp_norm_20261111` 包，11 個檔案**原封不動**放在根目錄（SHA256 與包內一致）。**不要手改**，要更新就從新的包重新複製。
不要在同一個編譯單元 include `rmsnorm_kernel.h`：它宣告的是舊版 pre_ffn；兩個 top function 的宣告以 `kernel.h` 為準。

---

## 2. 目前成果（build 14）

### 2.1 功能

上板 99 組測試，三段輸出全部 **bit-exact**：

| 測試 | 數量 | 走的路徑 |
|---|---|---|
| x_q case | 11 | MLP 自己的 corner case（`mlp_gen_x`），跳過 pre_ffn：x_q → MLP → post_ffn |
| chain case | 88 | 第 15 層的真實 acc1（`pfn_vectors.bin`：rand 12、outlier 4、extreme 8、real 64），走完整條鏈 |

### 2.2 時序與資源

| 項目 | 結果 |
|---|---|
| 時序 | 200 MHz，WNS +0.016 ns、WHS +0.006 ns |
| 每個 `mlp_engine` | DSP 1,545、URAM 128、LUT 約 78.9k、BRAM 16 |
| 4 個 `mlp_mover` 合計 | LUT 39.8k、BRAM 128 |
| pre_ffn / post_ffn | LUT 2.9k / 2.8k、BRAM 67 / 94、DSP 26 / 21 |
| 使用者區合計 | LUT 287k（25.7%）、DSP 4,682（51.9%）、URAM 384（40%） |
| SLR0↔SLR1 SLL | 15,724（68.25%） |

### 2.3 延遲（上板，opencl_trace 開啟，chain case 平均）

| 區段 | 時間 |
|---|---|
| pre_ffn | 58.2 µs |
| MLP（`mlp_ctrl` 開始 → 最後一個 MLP kernel 結束） | 154.0 µs（x_q case 為 172.6 µs） |
| post_ffn | 61.4 µs |
| **整條鏈**（pre_ffn 開始 → post_ffn 結束） | **283.2 µs**（273.7 ~ 292.5） |

這些時間來自 XRT 的 kernel 開始/結束時間戳，每次啟動都含約 40 µs 的 host 端額外開銷：pre_ffn / post_ffn 的 csynth 只有 16.4 / 16.2 µs（3,270 / 3,233 cycle）。實際硬體時間比表中短。

**理論上限（一層 MLP、一個 token）**：

| 上限 | 計算 | 時間 |
|---|---|---|
| DSP 運算峰值 | 56.6M MAC ÷（3 × 1,536 DSP × 2 MAC/cycle） | 30.7 µs |
| HBM 頻寬峰值 | 14.16 MB ÷ 460.8 GB/s | 30.7 µs |
| kernel 埠（32 × 256 bit @200 MHz） | 14.16 MB ÷ 204.8 GB/s | 69 µs |
| mover 設計（II = 4） | 14.16 MB ÷ 153.6 GB/s | 92 µs |

---

## 3. 檔案說明

### Kernel

| 檔案 | 說明 |
|---|---|
| `mlp_mover.cpp` | Kernel：HBM → 權重 lane |
| `mlp_ctrl.cpp` | Kernel：讀 packed INT8 `x_q` 與 requant 參數，廣播給 engine |
| `mlp_engine.cpp` | Kernel：MAC 陣列、GELU、down_proj |
| `mlp_collect.cpp` | Kernel：跨 SLR 加總，寫出原始 MAC `p` |
| `mlp_common.h` | MLP kernel 共用的函式與常數 |
| `kernel.h` | 所有尺寸參數與 6 個 kernel 的宣告（host 也會 include） |
| `gelu_luts.h` | 第 15 層的 GELU 查表與 `MLP_LAYER_IDX`（host 也會 include） |

### RMSNorm kernel（`mlp_norm_20261111` 包，不要修改）

| 檔案 | 說明 |
|---|---|
| `pre_feedforward_layernorm_hls.cpp`、`rmsnorm_pre_ffn_kernel.h`、`rmsnorm_pre_ffn_table.h` | pre_ffn kernel 與其常數表 |
| `post_feedforward_layernorm_hls.cpp`、`rmsnorm_kernel.h`、`rmsnorm_srq_tables.h`、`rmsnorm_gamma_table.h`、`rmsnorm_layer_scale_table.h`、`rmsnorm_step0_table.h` | post_ffn kernel 與其常數表 |
| `rmsnorm_types.h`、`fast_inv_unit.h` | 兩者共用 |

### RTL blackbox

| 檔案 | 說明 |
|---|---|
| `mlp_dsp_mac.v` | 一個 DSP48E2 的打包乘加 RTL |
| `mlp_dsp_mac.cpp` | 上面 RTL 對應的 C 模型（C simulation / sw_emu 用） |

### v++ 設定

| 檔案 | 說明 |
|---|---|
| `mlp_engine_compile.cfg` | `mlp_engine` 的 compile 設定：`pre_tcl` 指向 `mlp_blackbox.tcl` |
| `mlp_blackbox.tcl` | HLS 合成前登錄 RTL blackbox；需要同目錄的 `mlp_dsp_mac.v` / `.cpp`，執行時會在同目錄產生 `mlp_dsp_mac.json` |
| `rmsnorm_compile.cfg` | 兩個 RMSNorm kernel 的 compile 設定：`pre_tcl` 指向 `rmsnorm_hls_pre.tcl` |
| `rmsnorm_hls_pre.tcl` | 把 RMSNorm kernel 的 m_axi 縮成 64 bit |
| `mlp_link.cfg` | link 設定：HBM / PLRAM 綁定（`sp=`）、kernel 間串流（`stream_connect=`）、SLR 指定、Vivado 策略 |
| `mover_pblocks.tcl` | placement 前執行，限制各 CU 的擺放區域（pblock） |
| `mlp_replicate.tcl` | 由 `mover_pblocks.tcl` 呼叫，複製 74 條 high-fanout net；必須和它放在同一目錄 |

### Host 與參考模型

| 檔案 | 說明 |
|---|---|
| `host.cpp` | OpenCL host 程式：載入權重、執行整條鏈、逐段比對、印出 profiling |
| `help_functions.cpp` / `.h` | 讀檔與 profiling 輔助函式 |
| `mlp_model.h` | MLP golden model（`mlp_golden`）、層資料讀取、x_q 測試案例 |
| `rms_ref.cpp` / `.h` | RMSNorm 參考模型（直接呼叫 RMSNorm 組的 HLS C++ 函式）與 `pfn_vectors.bin` 讀取 |
| `tb_MLP.cpp` | C simulation testbench（逐位元比對） |

### 資料

| 路徑 | 說明 |
|---|---|
| `mlp_bin_output/layer_15/` | 第 15 層的權重（32 個 HBM channel 映像）與 scale，約 14 MB。格式說明在 `mlp_model.h` 開頭 |
| `mlp_norm_20261111/pre_ffn/tb_data/pfn_vectors.bin` | RMSNorm 組的 acc1 測試向量與 Python golden 期望值，約 23.7 MB（chain case 用） |

兩份資料的**相對路徑不要改**：找不到環境變數或參數時，host 和 testbench 會從執行目錄往上最多 6 層，依這兩個相對路徑尋找。

---

## 4. 環境準備（第一次必做）

### 4.1 載入工具

```bash
source /tools/Xilinx/Vitis/2023.2/settings64.sh   # 依你的安裝路徑
source /opt/xilinx/xrt/setup.sh
export WS=$PWD                                    # repo 根目錄，以下指令都在這裡執行
export PLATFORM=xilinx_u280_gen3x16_xdma_1_202211_1
```

確認 `$XILINX_HLS/include/ap_int.h` 存在（C simulation 和 host 編譯都需要 HLS 標頭檔）。

### 4.2 改寫 3 個絕對路徑

v++ 只接受絕對路徑，下面 3 行要改成**建置機器上 repo 的實際路徑**：

| 檔案 | 那一行 |
|---|---|
| `mlp_engine_compile.cfg` | `pre_tcl=<WS>/mlp_blackbox.tcl` |
| `rmsnorm_compile.cfg` | `pre_tcl=<WS>/rmsnorm_hls_pre.tcl` |
| `mlp_link.cfg` | `prop=run.impl_1.STEPS.PLACE_DESIGN.TCL.PRE=<WS>/mover_pblocks.tcl` |

```bash
sed -i "s|^pre_tcl=.*|pre_tcl=$WS/mlp_blackbox.tcl|"     mlp_engine_compile.cfg
sed -i "s|^pre_tcl=.*|pre_tcl=$WS/rmsnorm_hls_pre.tcl|"  rmsnorm_compile.cfg
sed -i "s|^\(prop=run.impl_1.STEPS.PLACE_DESIGN.TCL.PRE=\).*|\1$WS/mover_pblocks.tcl|" mlp_link.cfg
grep -n "pre_tcl=\|TCL.PRE=" mlp_engine_compile.cfg rmsnorm_compile.cfg mlp_link.cfg   # 確認
```

如果檔案是在 Windows 上編輯過的，先用 `sed -i 's/\r$//' *.cfg *.tcl` 去掉 CRLF，否則 v++ 會讀錯路徑。

### 4.3 磁碟空間

一次 hw 建置約需 50 GB。

---

## 5. C simulation（不需 FPGA）

用 g++ 直接編譯 kernel 原始碼（比 `vitis_hls` csim 快很多），預設跑 11 個 x_q case + 4 個 chain case，約 40 秒：

```bash
g++ -O2 -std=c++14 -w -I. -I$XILINX_HLS/include \
    tb_MLP.cpp mlp_ctrl.cpp mlp_mover.cpp mlp_engine.cpp mlp_collect.cpp \
    rms_ref.cpp pre_feedforward_layernorm_hls.cpp post_feedforward_layernorm_hls.cpp -o tb_mlp
MLP_LAYER_DIR=$WS/mlp_bin_output/layer_15 ./tb_mlp
```

| 編譯選項 / 環境變數 | 作用 |
|---|---|
| `-DMLP_NB_TESTS=5` | 只跑前 5 個手選的 x_q corner case |
| `-DMLP_NB_CHAIN=0` | 不跑 chain case（不需要 `pfn_vectors.bin`） |
| `MLP_LAYER_DIR=<dir>` | 指定層資料目錄 |
| `MLP_PFN_VECTORS=<file>` | 指定 `pfn_vectors.bin` |

在 C simulation 裡，RMSNorm 的待測電路和參考模型是同一份 C++ 程式，所以這裡驗證的是**整合**：x_q 交給 `mlp_ctrl` 的格式、原始 MAC 交給 post_ffn 的格式，以及 layer index。pre_ffn 的獨立驗證是和 `pfn_vectors.bin` 裡 Python golden 的比對（`ref_py` 欄）。

---

## 6. 建置：kernel → link → host

`<t>` 是 `sw_emu`、`hw_emu` 或 `hw`。輸出統一放在 `build/<t>/`。

```bash
T=hw                          # 或 sw_emu / hw_emu
OUT=$WS/build/$T; mkdir -p $OUT && cd $OUT
```

### 6.1 編譯 6 個 kernel（v++ -c）

6 個 kernel 互相獨立，可以同時跑（hw 約 6 分鐘）。

```bash
# MLP 的 3 個一般 kernel
for k in mlp_ctrl mlp_mover mlp_collect; do
  v++ -c -t $T --platform $PLATFORM -k $k -I$WS --save-temps --temp_dir _x/$k \
      -o $k.xo $WS/$k.cpp > compile_$k.log 2>&1 &
done

# mlp_engine：hw / hw_emu 必須加 mlp_engine_compile.cfg（sw_emu 不加）
ENG_CFG=$([ $T = sw_emu ] || echo "--config $WS/mlp_engine_compile.cfg")
v++ -c -t $T --platform $PLATFORM -k mlp_engine -I$WS --save-temps --temp_dir _x/mlp_engine \
    $ENG_CFG -o mlp_engine.xo $WS/mlp_engine.cpp > compile_mlp_engine.log 2>&1 &

# 兩個 RMSNorm kernel：hw / hw_emu 必須加 rmsnorm_compile.cfg（sw_emu 不加）
RMS_CFG=$([ $T = sw_emu ] || echo "--config $WS/rmsnorm_compile.cfg")
for k in pre_feedforward_layernorm_hls post_feedforward_layernorm_hls; do
  v++ -c -t $T --platform $PLATFORM -k $k -I$WS --save-temps --temp_dir _x/$k \
      $RMS_CFG -o $k.xo $WS/$k.cpp > compile_$k.log 2>&1 &
done
wait; ls -l *.xo        # 必須有 6 個
```

hw / hw_emu 編譯完一定要檢查（任何一項不符都**不要**拿去 link）：

```bash
grep -r "registered the mlp_dsp_mac RTL blackbox" _x/mlp_engine | head -1
grep -r "Final II = 1" _x/mlp_engine | grep slot_cycle | head -1     # II 不是 1 時計算結果會錯
grep -r "m_axi_max_widen_bitwidth = 64" _x/pre_feedforward_layernorm_hls  | head -1
grep -r "m_axi_max_widen_bitwidth = 64" _x/post_feedforward_layernorm_hls | head -1
```

### 6.2 Link（v++ -l）

`mlp_link.cfg` 裡的 `nk=` 是註解掉的（IDE 流程需要這樣），命令列要用 `--connectivity.nk` 給 CU 數與名稱。CU 名稱必須和下面完全一樣，`mlp_link.cfg` 的 `sp=`、`slr=`、`stream_connect=` 都依這些名稱撰寫。

```bash
v++ -l -t $T --platform $PLATFORM --config $WS/mlp_link.cfg \
    --connectivity.nk mlp_ctrl:1:mlp_ctrl_1 \
    --connectivity.nk mlp_mover:4:mlp_mover_1.mlp_mover_2.mlp_mover_3.mlp_mover_4 \
    --connectivity.nk mlp_engine:3:mlp_engine_1.mlp_engine_2.mlp_engine_3 \
    --connectivity.nk mlp_collect:1:mlp_collect_1 \
    --connectivity.nk pre_feedforward_layernorm_hls:1:pre_feedforward_layernorm_hls_1 \
    --connectivity.nk post_feedforward_layernorm_hls:1:post_feedforward_layernorm_hls_1 \
    --save-temps --temp_dir _x/link \
    -o binary_container_1.xclbin \
    mlp_ctrl.xo mlp_mover.xo mlp_engine.xo mlp_collect.xo \
    pre_feedforward_layernorm_hls.xo post_feedforward_layernorm_hls.xo 2>&1 | tee link.log
```

- **hw link 約 4 小時**（build 14：synth 18 分、opt 12 分、place 1.5 小時、route 1 小時、bitstream 13 分），SSH 斷線會中斷建置，請在 `tmux` / `screen` 裡執行，或用 `nohup ... &`。
- 建置期間可檢查 pblock 腳本有沒有執行：`grep -r "MLP-PBLOCK\|MLP-REPL" _x/link --include=runme.log | head`。
- emulation 不跑 placement / routing，cfg 中 `[vivado]` 段落不會生效。

### 6.3 Host（g++）

host 把 RMSNorm 組的兩個 kernel 原始碼當作 CPU 參考模型一起編譯，所以也需要 HLS 標頭檔：

```bash
g++ -std=c++17 -O2 -w -I$XILINX_XRT/include -I$WS -I$XILINX_HLS/include \
    $WS/host.cpp $WS/help_functions.cpp $WS/rms_ref.cpp \
    $WS/pre_feedforward_layernorm_hls.cpp $WS/post_feedforward_layernorm_hls.cpp \
    -L$XILINX_XRT/lib -lOpenCL -pthread -o mlp_host
```

---

## 7. 執行：sw_emu / hw_emu / 上板

### 7.1 Host 參數

```
./mlp_host <vendor> <device> <xclbin> [x_q 數] [layer 目錄] [chain 數] [pfn_vectors.bin]
```

| 參數 | 意思 |
|---|---|
| `vendor` | `Xilinx` |
| `device` | emulation 時等於平台名稱；上板時是板卡的 device 名稱（用 `xbutil examine` 查，例如 `xilinx_u280_gen3x16_xdma_base_1`） |
| `xclbin` | `./binary_container_1.xclbin` |
| `x_q 數` | x_q case 數，0 ~ 11，預設 11 |
| `layer 目錄` | 預設依 `$MLP_LAYER_DIR` 或從執行目錄往上找 `mlp_bin_output/layer_15` |
| `chain 數` | chain case 數；`-1` = 該層全部（88），`0` = 不跑；預設 -1 |
| `pfn_vectors.bin` | 預設依 `$MLP_PFN_VECTORS` 或往上找 `mlp_norm_20261111/pre_ffn/tb_data/pfn_vectors.bin` |

要看 kernel 時間的話，在執行目錄放一個 `xrt.ini`：

```
[Debug]
opencl_summary=true
opencl_trace=true
```

### 7.2 Software emulation

```bash
cd $WS/build/sw_emu
emconfigutil --platform $PLATFORM --od .
XCL_EMULATION_MODE=sw_emu ./mlp_host Xilinx $PLATFORM ./binary_container_1.xclbin 1 \
    $WS/mlp_bin_output/layer_15 1 $WS/mlp_norm_20261111/pre_ffn/tb_data/pfn_vectors.bin
```

### 7.3 Hardware emulation

```bash
cd $WS/build/hw_emu
emconfigutil --platform $PLATFORM --od .
printf '[Debug]\nopencl_summary=true\nopencl_trace=true\n[Emulation]\ndebug_mode=batch\n' > xrt.ini
XCL_EMULATION_MODE=hw_emu ./mlp_host Xilinx $PLATFORM ./binary_container_1.xclbin 1 \
    $WS/mlp_bin_output/layer_15 0
```

- 3 個各有 1,545 DSP 的 engine 逐 cycle 模擬，一個 token 可能要**數十分鐘到數小時**，案例數請設 1（上例只跑 1 個 x_q case、不跑 chain）。
- **讓它自己跑完，不要中途停止**：`summary.csv` 是程式正常結束時才寫入，中途停止會得到空檔。

### 7.4 上板

```bash
cd $WS/build/hw
unset XCL_EMULATION_MODE
printf '[Debug]\nopencl_summary=true\nopencl_trace=true\n' > xrt.ini
./mlp_host Xilinx xilinx_u280_gen3x16_xdma_base_1 ./binary_container_1.xclbin 11 \
    $WS/mlp_bin_output/layer_15 -1 $WS/mlp_norm_20261111/pre_ffn/tb_data/pfn_vectors.bin | tee run.log
```

全部 99 組約 15 秒（含載入 xclbin）。如果 host 印出 `Failed to get detect ... device`，用 `xbutil examine` 查實際的 device 名稱。

---

## 8. 結果判讀

### 8.1 Step 6：逐段比對

```
Host-Info: case  name           x_mis  ref_py   p_mis       p_min      p_max   y_mis    y_min    y_max  res
```

| 欄位 | 比對內容（全部要 bit-exact） |
|---|---|
| `x_mis` | （chain case）硬體 pre_ffn 輸出 vs `rms_ref_pre_ffn(acc1)` |
| `ref_py` | （chain case）`rms_ref_pre_ffn` vs `pfn_vectors.bin` 裡 Python golden 的期望值 |
| `p_mis` | 硬體原始 MAC `p` vs `mlp_golden(x_q)` |
| `y_mis` | 硬體 delta24 vs `rms_ref_post_ffn(golden p)` |

所有 mismatch 欄都要是 0，最後一行是 `Test Successful (99/99 cases)`。逐元素的值寫在執行目錄的 `RES.txt`。

### 8.2 Step 7：執行時間

每個 case 會列出 `K_pre_c<n>`、`K_ctrl_c<n>`、`K_mv0..3_c<n>`、`K_collect_c<n>`、`K_post_c<n>` 的開始 / 結束時間。

- **MLP 延遲**：`K_ctrl` 開始 → 最後一個 MLP kernel（mover / collect）結束。
- **整條鏈延遲**：`K_pre` 開始 → `K_post` 結束（x_q case 沒有 pre_ffn）。
- `Transfer_1` 是一次性的 14 MB 權重上傳，由所有 token 分攤，**不要**算進每個 case。
- `mlp_engine` **不會**出現在表中：它是 free-running kernel，XRT 沒有它的開始和結束時間。
- XRT 時間戳每個 kernel 約有 40 µs 的 host 端開銷，同一個 case 裡幾個 kernel 的結束時間會相差數 µs，這是 XRT 處理完成通知的順序，不是硬體順序。

圖形化檢視：`vitis_analyzer xrt.run_summary`（Application Timeline、Profile Summary）。

---

## 9. 改用 Vitis IDE 建置

repo 不含 IDE 專案檔，需要自己建立 Application Project（host `MLP`、kernel `MLP_kernels`、`MLP_system_hw_link`、system `MLP_system`），之後：

1. **匯入原始碼**
   - Host 專案（`MLP/src`）：`host.cpp help_functions.cpp help_functions.h kernel.h mlp_model.h gelu_luts.h rms_ref.cpp rms_ref.h`，加上第 3 節的 2 個 RMSNorm `.cpp` 與其全部標頭檔。
   - Kernel 專案（`MLP_kernels/src`）：`mlp_ctrl.cpp mlp_mover.cpp mlp_engine.cpp mlp_collect.cpp mlp_common.h kernel.h gelu_luts.h`，加上 RMSNorm 的 11 個檔案。
   - `mlp_dsp_mac.v`、`mlp_dsp_mac.cpp`、`mlp_blackbox.tcl`、`rmsnorm_hls_pre.tcl` **不要**匯入，留在 repo 根目錄，由 cfg 用絕對路徑引用。
2. **Hardware Functions**：在 `MLP_kernels.prj` 加入 6 個：`mlp_ctrl`、`mlp_mover`、`mlp_engine`、`mlp_collect`、`pre_feedforward_layernorm_hls`、`post_feedforward_layernorm_hls`。
3. **V++ compiler options**（Hardware 與 Emulation-HW 都要設）：
   - `mlp_engine`：`--config <WS>/mlp_engine_compile.cfg`
   - 兩個 RMSNorm kernel：`--config <WS>/rmsnorm_compile.cfg`
4. **hw_link**：在 `MLP_system_hw_link.prj` 把 Compute Units 設成 `mlp_ctrl` 1、`mlp_mover` **4**、`mlp_engine` **3**、`mlp_collect` 1、兩個 RMSNorm 各 1；`binary_container_1` 的 **V++ linker options** 填 `--config <WS>/mlp_link.cfg`（三種組態都要）。IDE 會自動把 CU 命名為 `mlp_mover_1..4` 等，和 `mlp_link.cfg` 一致。
5. **Host 編譯選項**：include path 要加 `$XILINX_HLS/include`。
6. **建置順序**：`MLP_kernels` → `MLP_system_hw_link` → `MLP` → `MLP_system`，每種組態都一樣。
7. **Run Configuration** 的 Program Arguments 依第 7.1 節填寫。

---

## 10. 報告位置

以下以命令列建置（第 6 節）的 `$OUT = $WS/build/<t>` 為準；`impl_1/` 指 `$OUT/_x/link/link/vivado/vpl/prj/prj.runs/impl_1/`。

| 報告 | 路徑 |
|---|---|
| HLS csynth 報告 | `$OUT/_x/<kernel>/reports/<kernel>/hls_reports/<kernel>_csynth.rpt` |
| HLS log | `$OUT/_x/<kernel>/<kernel>/<kernel>/vitis_hls.log` |
| link 摘要 | `$OUT/binary_container_1.xclbin.link_summary` |
| Vivado 實作 log | `impl_1/runme.log` |
| **最終時序** | `impl_1/hw_bb_locked_timing_summary_postroute_physopted.rpt` |
| 資源（整體 / 各 kernel / 各 SLR） | `impl_1/full_util_routed.rpt`、`kernel_util_routed.rpt`、`slr_util_routed.rpt` |
| 執行結果 | 執行目錄的 `RES.txt`、`summary.csv`、`xrt.run_summary`、`opencl_trace.csv` |
| hw_emu 波形 | `.run/<pid>/hw_emu/device0/binary_0/behav_waveform/xsim/*.wdb`（`xsim --gui <檔案>` 開啟） |

確切子目錄會隨 Vitis 版本略有不同，找不到時用 `find $OUT/_x -name '*csynth.rpt'`。

板卡狀態：

```bash
xbutil examine                                        # 列出板卡與 device 名稱
xbutil examine -d <BDF> -r dynamic-regions            # 已載入的 xclbin 與 CU 狀態
xbutil examine -d <BDF> -r electrical thermal         # 功耗與溫度
```

---

## 11. 常見問題

| 狀況 | 原因與處理 |
|---|---|
| `mlp_engine` 編譯時出現 `mlp_dsp_mac` undefined | `mlp_blackbox.tcl` 沒有執行：沒加 `--config mlp_engine_compile.cfg`，或 cfg 內的絕對路徑錯誤（第 4.2 節） |
| RMSNorm kernel 的 log 沒有 `m_axi_max_widen_bitwidth = 64` | 沒加 `--config rmsnorm_compile.cfg`，或路徑錯誤。不影響正確性，但 SLL 用量會大增，可能 route 失敗 |
| link 報 CU 名稱找不到（`sp=` / `stream_connect=`） | `--connectivity.nk` 的 CU 名稱和第 6.2 節不一致 |
| Hardware 建置在 `PLACE_DESIGN` 失敗 | `mlp_link.cfg` 中 `mover_pblocks.tcl` 的絕對路徑錯誤，或 `mlp_replicate.tcl` 不在同一目錄 |
| Vivado 在 `link_design`、DRC 等階段 segfault | Vivado 2023.2 偶發的工具問題，**原樣重新建置**即可 |
| host 印出 `cannot load the layer export` | 找不到 `mlp_bin_output/layer_15`。用第 5 個參數或 `MLP_LAYER_DIR` 指定 |
| host 找不到 `pfn_vectors.bin` | 用第 7 個參數或 `MLP_PFN_VECTORS` 指定；或把 chain 數設 0 |
| host 印出 `Failed to get detect ... device` | device 名稱不符，用 `xbutil examine` 查詢 |
| hw_emu 的 `summary.csv` 是空的 | 模擬被中途停止。重跑並等它自己結束 |
| 執行時間表沒有 `mlp_engine` | 正常現象，見第 8.2 節 |

---

## 12. 限制與注意事項

- **只支援第 15 層**。GELU 查表格式與 `MLP_LAYER_IDX` 是編譯期常數（`gelu_luts.h`），層資料的 activation scale 與標頭檔不符時 loader 會拒絕載入。換成其他 INT2 層（15 ~ 34）需要重新產生 `gelu_luts.h` 與層資料並重新建置；第 0 ~ 14 層是 INT4、F = 6144，目前的硬體不支援。
- RMSNorm kernel 的 `layer_idx` 是執行時參數，host 傳入 `MLP_LAYER_IDX`（15）。
- PLRAM[0] 已使用約 108 KB / 128 KB，新增 PLRAM buffer 前要先確認容量。
- SLR0↔SLR1 的 SLL 已用到 68%，在 SLR0 / SLR1 之間新增連線前要先評估 routing 風險。
