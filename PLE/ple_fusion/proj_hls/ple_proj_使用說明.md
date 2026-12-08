# PLE 融合模組前段 `ple_proj` 使用說明

2026-11-04 更新（依硬體整合決定 D1~D8）　林庭慈（PLE 融合模組）　給：RMSNorm 同學（RMSNorm / G1）、Kernel top 負責人

這份說明講：前段做什麼、port 長什麼樣、怎麼驗證、接到 G1 要注意什麼、還有哪些沒決定。

```
Host： token_id → Embedding LUT → raw INT2 碼 [1536] + tok_scale / tok_q
            │
            ▼
前段（本模組）： 碼 × INT8 權重（MUX，不用乘法器）→ acc ap_int<32> [35][256]
            │
            ▼
G1（羿慈）：Step0 → RMSNorm → FP32 [35][256]
            │
            ▼
後段（庭慈）：(FP32 + PLE float32) × 1/√2 → INT16 @ 2⁻¹⁰
```

## 0. 結論

- 依 2026-11-04 的決定，前段是**獨立 kernel**（D1）。輸入的碼和輸出的 acc 都是 HBM buffer，位址由 Host 啟動時傳入（D2）。
- 碼輸入固定 **int8 × 1536**（D4），packed 已移除。
- 權重 PC 數 **NPC 可調**（D7），預設 32；改法見第 3 節。
- 輸出 `ap_int<32>[8960]`，順序 `[layer][dim]`，和 G1 的 `acc` 完全相同（D6），不需要轉換。
- 驗證：C-sim 全部逐值相同（NPC=32/16/8）。NPC=32 的 csynth 時序 3.650 ns、II=1、0 DSP；cosim PASS，RTL 約 11k 拍 ≈ 55 µs/token。

## 1. 資料夾內容（`ple_fusion/proj_hls/`）

| 檔案 | 說明 |
|---|---|
| `ple_proj_使用說明.md` | 本文件 |
| `ple_proj.h` | 常數（含 NPC 參數）、型別、top 宣告 |
| `ple_proj.cpp` | 讀碼 → NPC 個 engine → collect，含 interface pragma |
| `tb_ple_proj.cpp` | C-sim / cosim testbench（讀 `../plmp_bin_output/`、`../bdry/`） |
| `proj_tb_weights.h` | testbench 共用：由邏輯陣列依 NPC 打包權重 |
| `run_csim.sh` | g++ 快速 C-sim（預設 NPC=32、16、8 各一次） |
| `run_hls.tcl` | Vitis HLS：csim → csynth → cosim（`PLE_NPC` 選 NPC） |

## 2. 運算

```
acc[n] = Σ_k mux(code[k], W[n][k])        n = 0..8959，k = 0..1535
mux：碼 {-2, -1, 0, 1} → {-2W, -W, 0, W}  （取負 / 左移 / 選擇，不用乘法器）
n = layer × 256 + dim
```

golden：`ple_proj_golden.py` 的 `ple_projection()`，每個值都必須相同。

| 量 | 型別 | 說明 |
|---|---|---|
| 權重 W | INT8，範圍 [-127, 127] | per-output-channel 對稱量化 |
| 單一 MUX 結果 | `ap_int<10>` | \|值\| ≤ 254 |
| 一個 512-bit 字的部分和 | `ap_int<16>` | 64 × 254 = 16,256 < 2¹⁵ |
| 內部累加器 | `ap_int<20>` | 理論最壞值 1536 × 2 × 127 = 390,144 < 2¹⁹ |
| 輸出 | `ap_int<32>` | 由 20 bit 符號擴展 |

全詞表實測最大 \|acc\| 是 40,677，也就是 17 bit，離 20 bit 的上限還很遠。

## 3. 介面（定案，D1~D5）

```cpp
extern "C" void ple_proj_top(
    const ap_int<8> codes_in[1536],                         // 一個 token 的碼（D4）
    const ap_uint<512> *w0, ..., const ap_uint<512> *w{NPC-1}, // NPC 個 HBM PC 的權重
    ap_int<32> acc_out[8960]);                              // [layer][dim]（D6）
```

| port | 介面 | 說明 |
|---|---|---|
| `codes_in` | m_axi `gmem_io`（D3） | 每元素一個碼 ∈ {-2,-1,0,1}，與 `bdry/codes_int8.bin` 相同；硬體只取低 2 bit，範圍外的值不檢查 |
| `w0`~`w{NPC-1}` | m_axi `gmem_w0`~，各 35×(256/NPC)×24 個 512-bit 字 | 內容就是 `plmp_weight_pcXX.bin` 原樣 |
| `acc_out` | m_axi `gmem_io`（D3） | HBM buffer，G1 的 `acc` 直接讀同一塊 |
| 所有位址、return | s_axilite | 位址由 Host 啟動 kernel 時傳入（D2） |

- 一次處理**一個 token**（D5）。`tok_q` 不經過本模組，由 Host 以 AXI-Lite 純量直接傳給 G1。
- **NPC（D7）**：編譯時 `-DPROJ_NPC=N`，N ∈ {1, 2, 4, 8, 16, 32}，預設 32。CPP = 256/N。
  NPC 改了權重就要重新打包：`plmp_quantize_and_repack.py --npc N`（輸出到 `plmp_bin_output_npcN/`）。
  latency 大約和 1/NPC 成正比（NPC=16 時 engine 要 13,440 拍）。

## 4. 碼格式（D4：int8）

硬體內部把每個碼存成 2-bit 二補數（1→`01`、−1→`11`、−2→`10`、0→`00`），也就是直接取 int8 的低 2 bit。packed 格式已依決定移除。

## 5. 硬體架構

```
codes_in ─► load_codes ─(同一份碼廣播給 NPC 個 engine)─► engine 0 … engine NPC-1 ─► collect ─► acc_out
                                                           ▲            ▲
                                                          w0     …     w{NPC-1}（各自的 HBM PC）
```

- 整個 top 是一個 DATAFLOW 區域。
- **engine**：每拍讀一個 512-bit 字（64 個 INT8 權重），做 64 個 MUX 加上加法樹，再累加。
  - 一列 1536 個權重要 24 拍。
  - 每個 PC 負責 35 個 tile × CPP 列（NPC=32 時 280 列，共 6720 拍）。
- **collect**：依 tile t → PC p → 列 r 的順序讀出，第 i 個輸出 i = t × 256 + p × CPP + r，剛好就是 `[layer][dim]` 順序。
- **HBM 排列**：沿用 `plmp_quantize_and_repack.py`，一個 tile 就是一層 decoder 的 256 維。SLR 分配 [12,12,11] 未定案（D8 交給工具），它只是 metadata，不影響 PC 檔的排列。

**效能預估**：32 個 engine 只要約 6,720 拍就能算完，但 collect 每拍只能寫出一個 32-bit 值，所以整體約 9,000 拍，200 MHz 下約 45 µs/token。G1 是 27k 拍，所以前段不是瓶頸。

## 6. 驗證（C-sim）

在 `proj_hls/` 下執行：

```
./run_csim.sh
```

- 需要 Vitis HLS 2022.1 的 include（預設 `C:/Xilinx/Vitis_HLS/2022.1/include`，可以用環境變數 `XILINX_HLS_INC` 改）和 g++（C++14）。
- 在 Git Bash 下用 msys64 的 g++ 時，`/c/msys64/ucrt64/bin` 必須在 PATH 裡，否則 g++ 會沒有任何訊息地失敗。腳本已經自動處理。

| 測試 | 內容 | 結果 |
|---|---|---|
| [1] 打包排列（NPC=32） | 32 個 PC 檔逐 byte 對照 testbench 由 `plmp_weight_int8_logical.bin` 打包的結果 | 0 / 13,762,560 不同 |
| [2] 邊界 token × 5 | `bdry/codes_int8.bin` → 硬體，對照 `bdry/proj_acc_int32.bin` 和一般乘法 | 全部 0 / 8960 不同 |
| [3] 合成碼 × 7 | 隨機 3 組、全部 −2 / −1 / +1、讓第 0 列 \|acc\| 最大的碼 | 全部 0 / 8960 不同；最大 \|acc\| = 96,160（< 2¹⁹） |

邊界 token 的詳細結果：

| 用途 | token_id | \|acc\|max | 結果 |
|---|---|---|---|
| tok_scale 最小 | 167959 | 40,068 | 相同 |
| tok_scale 最大 / \|acc\| 最小 | 532 | 2,771 | 相同 |
| \|acc\| 最大 | 201538 | 40,677 | 相同 |
| 全 0 碼（合成） | −1 | 0 | 相同 |

> 給羿慈：你說收到的 `bdry/` 檔名對不上、整批錯開一個位置。我這份資料裡的碼、acc 和 token_id 互相一致（第 [2] 項全部通過），所以應該是傳給你的那一次出了錯，你重建的 acc 也和我這份逐值相同。`tok_scale_f32.bin`、`tok_q_u32.bin` 也在 `ple_fusion/bdry/` 裡。

## 7. csynth

csim、csynth、cosim 都在同一個 Tcl 裡（`proj_hls/run_hls.tcl`），用環境變數選擇要跑的步驟和碼格式：

```powershell
cd ple_fusion\proj_hls
$env:PLE_STEPS="csim csynth cosim"; $env:PLE_NPC="32"; $env:PLE_COSIM_MODE="quick"
& "C:\Xilinx\Vitis_HLS\2022.1\bin\vitis_hls.bat" -f run_hls.tcl
```

- project 依 NPC 分開：`prj_ple_proj_npc32`、`prj_ple_proj_npc16` …（2026-11-04 以前的是 `prj_ple_proj_int8`）。
- cosim 預設 quick 模式，只跑 5 個邊界 token。
- Vitis HLS `csim_design`（自帶 GCC）結果：int8 和 packed 都是 13/13 PASS，和 g++ 版一致。

**csynth 結果**（Vitis HLS 2022.1，`xcu280-fsvh2892-2L-e`，5 ns；一次 csynth 約 32 分鐘）：

| 項目 | 結果 |
|---|---|
| 時序 | 3.650 ns（目標 5 ns） |
| ENGINE 迴圈 | II=1，迴圈深度 5 拍，6720 次 |
| Latency | 9,180 拍 = 45.9 µs/token。瓶頸是 collect（9,034 拍）；engine 是 6,825 拍、load_codes 是 1,610 拍 |
| DSP / BRAM / URAM | 0 / 0 / 0 |
| FF | 323k（全晶片 12%） |
| LUT | **547k（全晶片 41%，等於單一 SLR 的 125%）** |

LUT 的分佈：

| 來源 | 每個 | 合計 |
|---|---|---|
| m_axi 轉接器 × 32（權重 port） | 8.5k | 約 273k |
| engine × 32 | 7.8k | 約 249k |
| load_codes、collect、控制、FIFO | | 約 25k |

LUT 改善方向：

- **engine**：HLS 把每個 MUX 拆成 3 個比較加 3 個選擇（每個 engine 有 195 個 icmp、193 個 select）。可以改寫成「依 c[0] 選 W 或 2W，再依 c[1] 決定正負」，預估每個 engine 約 2k LUT，數值不變。
- **m_axi**：csynth 對轉接器的估計通常偏高，實際值要跑 Vivado 合成才知道。「32 個 port 各接一個 PC」本身也還沒和 kernel 設計核對。

## 8. 接到 G1 時要注意

- 前段輸出就是 G1 `acc` 需要的型別和順序，不需要任何轉換。
- 前段寫 HBM 的 `acc_out`，G1 讀**同一塊** buffer（D1/D6）。兩邊的 port 必須連到同一個 HBM PC（`system/build_xclbin.sh` 已處理）。
- 如果重新量化權重，`w_scale` 會跟著變，G1 的 `rmsnorm_g1_table.h` 就要重新產生。前段本身只要換權重 bin 檔。

## 9. 尚未決定 / 待確認

1. HBM PC 怎麼分給各 kernel（等 kernel top 負責人）；目前 `system/build_xclbin.sh` 用暫定分配。

## 10. 下一步

- 在 Linux + U280 上跑 `ple_fusion/system/`（v++ 產生 xclbin、Host 實測 XRT 開銷），見 `system/README.md`。
