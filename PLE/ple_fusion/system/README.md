# system/：三個 kernel 的 xclbin 與 Host（2026-11-04 決定 D1~D8）

> ⚠️ 這個資料夾的東西**只能在 Linux + 已安裝 U280 平台（xilinx_u280_gen3x16_xdma_1_202211_1）與 XRT 的機器上跑**。
> 庭慈的 Windows 電腦只有 U280 的晶片型號（part），可以跑 Vitis HLS 的 csim/csynth/cosim，
> 但沒有板卡平台（platform）和 XRT，所以不能 `v++ --link`、不能上板。

## 檔案

| 檔案 | 作用 |
|---|---|
| `build_xclbin.sh` | `v++ -c` 編三個 kernel → `v++ -l` 連成 `ple.xclbin`，並自動產生 HBM 連線設定、編 Host |
| `host_ple_ocl.cpp` | **OpenCL 版 Host（預設，編成 `host_ple`）**，和 G1、MLP 的 host 同一種寫法。依序啟動三個 kernel、檢查 5 個邊界 token、**實測** XRT 開銷 |
| `host_ple.cpp` | XRT native 版（編成 `host_ple_xrt`），2026-11-08 sw_emu 通過的版本，留著對照 |
| `xrt.ini` | 開 trace，用 vitis_analyzer 看 kernel 在硬體上的實際執行時間（交叉確認用） |

## 三個 kernel（D1）與資料流（D6）

```
Host ──碼 int8[1536]──► HBM ─► ple_proj_top ─► HBM acc int32[8960] ─► per_layer_projection_norm_hls ─► HBM y float32[8960] ─► ple_add_top ─► HBM INT16[8960] ─► Host
                                   ▲ w0..w{NPC-1}（HBM[0..NPC-1]）            ▲ tok_q（AXI-Lite 純量，D5）               ▲ PLE float32[8960]（Host 寫入）
```

- 所有 buffer 位址都由 Host 啟動 kernel 時當參數傳入（D2），kernel 內沒有寫死位址。
- 順序一律 [layer][dim]，k = layer×256 + dim（D6）。
- 一次一個 token（D5）、權重留在 HBM、不 batching（D7、補充 3）。
- SLR 不指定（D8）。

## 用法

```bash
source /tools/Xilinx/Vitis/2023.2/settings64.sh   # 路徑依機器
source /opt/xilinx/xrt/setup.sh
cd ple_fusion/system

# sw_emu（只驗證功能，幾分鐘）
bash build_xclbin.sh sw_emu kernels     # v++ -c ×3 → v++ -l
bash build_xclbin.sh sw_emu host        # 編 host_ple（OpenCL）與 host_ple_xrt
bash build_xclbin.sh sw_emu emconfig    # 產生 emconfig.json
cd build_sw_emu_npc32 && XCL_EMULATION_MODE=sw_emu ./host_ple Xilinx xilinx_u280_gen3x16_xdma_1_202211_1 ple.xclbin ../..

# hw（數小時，用 tmux 或 nohup）
bash build_xclbin.sh hw
cd build_hw_npc32 && ./host_ple Xilinx xilinx_u280_gen3x16_xdma_base_1 ple.xclbin ../.. 1000 100
```

- 不給 stage 就是 `all`（kernels + host + emconfig）。
- OpenCL 版參數：`host_ple Xilinx <device 名稱> <xclbin> [ple_fusion 資料夾] [R] [B]`（和 MLP host 一樣）。device 名稱：emulation 時是平台名稱，上板是 `xilinx_u280_gen3x16_xdma_base_1`；找不到時會列出看得到的 device。
- `PLE_TOKENS=1~5`：只跑前幾個 token（hw_emu 很慢時用），預設 5。
- XRT 版（`host_ple_xrt <xclbin> <資料夾> [R] [B]`）：裝置用 `PLE_DEVICE=<編號或 BDF>`，預設 0。
- 模擬模式（設了 `XCL_EMULATION_MODE`）只做正確性檢查，不量時間。
- 正確性：前段 acc 對 golden 必須逐值相同；最終 INT16 對 golden 差 ≤ 1 LSB。另外也和串接 C-sim 的 G1 輸出、INT16（`chain_data/csim_*.bin`）逐值比對；sw_emu 預期完全相同。

改 NPC（D7）：`NPC=16 bash build_xclbin.sh hw`。權重：Host 找不到 `plmp_bin_output_npc16/` 時，會自動由
`plmp_weight_int8_logical.bin` 依同一規則打包；正式版用 `plmp_quantize_and_repack.py --npc 16` 產生。

## XRT 開銷怎麼量（不估計）

`host_ple` 第 2 部分印出：

| 欄位 | 量法 |
|---|---|
| 單次（中位數） | 每個 kernel `start()`→`wait()` 的牆鐘時間，重複 R 次 |
| 背靠背平均 | 同一個 kernel 一次送 B 個 run 再一起等，總時間 / B ≈ kernel 本身執行時間 |
| XRT 開銷/次 | 單次 − 背靠背平均 |
| 一個 token 合計 | 寫入碼與 PLE + 三個 kernel + 讀回 INT16 |

cosim 的參考值（200 MHz）：前段 ≈ 11.1k 拍 ≈ 55 µs、後段 ≈ 9.2k 拍 ≈ 46 µs、G1 見 `g1_cosim/` 報告。
背靠背平均應接近這些數字；差很多就表示 HBM 或連線有問題。

## ⚠️ 暫定、等別人回覆的部分

- **HBM PC 分配**（補充 2，等 kernel top 負責人）：目前前段權重用 HBM[0..NPC-1]，
  其他 buffer 全放 `IO_PC`（預設 HBM[31]，NPC<32 時為 HBM[NPC]），可用環境變數 `IO_PC=` 改。
  規則：同一塊 buffer 被兩個 kernel 用（acc、y）時，兩邊的 port 必須連到同一個 PC。
- G1 的 `acc` 和 `y_out` 在同一個 bundle（gmemG1），所以一定在同一個 PC；這是同學的設計，沒有改。
- 和 MLP、attention kernel 怎麼接，等 kernel top 負責人。
