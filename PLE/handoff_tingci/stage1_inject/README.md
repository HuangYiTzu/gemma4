# PLE 注入 kernel 交接包(給庭慈:併入 PLE 的 xclbin)

2026-11-26　詳細規格見同資料夾的 `ple_inject_interface.md`(以下章節號都指它)。

## 這包有什麼

| 檔案 | 內容 |
|---|---|
| `ple_inject_hls.cpp` / `.h` / `ple_inject_const.h` | kernel 原始碼(top = `ple_inject_hls`,常數表已編進 `ple_inject_const.h`,不需另外的常數檔) |
| `ple_inject_link.cfg` | connectivity(`sp=` 全接 DDR[1],未指定 `slr=`) |
| `ple_inject_interface.md` | 介面、數值規則、驗證、csynth / cosim / link 結果、待確認清單 |
| `link_results/` | 我單獨 link 的報告:`hw_bb_locked_timing_summary_routed.rpt`、`slr_util_routed.rpt`、`kernel_util_routed.rpt` |
| `SHA256SUMS` | 以上檔案的 SHA256(`sha256sum -c SHA256SUMS` 檢查) |

**不含 `data/`**:權重與測試資料就是你給我的那幾包(`ple_inject_bin_output_npc2/`、`inj_dump/`),內容沒改,直接用你手上的原檔。

## 接口(kernel 參數名稱,`sp=` 用這些名字)

| 參數 | 型別 | bundle | 接到哪 |
|---|---|---|---|
| `gate_w0` / `gate_w1` | 512-bit m_axi | gmem_w0 / gmem_w1 | `ple_gate_w_pc00.bin` / `pc01.bin` 原檔,**DDR[1]** |
| `proj_w0` / `proj_w1` | 512-bit m_axi | gmem_w0 / gmem_w1 | `ple_proj_w_pc00.bin` / `pc01.bin`,**DDR[1]** |
| `gate_msh0` / `gate_msh1` | 512-bit m_axi | gmem_w0 / gmem_w1 | `ple_gate_msh_pc00.bin` / `pc01.bin`,**DDR[1]** |
| `pli` | int16 m_axi | gmem_pli | **你的 `out_b`**(`ple_add_top_1.out`,[35][256] INT16 @2^-10),**DDR[1]**;kernel 讀 `pli[layer*256 + k]` |
| `h` | int32 m_axi | gmem_h | residual_addA(has_mlp=1)的 tap_out(acc2,[1536]);bank 待 Kernel top(單獨 link 時暫用 DDR[1]) |
| `acc_p` | int32 m_axi | gmem_o | 輸出 [1536],接 post_per_layer_input_norm;bank 待 Kernel top(暫用 DDR[1]) |
| `layer` | int,s_axilite | control | 0..34 |

一次呼叫 = 1 層 × 1 token。kernel 名稱 `ple_inject_hls`,實例 `ple_inject_hls_1`。

## 單獨 link 的結果(§5.4)

- Vitis / Vivado **2023.2**、`xilinx_u280_gen3x16_xdma_1_202211_1`、`--kernel_frequency 200`,link 89 分鐘。
- 時序:WNS **+0.005 ns**、TNS 0、WHS +0.006 ns,all constraints met;kernel clock 實際 200 MHz。最差路徑在本 kernel 的 `gmem_o` m_axi write FIFO。**餘裕只有 5 ps,和你的 kernel 一起 link 後會重算。**
- kernel 資源:LUT 18,862、FF 16,749、DSP 283、BRAM36 70、URAM 0。
- **`slr=` 沒指定,工具自動放在 SLR1**(由 DSP 分布推論:SLR1 286 = kernel 283 + 平台;不是直接看 placement)。SLR1(平台 + 本 kernel)CLB 43.80%、LUT 25.92%、BRAM tile 34.60%、DSP 9.31%。這只含平台 shell 與注入,**不含你的三個 kernel 與 MLP**。

## 要請你做的事

1. **把 kernel 加進你的 xclbin**
   - 把 `ple_inject_link.cfg` 的 `nk=` 與 `sp=` 併進你的 link cfg:權重與 msh 的 6 個 m_axi(`gate_w0/1`、`proj_w0/1`、`gate_msh0/1`)接 **DDR[1]**;`pli` 接 DDR[1],Host 用 `setArg` 傳你的 `out_b`(同一個 buffer,不用搬)。
   - `slr=` **先不要指定**(單獨 link 時工具自己放 SLR1);若整合後時序或繞線失敗,再和 Kernel top 討論。
   - `.xo`:`v++ -c -t hw --platform xilinx_u280_gen3x16_xdma_1_202211_1 -k ple_inject_hls --kernel_frequency 200 -o ple_inject_hls.xo ple_inject_hls.cpp`(約 1 分鐘)。
   - 工作站登出會清掉 `nohup` 的行程,link 請用 `setsid nohup … < /dev/null &`(§5.4 有完整指令)。
2. **Host 載入權重(約 27.5 MB)**
   - 6 個 bin 原檔各開一個 `cl::Buffer`(DDR[1]),內容原樣寫入(小端、無 header):gate / proj 各 2 × 6,881,280 B、msh 2 × 35,840 B,共 27,596,800 B。只需載一次,35 層共用(kernel 用 `layer` 自己算偏移)。
3. **先單獨驗證數值**(在接 residual / norm 之前)
   - 用 `inj_dump/` 的 `inject_h_int32.bin`([35][124][1536])當 `h`、`inject_pli_int16.bin`([35][124][256])組成單一 token 的 [35][256] 當 `pli`(第 t 個 token:`pli[l][:] = dump[l][t][:]`)。
   - 每層每 token 呼叫一次,`acc_p` 與 `inject_acc_p_int32.bin` 的 `[l][t][:]` **逐值相同**(0 個不一致)。C-sim 與 2022.1 cosim 都已是 0 不一致(§4、§5.3)。
4. **回報**
   - 每層 kernel 時間(µs)與 35 層 / token 的總時間;估計約 50~65 µs / 層、1.8~2.3 ms / token(§5.1,未上板)。
   - DDR[1] 實際讀取頻寬(每層讀 795,136 B,cosim 已確認讀寫量,§5.3)。
   - 整合 link 後的 WNS / TNS、`slr_util_routed.rpt`、本 kernel 被放在哪個 SLR。

## 還沒驗證 / 要注意

- **2023.2 cosim base 版 PASS**:層 0/17/34 × token 0/1,0 不一致,RTL latency 9,856 / 9,876 / 9,966 vs csynth 9,792(`ple_inject_interface.md` §5.3);未做 m_axi trace、預取版未跑。第 3 步的上板數值比對仍然要做。
- 與 MLP / PLE 整合後 SLR1 是否放得下、時序是否仍通過:未驗證。
- `h` 與 `acc_p` 的 bank、35 層的呼叫排程:待 Kernel top(待確認 (b)(c))。
- 預取版(`-DPLE_INJ_PREFETCH`)沒有 link 過,這包用的是預設的無預取版。
