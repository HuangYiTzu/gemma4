# PLE 注入 kernel 介面說明(ple_inject_hls)

**日期**:2026-11-24(cosim 2026-11-25)　**模型**:Gemma-4-E2B-it-qat-mobile-transformers　**板卡**:Alveo U280(Vitis HLS 2022.1,xcu280-fsvh2892-2L-e,5 ns)
**位置**:`hls/ple_inject/`　**狀態**:✅ C-sim 逐值 + csynth + **C/RTL cosim 通過**(無預取版:層 0/17/34 × token 0、1,6 次呼叫 0 不一致,latency 9,882~9,957 vs csynth 9,792,+0.9~1.7%;預取版 mode 0:層 17 × token 0 通過,16,221 vs 16,038,+1.1%;詳見 §5.3)+ **2023.2 cosim ✅(base)**(§5.3)+ **單獨 link ✅**(Vitis 2023.2,200 MHz 時序通過 WNS +0.005 ns,自動放在 SLR1;詳見 §5.4)　上板未做　🔶 待確認項見第 7 節

範圍:decoder 每層內 residual tap(acc2)→ Q1 → gate → GELU LUT → ×per_layer_inputs → Q3 → per_layer_projection → `acc_p`。
不含 Post_PLE RMSNorm(#8 `post_per_layer_input_norm_hls`,已完成)與 residual、PLE 前後段。

---

## 0. 一頁總覽

```
h[1536] int32 (acc2 tap, 26 bit @F=7)  ──Q1──► q1 INT8 ──MAC1(Wg 256×1536)──► acc_g 26b ──Q2──► q2 INT8
   ──LUT[l][q2+128]──► g INT16 ──× pli[l][n] INT16──► prod ──Q3──► q3 INT8 ──MAC2(Wp 1536×256)──► acc_p int32[1536]
                                                                                          └─► post_per_layer_input_norm_hls
```

| 項目 | 值 |
|---|---|
| 一次呼叫 | 1 層 × 1 token(`layer` 為參數) |
| 數值 | 與 `golden/ple_inject_golden.py` 的 `inject_layer(wide=True)` 逐值相同 |
| csynth(無預取) | 3.650 ns、所有迴圈 II = 1、9,792 cycles = 49.0 µs/層 |
| 資源(無預取) | **link 後實際(Vivado 2023.2 routed)**:LUT 18,862、FF 16,749、DSP 283、BRAM36 70、URAM 0(§5.4);csynth 估計為 DSP 137、LUT 84,894、FF 44,343、BRAM_18K 13(§5) |
| 每 token 讀 DDR | 約 27.8 MB(權重 27.5 MB + msh、h、pli),寫 215 KB |

## 1. Kernel 介面

```cpp
extern "C" void ple_inject_hls(
    const int32_t    *h,                                   // [1536]            bundle gmem_h
    const int16_t    *pli,                                 // [35][256]         bundle gmem_pli
    const ap_uint<512> *gate_w0,  const ap_uint<512> *gate_w1,    // gate pc00/pc01   bundle gmem_w0 / gmem_w1
    const ap_uint<512> *proj_w0,  const ap_uint<512> *proj_w1,    // proj pc00/pc01   bundle gmem_w0 / gmem_w1
    const ap_uint<512> *gate_msh0, const ap_uint<512> *gate_msh1, // msh  pc00/pc01   bundle gmem_w0 / gmem_w1
    int               layer,                               // 0..34(s_axilite)
    int32_t          *acc_p);                              // [1536]            bundle gmem_o
```

| 參數 | 型別 / 位寬 | 內容 | 讀寫量 / 呼叫 |
|---|---|---|---|
| `h` | int32 × 1536 | residual_addA(has_mlp=1)的 `tap_out`(acc2),26 bit 有號 @F=7,符號擴展 | 6,144 B |
| `pli` | int16 × [35][256] | per_layer_inputs @2^-10,`ple_add_top_1.out`(Host 的 `out_b`)同一個 buffer;讀 `pli[layer*256 + k]` | 512 B |
| `gate_w0/1` | 512-bit | `ple_gate_w_pc00/01.bin` 原檔直接放進 buffer | 各 196,608 B |
| `proj_w0/1` | 512-bit | `ple_proj_w_pc00/01.bin` | 各 196,608 B |
| `gate_msh0/1` | 512-bit | `ple_gate_msh_pc00/01.bin` | 各 1,024 B |
| `acc_p` | int32 × 1536 | MAC2 累加器(24 bit)符號擴展,不做任何還原或量化;直接接 `post_per_layer_input_norm_hls(const acc32_t[1536])` | 寫 6,144 B |

- 權重是**兩個 512-bit m_axi port**(`gmem_w0`、`gmem_w1`),對應 NPC=2;每個 port 算自己的完整輸出列,不跨 port 加總。
- 打包檔不需轉換:Host 把 bin 原樣載入 buffer 即可(小端、無 header)。
- 定位(word = 64 B):gate 第 n 列 → port `n/128`,word `l*3072 + (n%128)*24 + beat`;proj 第 n 列 → port `n/768`,word `l*3072 + (n%768)*4 + beat`;msh 第 n 筆 → port `n/128`,word `l*16 + (n%128)/8`,lane `(n%128)%8`(bits `[64j+31:64j]` = M,`[64j+39:64j+32]` = shift)。
- NPC 以巨集 `PLE_INJ_NPC` 表示(`RG = 256/NPC`、`RP = 1536/NPC`);top 的 port 參數目前寫死 2 個,改 NPC 要同時增減參數(`#error` 防呆)並用 `ple_inject_weights_repack.py --npc N` 重新打包。

### 1.1 預取選項(`-DPLE_INJ_PREFETCH`)

多兩個 s_axilite 參數 `mode`、`pf_layer`,片上有兩份(層 parity 0/1)權重 + msh 緩衝:

| mode | 動作 |
|---|---|
| `1` FETCH | 把 `pf_layer` 的權重 / msh 讀進 `buf[pf_layer & 1]`(不讀 h、pli,不寫 acc_p) |
| `2` COMPUTE | 用 `buf[layer & 1]` 計算 `layer` |
| `3` | 先 COMPUTE `layer`、再 FETCH `pf_layer`(同一次呼叫內是依序,不重疊) |
| `0` DIRECT | FETCH `layer` 後 COMPUTE(只保留一份計算硬體) |

緩衝在 URAM(執行時寫入,允許;`build_csim.sh` 的 `[uram-check]` 已加白名單)。**預取要有效,FETCH 呼叫必須和 attention / MLP 同時執行**(Host 用 out-of-order queue 或另一個 queue),這是排程決定,見待確認 (b)。

## 2. 數值規則

| 級 | 公式 | 常數 | 位寬 |
|---|---|---|---|
| Q1 | `q1 = clamp((h·res_M[l] + 2^(sh-1)) >> sh, -128, 127)` | `res_M/res_shift[l]`(ROM) | h 26 b,積 64 b |
| MAC1 | `acc_g[n] = Σ_k Wg[n][k]·q1[k]` | gate 權重(m_axi) | `ap_int<26>` |
| Q2 | `q2 = clamp((acc_g·Mg[n] + 2^(sh-1)) >> shg[n], -128, 127)` | gate msh(m_axi,每通道) | 積 64 b |
| LUT | `g = GELU_LUT[l][q2 + 128]` | `gelu_lut_i16`(BRAM ROM) | int16 |
| MUL | `prod = g · pli[l][n]` | — | 64 b(實測約 30 b) |
| Q3 | `q3 = clamp((prod·mul_M[l] + 2^(sh-1)) >> sh, -128, 127)` | `mul_M/mul_shift[l]`(ROM) | 積 64 b |
| MAC2 | `acc_p[n] = Σ_k Wp[n][k]·q3[k]` | proj 權重(m_axi) | `ap_int<24>`,輸出 int32 符號擴展 |

- M ∈ [2^30, 2^31);`v·M` 一律 64-bit;**round half up**(加 2^(sh-1) 後算術右移),不是 half-even;三級都夾 [-128, 127]。
- 真實常數下 shift:Q1 33~39、Q2 37~42、Q3 48~52。
- **觀察:真實常數下 .5 tie 不可能發生**。tie 需要 `v·M ≡ 2^(sh-1) (mod 2^sh)`,即 v 的尾端 0 位數 = sh-1-tz(M);實測需要 h 有 ≥29 個尾 0、acc_g ≥26 個、prod ≥42 個,都超出各自位寬。所以 half-up 與 half-even 在這條路徑上對所有合法輸入結果相同(與 RMSNorm Step0 的 half-even 不衝突);突變測試只能用定向向量抓(§4)。
- 常數表由 `gen_ple_inject_const.py` 從 `data/inj_const/` 產生 `ple_inject_const.h`(plain int 陣列)。gate 的 M/shift 不放 ROM,由 m_axi 讀 msh 檔;`gelu_lut_frac_i8` 不使用(效果已含在 mul 的 M+shift)。

## 3. 架構與排程(無預取版)

| 迴圈 | 內容 | cycles |
|---|---|---|
| Q1_LOOP | 讀 h、Q1 | 1,541 |
| MSH_LOOP / PLI_LOOP | 讀 msh(2×16 word)、pli(256) | 27 / 259 |
| MAC1_LOOP | 2 port × 每 cycle 1 beat(64 MAC)= 128 MAC/cycle,3,072 beat | 3,079 |
| GATE_ACT_LOOP | Q2 → LUT → ×pli → Q3 | 267 |
| MAC2_LOOP | 同 MAC1,3,072 beat | 3,078 |
| OUT_LOOP | 寫 acc_p | 1,539 |
| **合計** | | **9,792(48.96 µs @5 ns)** |

各段依序執行(沒有 DATAFLOW)。兩個 MAC 迴圈讀權重的需求是 2 × 64 B/cycle = 25.6 GB/s @200 MHz,高於 DDR[1] 實測約 17 GB/s,所以上板時 MAC 段會被頻寬限制(估計每層權重 786 KB / 17 GB/s ≈ 46 µs,MAC 段約由 30.8 µs 拉長到約 46 µs)。

## 4. 驗證(C-sim)

`hls/build_csim.sh ple_inject`(預取版 `ple_inject_pf`),testbench `tb_ple_inject.cpp`,在 `hls/ple_inject/` 下執行:

| 測試 | 內容 | 結果 |
|---|---|---|
| T0 | `ple_requant8` 定向向量(±0.5、±1.5、2.5 tie,±500 / 256 夾位,大位寬乘法) | 9 / 9 |
| T1 | 打包檔依定位公式讀出的 gate(35×256 列)/ proj(35×1536 列)== `*_logical.bin`,逐 byte | 0 列不同 |
| T2 | gate msh == `inj_const` 的 gate_M / gate_shift(8,960 筆),補 0 bytes 為 0 | 0 筆不同 |
| T3 | 35 層 × 124 token,pli 用 dump 的 `[layer][token][256]` 餵法,acc_p 對 `inject_acc_p_int32.bin` | 4,340 次呼叫,**0 個不一致** |
| T4 | 同上,pli 用實機的單一 token `[35][256]` buffer | 4,340 次呼叫,**0 個不一致** |
| 預取版 | T3 以「先 FETCH l+1、再 COMPUTE l 的全部 token」驗證雙緩衝不互相覆蓋;T4 每次 FETCH+COMPUTE | 同上,0 個不一致 |

不一致時 testbench 用 kernel 在 csim 留下的 q1/q2/q3 與 `inject_q*_int8.bin` 比對,印出第一個不同的層 / token / 級別 / index。

**突變測試**(`run_mutation.sh`,全部抓到):

| 突變 | 抓到的位置 |
|---|---|
| HALF_EVEN(round half even) | T0(+0.5 → 0、−1.5 → −2);真實資料不可能抓到,見 §2 |
| NO_CLAMP(不夾位) | T0(500 → −12),T3 也會因飽和元素不同 |
| LUT_NO_OFFSET(索引少 +128) | T3 layer 0 token 0,級別 Q3 |
| WRONG_LAYER(res/mul/LUT/msh 取 layer+1) | T3 layer 0 token 0,級別 Q1 |
| GATE_BOUNDARY(n=127 / 128 對調) | T3 級別 Q2,index 127 |
| PROJ_BOUNDARY(n=767 / 768 對調) | T3 級別 MAC2,index 767(2 個輸出不同) |

## 5. csynth

`hls/ple_inject/csynth/run_csynth_{base,prefetch}.tcl`(`run_bg.sh` 依序跑)。

| 版本 | clock | II | latency(cycles) | DSP | LUT | FF | BRAM_18K | URAM |
|---|---|---|---|---|---|---|---|---|
| 無預取 | 3.650 ns | 全部 1 | 9,792(48.96 µs) | 137 | 84,894 | 44,343 | 13 | 0 |
| **2023.2 csynth**(無預取,工作站) | 3.650 ns | 全部 1 | 9,792(48.96 µs) | 139 | 47,202 | 41,868 | **164** | 0 |
| 預取(`PLE_INJ_PREFETCH`) | 3.650 ns | 全部 1 | FETCH ≈ 6,169(30.8 µs);COMPUTE ≈ 9,870(49.3 µs);mode 0/3 最大 16,038 | 137 | 84,761 | 39,534 | 13 | 64 |

- **2023.2 csynth**(`cosim2023_results/csynth/.../ple_inject_hls_csynth.rpt`):BRAM_18K **164**、DSP 139、FF 41,868、LUT 47,202、URAM 0。2022.1 報告的 BRAM 13 偏低,**以 164 為準**;164 BRAM_18K ≈ 82 BRAM36,與 link 後的 BRAM36 70 同量級。DSP 139 與 link 後 283 的差異**仍未驗證**。
- BRAM(2022.1):HLS 報告 13;依 v7 §5.2 公式,GELU LUT 8,960 × 16 bit = ceil(8960/512) × 1 = **18 BRAM_18K**(報告對大型 ROM 偏低,以公式為準)。
- URAM 64 = 預取緩衝 4 個 `[2 × 3072] × 512-bit` 陣列 × 16 顆(深 6,144 > 4,096 → 2 深 × 8 寬)= 64,共 1.5 MB 雙緩衝。
- **Verilog 檢查**:無預取版 `syn/verilog` 沒有任何 `ultra`;預取版唯一的 `ram_style = "hls_ultra"` 在 `ple_inject_hls_gbuf0_V_RAM_2P_URAM_1R1W.v`(執行時寫入的權重緩衝,允許),常數表(GELU LUT 為 `block`,其餘小表為 LUT ROM)都不是 URAM。
- ~~SLR1 可用 DSP 3,008、LUT 434,560 → 本 kernel 約 DSP 4.6%、LUT 19.5%~~(csynth 估計,已作廢)。**link 後實際**:本 kernel 占 SLR1 約 LUT 4.4%(18,862 / 約 432,000)、DSP 9.2%(283 / 3,072),SLR1 可用量由 `slr_util_routed.rpt` 的已用量與百分比反推;詳見 §5.4。

### 5.1 每 token 的 DDR 量與時間

| 項目 | 每層 | 35 層 / token |
|---|---|---|
| gate + proj 權重 | 786,432 B | 27,525,120 B |
| gate msh | 2,048 B | 71,680 B |
| h + pli | 6,656 B | 232,960 B |
| **讀合計** | 795,136 B | **27,829,760 B(≈ 27.8 MB)** |
| 寫 acc_p | 6,144 B | 215,040 B |

估計時間(未上板):無預取每層 ≈ max(49 µs 計算, 46 µs 頻寬) 加上 Q1 / OUT 不重疊的部分,約 50~65 µs,35 層 ≈ **1.8~2.3 ms/token**。預取若完全藏在 attention/MLP 之後,每層只剩 COMPUTE ≈ 49 µs(35 層 ≈ 1.7 ms),**現在的計算平行度下預取幾乎沒有好處**。

### 5.2 建議(II 已是 1,瓶頸是頻寬與串行段)

1. **NPC 維持 2**:2 × 512-bit 已超過單一 DDR bank 的實測頻寬;NPC=4 在同一 bank 上不會更快,只會多 port 與資源。
2. **先做 DATAFLOW / 段落重疊**(不改數值):Q1 讀 h 與 MAC1 重疊、OUT 寫回與 MAC2 重疊,可省約 3,000 cycles(≈ 15 µs/層、0.5 ms/token)。
3. **只有在預取時加寬計算才有意義**:預取版 COMPUTE 從 URAM 讀,不受 DDR 限制,可改成每 port 每 cycle 2~4 beat(256~512 MAC/cycle),COMPUTE 降到約 3,000~4,500 cycles;代價是 DSP/LUT 約 ×2~4,URAM 需相應分割。是否值得取決於 attention/MLP 時間能否蓋住 FETCH(30.8 µs/層,上板約 46 µs),待 (b) 確認。
4. 若 DDR[1] 頻寬被 PLE 以外的 kernel 同時使用,上述時間會再拉長(見待確認 a)。

### 5.3 C/RTL cosim(2026-11-25,XSIM,Verilog)

`csynth/run_cosim.tcl`(先 csynth 再 `cosim_design -rtl verilog -trace_level none`),`run_cosim_bg.sh` 在背景跑;
testbench 同 `tb_ple_inject.cpp`,縮小為 `--layers 0,17,34 --tokens 2 --skip-t4`(cosim 在 `sol/sim/wrapc` 下執行,用 `--data` 指定資料位置)。
每次呼叫都算整層 1,536 個輸出,所以涵蓋 gate n=127/128 與 proj n=767/768 的 port 邊界列。

| 版本 | 跑的層 × token | 結果 | RTL latency(cycles) | csynth | 差異 |
|---|---|---|---|---|---|
| 無預取 | 層 0、17、34 × token 0、1(6 次呼叫,T3 dump 餵法) | **PASS,0 不一致** | min 9,882 / avg 9,895 / max 9,957 | 9,792 | +0.9% ~ +1.7% |
| 預取(`run_cosim_prefetch.tcl`,`--pf-direct` = mode 0 DIRECT) | 層 17 × token 0(1 次呼叫) | **PASS,0 不一致** | 16,221 | 16,038(mode 0 最大) | +1.1% |

- **latency 差異 < 5%**:多出的 90~165 cycles 來自 m_axi 讀取的首筆延遲與 burst 之間的握手(csynth 用理想記憶體模型),每段迴圈開頭各多幾十 cycles;cosim 的 AXI 模型沒有 DDR 頻寬限制,上板時 MAC 段仍會被 DDR[1] 頻寬拉長(§3)。
- **無 deadlock、無 m_axi 越界**:XSIM log 沒有任何 deadlock / out-of-bound / AXI 警告;所有存取都落在 testbench 給的陣列 depth 內(下表)。
- 預取版 mode 1 / 2 / 3(FETCH 與 COMPUTE 分開呼叫)只在 C-sim 驗證過(§4),cosim 只跑了 mode 0。

**每個 m_axi bundle 的實際讀寫(每次呼叫,6 次都相同)**:在 cosim 產生的 `AESL_axi_master_gmem_*.v` 暫時加上 AR/AW 握手記錄,
用同一組 test vector 重跑 XSIM 取得 trace(做完即還原;trace 在 `csynth/cosim_axi_trace/`,分析 `python -I csynth/cosim_axi_check.py` → PASS):

| bundle | 方向 | burst 數 × 長度(64 B beat) | bytes | 位址(相對各參數基底) | §5.1 預期 |
|---|---|---|---|---|---|
| `gmem_h` | 讀 | 2(64 + 32 beat) | 6,144 | [0, 6,144) | 6,144 |
| `gmem_pli` | 讀 | 1(8 beat) | 512 | [l×512, l×512+512) | 512 |
| `gmem_w0` | 讀 | 97:gate 48 × 64、proj 48 × 64、msh 1 × 16 | 394,240 | gate / proj [l×196,608, +196,608)、msh [l×1,024, +1,024),各自連續 | 393,216 + 1,024 |
| `gmem_w1` | 讀 | 同 gmem_w0 | 394,240 | 同上 | 393,216 + 1,024 |
| `gmem_o` | 寫 | 2(64 + 32 beat) | 6,144 | [0, 6,144) | 6,144 |
| **合計** | | | **讀 795,136 / 寫 6,144** | | **讀 795,136 / 寫 6,144** ✅ |

窄的參數(h int32、pli int16、acc_p int32)由 HLS 的 m_axi adapter 自動合併成 512-bit beat,所以 h 只要 96 beat、pli 8 beat。
層 0 / 17 / 34 的 gate 起點分別是 0 / 3,342,336 / 6,684,672(= l × 196,608),msh 起點 0 / 17,408 / 34,816(= l × 1,024),與定位公式一致。

**注意**:第一次執行 `run_cosim.tcl` 時曾在「Instrumenting C test bench」後回報 `file generation failed`(沒有其他訊息);
同一個腳本重跑即通過,用小 kernel 與逐項縮減 testbench 也無法重現,原因不明。若再遇到,先直接重跑。

#### 2023.2 cosim(2026-11-26,工作站,Vitis HLS 2023.2,XSIM)

`csynth/run_cosim_2023.sh <DATA> base`;原始 log 與 csynth 報告在 `cosim2023_results/`。

| 版本 | 跑的層 × token | 參數 | 結果 | RTL latency min / avg / max | csynth |
|---|---|---|---|---|---|
| 無預取(base) | 層 0、17、34 × token 0、1(6 次呼叫) | `--skip-pack-check`、`--skip-t4`(無 T4) | **PASS,T3 0 不一致**(T0、T2 也 PASS) | 9,856 / 9,876 / 9,966 | 9,792 |

- `C/RTL co-simulation finished: PASS`,log 中無 deadlock / out-of-bound。
- **沒做 m_axi trace**(讀寫量以 2022.1 的 trace 為準);**預取版未跑**。

### 5.4 v++ link(單獨 link,2026-11-25)

**目的**:只看本 kernel 在 U280 上的實際資源、SLR 位置與時序,給待確認 (a) 用。xclbin 只有平台 shell + 本 kernel,**不含 MLP 與 PLE 三個 kernel**。

| 項目 | 值 |
|---|---|
| 環境 | 工作站 ic13(Ubuntu 20.04.6),**Vitis / Vivado 2023.2**(注意:csim / csynth / cosim 是 2022.1) |
| 平台 | `xilinx_u280_gen3x16_xdma_1_202211_1` |
| connectivity | `ple_inject_link.cfg`:9 個 m_axi 參數全部 `sp=…:DDR[1]`,**不指定 `slr=`**(log 中 cfgen 指令已確認) |
| kernel 時脈 | `--kernel_frequency 200`;Requested 200 MHz,auto-scaling 算出 200.2 MHz,**實際採用 200 MHz**(`aclk_kernel_00` = DATA clock) |
| 耗時 | link 本身 **89 分鐘**(1h 29m 5s,其中 vpl 1h 28m 37s);.xo 編譯 49 秒 |
| 報告 | `hls/link_results/`:`hw_bb_locked_timing_summary_routed.rpt`、`slr_util_routed.rpt`、`kernel_util_routed.rpt`、`link.log`、`link2.log` |

**指令**(依 log 重建;.xo 編好之後只跑 link)。工作站登出會清掉一般 `nohup` 的行程(第一次 `link.log` 在 block-level synthesis 進行到 9 分 46 秒時中斷),所以要用 `setsid nohup` 讓行程脫離登入 session:

```bash
# 1) 編 .xo(49 s)
v++ -c -t hw --platform xilinx_u280_gen3x16_xdma_1_202211_1 -k ple_inject_hls \
    --kernel_frequency 200 -o ple_inject_hls.xo ple_inject_hls.cpp
# 2) 只跑 link(89 min),脫離登入 session
setsid nohup bash -c 'time v++ -l -t hw --platform xilinx_u280_gen3x16_xdma_1_202211_1 \
    --config ple_inject_link.cfg --kernel_frequency 200 \
    -o ple_inject.xclbin ple_inject_hls.xo' > link2.log 2>&1 < /dev/null &
```

**時序**(`hw_bb_locked_timing_summary_routed.rpt`,routed):

| WNS | TNS | WHS | THS | 結論 |
|---|---|---|---|---|
| **+0.005 ns** | 0.000(0 / 720,556 endpoints) | +0.006 ns | 0.000 | All user specified timing constraints are met |

- 最差 slack +0.005 ns 就在 kernel 時脈 `clk_kernel_00_unbuffered_net` 這個 domain(該 domain WNS +0.005、WHS +0.010)。**餘裕只有 5 ps**,與 MLP / PLE 一起 link 後時序會重算,整合後是否仍通過**未驗證**。
- 最差路徑**在本 kernel 內部**(報告 path 細節):`ple_inject_hls_1/inst/gmem_o_m_axi_U/bus_write/wreq_throttle/data_fifo/raddr_reg[4]` → `…/U_fifo_srl/dout_reg[449]`,即 HLS 產生的 `gmem_o`(acc_p 寫回)512-bit write throttle FIFO,不是 MAC 運算路徑。整合後若此路徑變負,可考慮的方向(未試):降低 `gmem_o` 的 `max_write_burst_length` 或讓 Vivado 放寬 placement;都不改數值。

**資源:csynth 估計 vs link 後實際**

| | LUT | FF | DSP | BRAM | URAM |
|---|---|---|---|---|---|
| csynth 估計(2022.1,§5) | 84,894 | 44,343 | 137 | 13(BRAM_18K) | 0 |
| **link 後實際**(`kernel_util_routed.rpt`,2023.2) | **18,862** | **16,749** | **283** | **70(BRAM36)** | 0 |
| 占 user budget | 1.66% | 0.70% | 3.14% | 4.03% | 0% |

- LUT / FF 實際遠低於 csynth 估計(HLS 對 64 路 int8 乘加樹的估計偏保守,Vivado 合成後大幅縮減)。
- DSP 實際 283 > 估計 137、BRAM36 70 > 2022.1 報告的 13:**原因不是 HLS 版本**——2023.2 csynth(§5)為 DSP 139、BRAM_18K 164,DSP 與 2022.1 幾乎相同。BRAM 是 2022.1 報告偏低,2023.2 的 164 BRAM_18K(≈ 82 BRAM36)與實際 70 同量級;DSP 139 → 283 的差異來源**仍未驗證**(可能是 Vivado 實作時的乘法器映射或 m_axi adapter)。
- 單位注意:csynth 的 BRAM 是 BRAM_18K,`kernel_util` 的 BRAM 是 BRAM36(budget 1,737 對應 U280 的 2,016 個 BRAM36 扣掉平台)。

**SLR 使用率**(`slr_util_routed.rpt`,**只含平台 shell + 注入 kernel,不含 MLP 與 PLE**):

| | SLR0 | SLR1 | SLR2 |
|---|---|---|---|
| CLB | 17.54% | **43.80%** | 16.69% |
| CLB LUTs | 7.98% | **25.92%**(111,985) | 8.29% |
| CLB Registers | 6.59% | 15.64% | 6.26% |
| Block RAM Tile | 10.04% | **34.60%**(232.5) | 7.44% |
| URAM | 0 | 0 | 0 |
| DSP | 0 | **286(9.31%)** | 4(0.13%) |
| SLL(跨 SLR) | SLR1↔SLR0 7,342(31.87%) | | SLR2↔SLR1 6,430(27.91%) |

- **kernel 所在 SLR = SLR1**,這是**由 DSP 分布推論,不是直接看 placement**:平台用 7 個 DSP、kernel 283 個,合計 290 = SLR0 0 + SLR1 286 + SLR2 4。SLR2 只有 4 個、SLR0 為 0,所以 kernel 至少 279 個 DSP 在 SLR1;若平台 7 個分成 SLR2 4 + SLR1 3,則 kernel 283 個全在 SLR1。平台 DSP 的實際分布與 kernel 的 placement(pblock)**未驗證**。
- SLR1 的 43.80% CLB 大部分是平台 shell(DDR[1] 控制器、XDMA、互連):平台 LUT 164,053(kernel_util)遠大於 kernel 的 18,862。
- **放得下**:本 kernel 單獨放 SLR1 很寬裕;但 SLR1 還要放 MLP 的 `mlp_engine_2` 與 PLE 三個 kernel,合起來是否放得下、時序是否通過**未驗證**,要整合 link 後才知道。

## 6. 檔案

| 檔案 | 內容 |
|---|---|
| `ple_inject_hls.h` / `.cpp` | kernel(含突變巨集 `PLE_INJ_MUT_*`、預取巨集 `PLE_INJ_PREFETCH`) |
| `ple_inject_const.h` | Q1/Q3 M+shift、GELU LUT(由 `gen_ple_inject_const.py` 產生,不要手改) |
| `tb_ple_inject.cpp` | testbench(`--data DIR`、`--tokens N`、`--layers a,b,c`、`--max-fail K`、`--skip-t4`、`--pf-direct`、`--skip-pack-check`) |
| `run_mutation.sh` | 突變測試 |
| `csynth/run_csynth_{base,prefetch}.tcl`、`run_bg.sh` | csynth |
| `csynth/run_cosim.tcl`、`run_cosim_prefetch.tcl`、`run_cosim_bg.sh` | C/RTL cosim(§5.3) |
| `csynth/cosim_axi_check.py`、`cosim_axi_trace/` | cosim 的 m_axi 位址 / 讀寫量檢查 |
| `csynth/run_link_check.sh` | v++ 單獨 link 腳本範本(實際 link 依 §5.4 的指令在工作站執行) |
| `csynth/run_cosim_2023.sh` | 2023.2 的 csynth + cosim(給工作站;base 版已執行通過,§5.3) |
| `../link_results/` | 單獨 link 的報告與 log(§5.4) |
| `handoff_tingci/` | 給庭慈併入 xclbin 的交接包(kernel、cfg、本文件、link 報告、README、SHA256SUMS) |
| `ple_inject_link.cfg` | v++ link connectivity(單獨 link 已用此檔通過) |
| `data/`、`golden/`、`docs/` | 庭慈提供的輸入(未修改) |

## 7. 待確認清單

| # | 項目 | 目前作法 | 需要誰確認 |
|---|---|---|---|
| (a) | **DDR[1] + SLR 配置**:權重、msh、pli 全接 DDR[1];`slr=` 未指定。**單獨 link(§5.4)**:工具自動把 kernel 放在 SLR1(由 DSP 分布推論),實際 LUT 18,862 / FF 16,749 / DSP 283 / BRAM36 70 / URAM 0(無預取版;預取版另加 URAM 64,未 link);SLR1(平台 + 本 kernel)CLB 43.80%、BRAM tile 34.60%、DSP 9.31%;200 MHz 時序通過但 WNS 只有 +0.005 ns。**未驗證**:SLR1 再加上 `mlp_engine_2` 與 PLE 三個 kernel 後是否放得下、時序是否仍通過。**庭慈確認**:17.3 GB/s 為 PLE 單獨量測(含計算,13,762,560 B ÷ 797 µs);DDR[1] 目前約 13.25 MiB、權重佔 99%;MLP / attention 未同時量過 | link .cfg 只寫 `sp=`,`slr=` 註解掉 | Kernel top(拿本 kernel 實際資源與 MLP 的 `slr_util_routed.rpt` 一起決定;整合 link 由庭慈執行,見 `handoff_tingci/`) |
| (b) | **35 層的呼叫排程**:注入在 Add② 之後、Post_PLE norm 之前,每層呼叫 1 次;與 attention / MLP 的順序、是否用預取版(FETCH 與 attention/MLP 並行需要 out-of-order queue)、DDR[1] 是否會與其他 kernel 同時被讀 | 無預取版為預設 | Kernel top / Host |
| (c) | **h 與 acc_p 的 bank**:`h` 需和 residual_addA 的 `tap_out` buffer 同 bank、`acc_p` 需和 `post_per_layer_input_norm_hls` 的輸入同 bank。單獨驗證時 `h`、`acc_p` 接 DDR[1];整合 bank 待 Kernel top | link .cfg 暫填 DDR[1],標 `<BANK_H>` / `<BANK_O>` 可替換 | Kernel top |
| (d) | decode 不需要 ping-pong(Host 在 35 層期間不寫 DDR[1],`pli` 整個 token 內不變);prefill 改成重疊時庭慈會先通知 | 不支援 ping-pong | Host(只有在 prefill 改成重疊時) |
| (e) | cosim 已做(2022.1,§5.3,無預取版 3 層 × 2 token、預取版 mode 0 一層通過);**單獨 v++ link 已做**(2023.2,§5.4:200 MHz 時序通過,WNS +0.005 / TNS 0 / WHS +0.006 ns,kernel 在 SLR1、放得下);**與 MLP / PLE 整合 link、上板都未做**;上板時間仍為估計;預取版未 link;**hw_emu 未做**,驗證只有 C-sim、cosim、單獨 hw link | 交接包給庭慈併入她的 xclbin | 庭慈(整合 link、上板量測) |
| (f) | ✅ **已完成(base 版)**:2023.2 cosim 層 0/17/34 × token 0/1 PASS、0 不一致,latency 9,856 / 9,876 / 9,966(§5.3)。預取版未跑、未做 m_axi trace | — | 本人(已完成) |
| (g) | **庭慈的 Vitis 版本**是否與我們的 2023.2 一致(**未確認**;本 kernel 的 link 與 2023.2 cosim 都是 2023.2) | 假設 2023.2 | 庭慈 |
