# stage2_ple_branch:residual_addA / 注入 / #8 / residual_addB 串接交接包(給庭慈)

2026-11-27(2026-11-28 更新:addA `tap_out` / #8 `y_out` 改為符號擴展的 int32,見「格式更新」)。第一階段(注入 kernel 本身)在 `../stage1_inject/`。這包的檔案都是複本,**原始碼、常數表一律不要改**。

## 這包有什麼

| 路徑 | 內容 |
|---|---|
| `src/common/` | `fast_inv_unit.h`、`rmsnorm_types.h`(共用檔,**不可更動**) |
| `src/residual/` | `residual_addA_hls.cpp`、`residual_addB_hls.cpp`、`residual_kernel.h`、`residual_layer_scalar_table.h` |
| `src/rmsnorm/` | `post_per_layer_input_norm_hls.cpp`(#8)、`rmsnorm_kernel.h`、`rmsnorm_gamma_table.h`、`rmsnorm_layer_scale_table.h`、`rmsnorm_step0_table.h`、`rmsnorm_post_attn_ple_table.h`、`rmsnorm_srq_tables.h` |
| `tb/` | `tb_ple_branch.cpp`(#8 → addB 串接)、`tb_addA_hasmlp.cpp`(addA + addB)、`run_csim.sh`、`gen_ple_branch_vectors.py`(測資產生紀錄,需原專案才能跑) |
| `data/` | `ple_branch_vectors.bin`(3,011,692 B)、`addA_hasmlp_vectors_subset.bin`(16,778,592 B) |
| `cfg/ple_branch_link.cfg` | `sp=` 範本(全接 DDR[1]) |
| `docs/` | `residual_interface_3add.md`、`RMSNorm_Residual_Interface_v7.md`(整份)、`PLE_交接說明_v6.md`、`PLE_交接說明_v6.2.md`(v6.2 取代 v6 的第 3、6、7 節) |
| `SHA256SUMS` | 上述所有檔案(不含自己);`sha256sum -c SHA256SUMS` |

include 依賴由 `g++ -MM` 實際列出(不是推測):addA / addB 只用 `residual_kernel.h` → `residual_layer_scalar_table.h`;
#8 用 `rmsnorm_kernel.h` → `rmsnorm_types.h`、`fast_inv_unit.h`、`rmsnorm_gamma_table.h`、`rmsnorm_layer_scale_table.h`、`rmsnorm_step0_table.h`,
加上 `rmsnorm_post_attn_ple_table.h`、`rmsnorm_srq_tables.h`(預設 STEP0_MODE=1;`-DRMSNORM_POST_LEGACY_STEP0` 舊版才不用,**不要加這個巨集**)。
include 路徑:`-Isrc/common -Isrc/rmsnorm -Isrc/residual`。

## #8 用的常數表(哪個表來自哪個檔案)

預設編譯路徑(不定義 `RMSNORM_POST_LEGACY_STEP0`;本包任何檔案與 `tb/run_csim.sh` 都沒有定義它,`g++ -E` 展開後確認)實際用到的只有三張表:

| 用途 | 表名 | 檔案 | 核對(2026-11-27) |
|---|---|---|---|
| Step0 M(M_FRAC 36) | `RMSNORM_STEP0_M_SRQ_PLE[35][1536]` | `rmsnorm_srq_tables.h` | 由你的 `inject_proj_weight_scale`、`proj_in_scale`、`proj_out_scale` 重算 round(s_in·ws/S_out·2^36):**0 / 53,760 不同**;ws 與 checkpoint `per_layer_projection.weight_scale` 是同一個量 |
| eps | `RMSNORM_EPS_OVER_S2_PLE[35]` | `rmsnorm_srq_tables.h` | 由你的 `proj_out_scale` 重算 round(1e-6/S_out²·2^24):**0 / 35 不同** |
| γ(F=8) | `RMSNORM_GAMMA_POST_PLE[35][1536]` | `rmsnorm_post_attn_ple_table.h` | 與 checkpoint `post_per_layer_input_norm.weight` 逐層逐通道比對 round(w·2^8):**0 / 53,760 不同**(你的 `post_ple_norm_gamma_f32.bin` 與 checkpoint 也完全相同) |

- **γ 量化(已評估,可忽略)**:#8 的 γ 在 F=8 下有 11,586 / 53,760(21.55%)通道捨入為 0(checkpoint 本身無 0 值);以真實資料(35 層 × 4 token)對浮點 γ 參考,現行 F=8 的 relMSE 1.401e-6,低於 F=7 輸出捨入下限(約 1.56e-6);最大誤差 2.33 F=7 LSB(F=10:0.94、F=12:0.60)。因 γ 型別與 rmsnorm_kernel.h 和 #5、#7、MLP 端共用,維持 F=8,不更動。分析報告 report_gamma_zero.md 不在交接包內。
- **作廢、不要使用**(只有 `-DRMSNORM_POST_LEGACY_STEP0` 舊路徑或其他 kernel 才會用到,#8 預設不讀):
  - `rmsnorm_post_attn_ple_table.h` 的 `RMSNORM_STEP0_M_POST_PLE`(舊 Step0 M 表,S_STEP0 = 2^-5)與檔頭註解的 **K 表**(舊方案的 K 值);
  - 同檔的 `RMSNORM_STEP0_M_POST_ATTN`、`RMSNORM_GAMMA_POST_ATTN` 是 post_attention_layernorm(#5)的表,與 #8 無關;
  - `rmsnorm_step0_table.h`(舊 Step0 表)、`rmsnorm_gamma_table.h` / `rmsnorm_layer_scale_table.h` 是 `rmsnorm_kernel.h` 為了編譯而 include 的,#8 不使用其中的表。
  - 這些檔仍要留在 `src/` 裡,否則編譯不過;只是不要拿來當 #8 的數字來源。

## 資料鏈與 buffer 接法

```
  r_in (INT16) ──┐
  attn (delta24) ┼─► addA(has_mlp=0) ──► acc1 ──► pre_feedforward_layernorm ─► MLP ─► post_feedforward_layernorm ─┐
                 │                       (tap_out,送 MLP 側;MLP 同學整合)                                          │ mlp (delta24)
                 └─► addA(has_mlp=1) ◄────────────────────────────────────────────────────────────────────────────┘
                          │ tap_out
                          ▼
              ┌──────────────────────────┐
              │  acc2 buffer [1536] int32 │  ← 同一塊、同 bank;生命週期保留到 addB 完成
              └──────────────────────────┘
                 │ h                     │ acc2
                 ▼                       │
     ple_inject_hls(注入)               │
                 │ acc_p [1536] int32    │
                 ▼                       │
     post_per_layer_input_norm_hls(#8)  │
                 │ y_out = delta24       │
                 ▼ ple                   ▼
                 └────────► residual_addB ──► r_out (INT16) = 下一層的 r_in
```

- **acc2 buffer**:`residual_addA_1.tap_out`(has_mlp=1 輸出)= `ple_inject_hls_1.h` = `residual_addB_1.acc2`,**同一個 cl::Buffer、同 bank**。
  注入與 addB 都要讀它,**addB 完成前不可被覆寫**(包括下一次 addA)。int32 存放,26 bit 有號;**addA 的 `tap_out` port 為 `ap_int<32>`,kernel 內明確符號擴展**(2026-11-28)。
- **acc_p buffer**:注入的 `acc_p` = #8 的 `per_layer_proj_mac_out`(同一個 buffer)。
- **ple buffer**:#8 的 `y_out`(delta24 值,port 為 `ap_int<32>`,**符號擴展的 int32**,2026-11-28)= addB 的 `ple`(addB 只讀低 24 bit)。#8 的輸入與輸出共用 bundle `gmemS`,兩個 buffer 必須同 bank。

## 每層呼叫順序(1 token × 1 層)

1. `residual_addA(r_in, attn, mlp=attn, has_mlp=0, tap_out=acc1_buf)` → acc1 給 pre_feedforward_layernorm
2. [attention / MLP 那邊:pre_feedforward → MLP → post_feedforward 產生 mlp]
3. `residual_addA(r_in, attn, mlp, has_mlp=1, tap_out=acc2_buf)`
4. `ple_inject_hls(..., h=acc2_buf, ..., acc_p=accp_buf, layer=L)`(stage1)
5. `post_per_layer_input_norm_hls(per_layer_proj_mac_out=accp_buf, layer_idx=L, y_out=ple_buf)`
6. `residual_addB(acc2=acc2_buf, ple=ple_buf, layer_idx=L, r_out=r_next)`

- `layer_idx` / `layer`:0..34,選該層常數(#8 的 M、γ、eps;addB 的 layer_scalar M)。addB 會把超出範圍的值夾到 0..34;#8 沒有夾,**必須傳 0..34**。
- `has_mlp`:0 = 只算 r_in + attn(acc1);1 = r_in + attn + mlp(acc2)。
- **has_mlp=0 時 mlp 仍會被讀(維持 burst),指標必須是合法位址**,內容不影響結果,可直接傳 attn。
- acc1 與 acc2 若用同一塊 buffer,步驟 1 的 acc1 要在步驟 3 之前被 pre_feedforward 讀完。

## 與 FFN norm 的邊界(庭慈不用處理)

addA(has_mlp=0) 的 acc1 送 `pre_feedforward_layernorm`;`post_feedforward_layernorm` 的輸出進 addA 的 `mlp`。這兩個 norm 由 MLP 同學整合。

## 格式更新(2026-11-28,你在 hw_emu 回報的符號擴展問題)

- **`residual_addA.tap_out` 與 `post_per_layer_input_norm_hls.y_out` 為符號擴展的 int32**:port 型別改為 `ap_int<32>`
  (`tap32_t` / `delta24_sx32_t`),kernel 內由 `ap_int<26>` / `ap_int<24>` 明確轉過去。數值(低 26 / 24 bit)與修改前逐位元相同,Host 可直接當 int32 讀。
- 原因:m_axi 對非 2 的冪位寬寫進 32-bit 欄位時,RTL 不保證高位符號擴展。C-sim / sw_emu 看不到,**只能在 hw_emu / 上板以 Host 讀回檢查**。
- **其他 `ap_int<24>` 輸出(post_attention_layernorm、post_feedforward_layernorm 的 `y_out`)高位不保證符號擴展,下游須只取低 24 bit**
  (以 `ap_int<24>` 讀,或 Host 端 `(v << 8) >> 8`)。
- 輸入 port 不變(addA 的 attn / mlp、addB 的 acc2 / ple 都只讀低位元)。pre_feedforward_layernorm 的 `acc1_in` 以 `ap_int<26>` 讀,修正前後都正確。
- 更動的檔案:`src/residual/residual_addA_hls.cpp`、`src/residual/residual_kernel.h`、`src/rmsnorm/post_per_layer_input_norm_hls.cpp`、
  `src/rmsnorm/rmsnorm_kernel.h`(`rmsnorm_core` / `rmsnorm_stage3` 加了預設等於原型別的 `STORE_T` 參數,其他 kernel 不受影響)、
  `tb/tb_ple_branch.cpp`、`tb/tb_addA_hasmlp.cpp`、`docs/residual_interface_3add.md`、本 README、`SHA256SUMS`。
- 驗證(2022.1,2026-11-28):`tb/run_csim.sh` 140/140、455/455 全部 0 mismatch;csynth latency / II / LUT / DSP 不變,
  FF:addA 22,687 → 23,251、#8 8,317 → 8,909(32-bit 寫出路徑)。

## 所有權

- **addA / addB 不在 MLP 同學的 xclbin 內,由整合方負責**(link 進整合的 xclbin;`cfg/ple_branch_link.cfg` 的 `nk=` / `sp=` 保留)。
- #8 與注入、PLE 同 xclbin(sp= 範本見 `cfg/`)。

## 驗證步驟

1. **C-sim**(只需 Vitis HLS 的 include 目錄;在本資料夾下):
   ```bash
   XILINX_HLS_INC=/tools/Xilinx/Vitis_HLS/2023.2/include bash tb/run_csim.sh
   ```
   期望(我這邊用 2022.1 的 include 跑過,2026-11-27):
   ```
   P8 #8 delta24 == golden          : 140/140 case(不一致元素 0)
   PB addB(acc2, #8 輸出) == r_out  : 140/140 case(不一致元素 0)
   ...
   H0 / H1 / HB : 455/455(RAND 140、BOUND 245、REAL 70)
   -> ALL PASS (bit-exact)
   ```
2. **單獨 link 驗證**:用 `cfg/ple_branch_link.cfg` link(登出會清行程,用 `setsid nohup … < /dev/null &`),Host 依 `data/ple_branch_vectors.bin`
   每筆:把 acc_p 寫進 accp_buf、acc2 寫進 acc2_buf → 呼叫 #8 → addB → 讀回 ple_buf 與 r_out,**ple、r_out 逐值相同**(0 不一致)。
3. **串接注入**:把 stage1 的注入接上,acc2_buf 當 h、pli 用 `inject_pli_int16.bin` 同層同 token,注入輸出直接進 #8;r_out 仍須逐值相同。

### 測資 `data/ple_branch_vectors.bin`(little-endian)

`char magic[8]="PLEBR001"; int32 n(=140)`;每筆 `int32 layer, token; int32 acc2[1536]; int32 acc_p[1536]; int32 ple[1536]; int16 r_out[1536]`。
35 層 × token 0、1、62、123(token 編號同 `inj_dump/`)。

- acc2 = 你的 `inject_h_int32.bin[layer][token]`;acc_p = 你的 `inject_acc_p_int32.bin[layer][token]`(原值)。
- ple = #8 的整數 golden(`rmsnorm_srq_postnorm_golden.postnorm_srq`,與 HLS 同一份表);r_out = addB 的 golden(`residual_fmt.residual_stage_B`,layer_scalar 由 checkpoint 讀取)。
- **缺的資料**:同一批 token 的 `r_in`、`attn`、`mlp` 沒有存(你的 h 是由浮點模型直接取 2^-7 定點,不是由 addA 算出來),
  所以 **r_in/attn/mlp → addA → acc2 的真實串接測不了**;addA 改用 `addA_hasmlp_vectors_subset.bin`(隨機 / 邊界 / 真實 r_in、attn + 隨機 mlp,
  `hls/residual/tb_data/addA_hasmlp_vectors.bin` 2,625 筆的子集,原樣抽出)。
- **測資限制**:你的 h 來自 float 模型(h × 2^7 取整),不是由 addA 算出;addA → acc2 這段沒有真實串接資料。
  上板整串跑時,addA 產生的 acc2 與你的 h 會有些許差異(兩者的 r_in / attn / mlp 來源不同),所以**整串上板時 acc_p / ple / r_out 不會與 dump 逐值相同**;
  逐值比對請用本檔的方式(直接把 dump 的 acc2 / acc_p 寫進 buffer)。

## 已知數字

csynth 取自 `docs/RMSNorm_Residual_Interface_v7.md` §3.8、§4.3、§5.3(v7.0,2026-11-23,**Vitis HLS 2022.1**,xcu280-fsvh2892-2L-e,5 ns):

| kernel | clock | II | latency | DSP | LUT | FF | BRAM_18K | URAM |
|---|---|---|---|---|---|---|---|---|
| `residual_addA` | 3.650 ns | 1 | 1,680 | 0 | 34,505 | 22,687 | 0 | 0 |
| `residual_addB`(LUT ROM) | 3.650 ns | 1 | 1,684 | 1 | 26,282 | 17,068 | 0 | 0 |
| `post_per_layer_input_norm_hls`(#8) | 4.823 ns | 1 | 3,230 | 27 | 13,055 | 8,317 | 162 | 0 |

- 2026-11-28 符號擴展修正後(2022.1 重跑):addA FF 23,251、#8 FF 8,909,其餘欄位不變;addB 不變。
- **#8 的 BRAM_18K:162 是正確值,csynth 報告的 28 偏低**(2026-11-28 查證):
  - csynth 報告總數 28 = `RMSNORM_STEP0_M_SRQ_PLE`(53,760 × 31 bit)估 16 + `RMSNORM_GAMMA_POST_PLE`(53,760 × 13 bit)估 8 + 兩個 x_uniform 緩衝各 2。
  - 但 16 個 BRAM_18K 只有 288 Kbit,裝不下 M 表的 1,666 Kbit;依容量公式 min(⌈words/1024⌉×⌈bits/18⌉, ⌈words/512⌉×⌈bits/36⌉),M 表至少 105、γ 表至少 53,加緩衝 4 → **162**。
  - v7 的 162 就是任務 E 用 `hls/rmsnorm/csynth/resource_table_taskE.py` 做的這個修正(表中「BRAM_18K (actual)」欄;「HLS est.」欄即 28),不是不同的 BIND_STORAGE、legacy 表或 rmsnorm_kernel.h 版本:任務 E 的 `e_ple`、修正前 `ple_pre_sx32`、修正後 `ple_sx32` 三個專案用同一支腳本都是 162 / 28。
  - 兩張表都綁 `ROM_1P impl=BRAM`(M 表在 top 以 BIND_STORAGE 指定),URAM 0。實際用量仍以 implementation 為準。

- 這三個 kernel **cosim、link、上板都未做**(v7 的狀態標記:C-sim + csynth)。
- 注入(stage1,`../stage1_inject/ple_inject_interface.md` §5.4):單獨 link 用 Vitis / Vivado **2023.2**,200 MHz、WNS +0.005 ns、LUT 18,862 / FF 16,749 / DSP 283 / BRAM36 70、自動放 SLR1。
- **版本差異**:上面的 C-sim / csynth / cosim 是 2022.1;注入的 link 與 2023.2 cosim(base 版 PASS)是 2023.2。你的 Vitis 版本是否也是 2023.2 尚未確認。

## 規則

- `src/common/fast_inv_unit.h`、`src/common/rmsnorm_types.h` **不可更動**(MLP 側也用同一份)。
- **整合時用 `rmsnorm_types.h`,不要同時 include 其他 `kernel.h`**(型別與 typedef 會重複定義)。若你的專案已有 `kernel.h`,請先通知我們。
- **文件**:`PLE_交接說明` v6 與 v6.2 都要看;**v6.2 取代 v6 的第 3、6、7 節**,其餘以 v6 為準。
- ROM 常數表(#8 的 M / γ / eps、addB 的 layer_scalar M)**不可綁 URAM**(URAM 沒有 bitstream 初始值,上板會是 0,C-sim / csynth 看不出來)。
  不要加 `-DRESIDUAL_M_URAM`(那是對照組)。
- `post_per_layer_input_norm_hls.cpp` 不要加 `-DRMSNORM_POST_LEGACY_STEP0`(舊版 Step0,數字不同)。
