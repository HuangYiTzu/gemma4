# RMSNorm + Residual 硬體介面（最新整理版 v7.0）

**日期**：2026-11-23　**模型**：Gemma-4-E2B-it-qat-mobile-transformers　**板卡**：Xilinx Alveo U280（Vitis HLS 2022.1，xcu280-fsvh2892-2L-e，5 ns）

**這份文件的用途**：把目前**現行**的 RMSNorm（10 個呼叫點）與 Residual（三次加法）介面與作法整理在一處，只寫現行版本。
歷史、舊版數字與逐步過程仍在 `rmsnorm_interface.md`（v6.3，含作廢標記）與 `golden_model/residual_verification.md`（第 1～25 節）。兩者有衝突時以本文件為準。

**狀態標記**：✅ C-sim 逐位元 + csynth 通過（cosim、上板未做）　🔶 待定

---

## 0. 一頁總覽

### 0.1 鐵則

1. **所有 matmul 只輸出 INT32 MAC 原始整數**（`acc32_t`），不套 `weight_scale`、`output_activation_scale`，也不做 requantize。這些全部由 RMSNorm 的 Step0 處理。
2. **RMSNorm 輸出只有兩種格式**：Post-Norm → `delta24_t`（INT24 @ F=7），直接交給 residual；Pre-Norm → INT8 code @ 下游 matmul 的 checkpoint `input_activation_scale`，直接當 matmul 的 INT8 輸入。（q/k/v_norm 輸出 INT16 給 RoPE；G1 輸出 FP32。）
3. **所有 scale 都用 checkpoint 值**，不重新校準。
4. **常數表只能綁 BRAM ROM 或 LUT ROM，不可綁 URAM**（URAM 沒有 bitstream 初始值，上板時內容是 0）。
5. **共用檔不可改**：`hls/common/fast_inv_unit.h`（ISCAS'25 共用 rsqrt 單元）、`hls/common/rmsnorm_types.h`（型別與位寬）。

### 0.2 一層的資料流

```
r_in（INT16 @F=7）
 ├─ [1] input_layernorm ──INT8──→ q/k/v_proj ──MAC──→ [2][3][4] q/k/v_norm ──INT16──→ RoPE / Attention
 │                                                       Attention ──→ o_proj ──MAC──→ [5] post_attention_layernorm ──→ attn（INT24 @F=7）
 ① residual_addA(r_in, attn, mlp=任意合法 buffer, has_mlp=0) → acc1 = r_in + attn（INT26 @F=7）
 │    └─ [6] pre_feedforward_layernorm(acc1) ──INT8──→ gate/up → down_proj ──MAC──→ [7] post_feedforward_layernorm ──→ mlp（INT24 @F=7）
 ② residual_addA(r_in, attn, mlp, has_mlp=1)             → acc2 = r_in + attn + mlp（INT26 @F=7）
 │    └─ PLE gate(acc2) → … → per_layer_projection ──MAC──→ [8] post_per_layer_input_norm ──→ ple（INT24 @F=7）
 ③ residual_addB(acc2, ple, layer_idx)                   → r_out = sat16(((acc2 + ple) × M[layer] + 2^15) >> 16)   // × layer_scalar
r_out（INT16 @F=7）→ 下一層
```

全域：G1 `per_layer_projection_norm`（decoder 之前，每 token 一次）、G2 `model.language_model.norm`（最後，🔶）。

### 0.3 呼叫點總表

| # | 呼叫點 | 型態 | D | 輸入 | 輸出 | HLS 位置 | 狀態 |
|---|---|---|---|---|---|---|---|
| 1 | `input_layernorm` | Pre | 1536 | INT16 residual @F=7 | INT8 @ q/k/v_proj `input_activation_scale` | `hls/input_ln/` | ✅ |
| 2 | `self_attn.q_norm` | Post | 8 head × 256/512 | q_proj MAC | INT16 @ 2⁻¹⁰（飽和） | `hls/qkv/` | ✅ |
| 3 | `self_attn.k_norm`（L0～14） | Post | 256/512 | k_proj MAC | INT16 @ 2⁻¹⁴（飽和） | `hls/qkv/` | ✅ |
| 4 | `self_attn.v_norm`（L0～14，無 γ） | Post | 256/512 | v_proj MAC | INT16 @ 2⁻¹⁰（飽和） | `hls/qkv/` | ✅ |
| 5 | `post_attention_layernorm` | Post | 1536 | o_proj MAC | INT24 @F=7（不飽和） | `hls/rmsnorm/` | ✅ |
| 6 | `pre_feedforward_layernorm` | Pre | 1536 | **acc1（INT26 @F=7）** | INT8 @ gate_proj `input_activation_scale`（= up_proj） | `hls/pre_ffn/` | ✅ |
| 7 | `post_feedforward_layernorm` | Post | 1536 | down_proj MAC | INT24 @F=7（不飽和） | `hls/rmsnorm/` | ✅ |
| 8 | `post_per_layer_input_norm` | Post | 1536 | per_layer_projection MAC | INT24 @F=7（不飽和） | `hls/rmsnorm/` | ✅ |
| G1 | `per_layer_projection_norm` | Post（全域） | 35 × 256 | per_layer_model_projection MAC [8960] | FP32 [35][256] | `hls/per_layer_projection_norm/` | ✅ |
| G2 | `model.language_model.norm` | Pre（全域） | 1536 | INT16 residual | 依 LM Head 需求 | — | 🔶 |

KV 共享層（L15～34）沒有 k/v_proj，所以也沒有 k/v_norm（`layer_idx ≥ 15` 直接返回）。

---

## 1. 全域格式與型別

| 項目 | 現行 | 依據 |
|---|---|---|
| stored residual | **INT16 @ F=7**（`hid16_t`，±256） | 實測 max 86.5（L32）。F=5 → F=7 讓全硬體 Δppl 從 +9.25% 降到 +2.88%（`residual_verification.md` §14） |
| delta（三個 post-norm 輸出） | **`delta24_t` = `ap_int<24>` @ F=7**，不飽和 | 理論上限 √1536 × 128 × 2⁷ ≈ 6.4e5 < 2²³；實測 max 69,741 |
| residual 中繼值（acc1、acc2） | **`acc2_t` = `ap_int<26>` @ F=7**，不捨入、不夾位 | 只有乘完 `layer_scalar` 的結果才存回 INT16 |
| γ | 直接用 `weight`，**不加 1** | `Gemma4RMSNorm`：`normed × weight` |
| eps | 1e-6，換成整數單位 `eps / s²`（F=24）**相加** | 舊規則 `mean_sq < 1 → 1` 已不用（INT8 單位下會錯） |
| 捨入 | 輸出 SRQ 一律 **round_half_even**、夾 **[−128, 127]**（與 HF `torch.round` 相同） | 下限改 −127 會降低一致率 |

| 型別 | 定義 | 用途 |
|---|---|---|
| `act8_t` | `ap_int<8>` | Pre-Norm 輸出 INT8 code |
| `hid16_t` | `ap_int<16>` | stored residual（F=7）、q/k/v_norm 輸出 |
| `delta24_t` | `ap_int<24>` | Post-Norm 輸出 / residual 的 delta 輸入（F=7） |
| `acc2_t` / `pfn_acc1_t` | `ap_int<26>` | residual tap（acc1 / acc2，F=7），m_axi 上每元素 int32 符號擴展 |
| `acc32_t` | `ap_int<32>` | matmul MAC 原始整數 |
| `ms_t` | `ap_ufixed<56,32,AP_RND>` | mean_sq（F=24） |
| `rsq_t` | `ap_ufixed<32,12>` | inv_rms（F=20） |
| `ssq_t` | `ap_ufixed<64,42>` | 平方和 |

---

## 2. 作法：方案 Q（所有呼叫點共用的思路）

**核心觀察**：真實模型中，每個 `QuantizedLinear` 的輸入、輸出都做 INT8 SRQ（per-tensor scale、round_half_even、[−128, 127]）。所以 RMSNorm 的硬體只要**逐位元重現 SRQ**，就能和真實模型在同一個 INT8 格點上，而且 RMSNorm 對整體縮放不敏感：`x / rms(x)` 中，整條向量共用的 scale 會消掉。

### 2.1 Post-Norm（輸入是 matmul MAC）

```
Step0（= 該 Linear 的輸出 SRQ）：
  M[l][n] = round(s_in × weight_scale[l][n] / S_out[l] × 2^M_FRAC)          // int32，|M| < 2^31
  q[n]    = clamp(round_half_even(mac[n] × M[l][n] >> M_FRAC), −128, 127)     // INT8
Stage1：mean_sq = Σq² × (ms_t)(1/D) + eps/S_out²[l]，下限 2^-12
Stage2：inv = fast_inv_unit<ms_t, rsq_t>(mean_sq)                             // F=20
Stage3：y = round(q × inv_raw × γ_int >> shift)                              // 一次捨入
```

- **為什麼需要 Step0**：`weight_scale` 是 per-channel，各元素單位不同，必須先對齊成同一個 scale 才能算 mean(x²)。方案 Q 直接用該 Linear 的 `S_out` 對齊，也就是重現模型本來就有的輸出 SRQ，所以結果與真實模型一致（Step0 一致率 99.9997～99.9999%，不一致的全是 .5 臨界 ±1）。
- **S_out 在 q / rms(q) 中消掉**，輸出格式與 S_out 無關。
- **M_FRAC 的選法**：取使 max|M| < 2³¹ 的最大值，並要求 min|M| ≥ 2¹⁵（每張表一個值）。
- **eps 不可省**：post_feedforward 的 eps/S_out² 最大 0.216，拿掉時真實資料 2.3% 元素差 1～10 LSB。
- **為什麼 Stage1 下限是 2⁻¹² 而不是 1**：INT8 單位下，單一非零的向量 mean_sq = 1/1536；舊的「< 1 → 1」會讓這種向量輸出錯。下限只保護 `fast_inv_unit` 的輸入範圍。
- **Stage3 只有一次捨入**：不左移、不中途捨入，乘積全寬（`ap_int<64>`）。

### 2.2 Pre-Norm（輸入是 residual，輸出直接是下游 matmul 的 INT8 輸入）

```
Stage1：mean_raw = Σx² × 10923 + eps_raw[L]        // 10923 = (ms_t)(1/1536) 的 F=24 原始整數；eps_raw = eps/s_x² = 274,878
        下限 2^-12（Pre 的 acc1 版另外在 2^56−1 飽和）
Stage2：inv_raw = fast_inv_unit<ms_t, rsq_t>(mean_raw)
Stage3 + requant（一次完成）：
  C[L][c] = round(γ[L][c] / s_in[L] × 2^C_FRAC[L])   // γ 與 1/s_in 折成一個 32-bit 常數
  code[c] = clamp(round_half_even(x[c] × inv_raw × C[L][c] >> (20 + C_FRAC[L])), −128, 127)
```

- **為什麼不需要 Step0**：residual 整條向量共用 F=7，scale 在比值中消掉。
- **為什麼 γ 和 1/s_in 折成一個 C、逐層 C_FRAC**：γ / s_in 跨層差約 2²⁰，單一 C_FRAC 無法同時讓所有層 min|C| ≥ 2¹⁵ 且 max|C| < 2³¹。舊做法（γ 表 + 每層 INV_SCALE + 中途捨入）有兩次捨入，而且要另外處理 underflow。
- **乘積全寬、不截斷**：input_ln 用 `ap_int<81>`，pre_ffn 用 `ap_int<91>`，夾位是全寬比較。

### 2.3 共用 `fast_inv_unit`

全系統唯一一份 rsqrt 核心（`hls/common/fast_inv_unit.h`，沿用 ISCAS'25 論文架構：Leading-One Detector → magic constant seed `0x5f3759df` → FP 轉定點重建 → 2 次 Newton-Raphson）。**不可修改**。它的近似是 Pre-Norm 與 F=7 對照組之間 ±1 差異的主要來源（見 3.6）。

---

## 3. 各呼叫點

### 3.1 `input_layernorm`（#1）✅ — `hls/input_ln/`（交接規格：`hls/input_ln/input_layernorm_interface.md`）

- `input_layernorm_hls(const ap_int<16> residual_in[1536], int layer_idx, ap_int<8> x_in_out[1536])`，m_axi `gmemS`。
- 作法：2.2 的 Pre-Norm，**和 q/k/v_proj 的輸入 SRQ 合成一個 top**，輸出就是 q/k/v_proj 的 INT8 輸入。
- s_in = checkpoint `self_attn.q_proj.input_activation_scale`（k/v 與 q 逐層相同，產生腳本 assert）。C_FRAC 逐層 15～24；γ 逐通道（每層 232～737 種值）。
- 驗證：C-sim 2,688,000 元素 0 mismatch；真實模型對 F=7 對照組 99.876%；e2e 只換本 kernel：Δppl B−A −1.60% [−2.92, −0.26]。
- csynth：3.650 ns、II=1、latency 3,244、DSP 34、LUT 14,664、FF 9,924、BRAM 107、URAM 0。

### 3.2～3.4 `q_norm` / `k_norm` / `v_norm`（#2～4）✅ — `hls/qkv/`（交接規格：`hls/qkv/qkv_norm_interface.md`）

| | q_norm | k_norm | v_norm |
|---|---|---|---|
| top | `q_norm_hls(const acc32_t q_mac_in[8*512], int, hid16_t q_out[8*512])` | `k_norm_hls(const acc32_t[512], int, hid16_t[512])` | `v_norm_hls(const acc32_t[512], int, hid16_t[512])` |
| 範圍 | Step0 整個 q_proj 輸出；Stage1～3 逐 head（8 head 時間多工） | 1 head | 1 head |
| head_dim | 256；`layer % 5 == 4` 為 512 | 同左 | 同左 |
| Step0 M_FRAC | 34 | 36 | 36 |
| γ | **每層一個常數**（checkpoint 中各通道相同），F=14 | 每層一個，F=15 | 無 γ |
| 輸出 | INT16 @ 2⁻¹⁰，飽和 | INT16 @ 2⁻¹⁴，飽和 | INT16 @ 2⁻¹⁰，飽和 |
| 層 | 0～34 | 0～14（≥15 直接返回） | 0～14（≥15 直接返回） |
| csynth | latency 7,025 / 13,169（sliding / full），DSP 28，BRAM 172 | latency 1,744，DSP 28，BRAM 17 | latency 1,742，DSP 25，BRAM 17 |

- 作法：2.1 的 Post-Norm，Stage3 先算每 head 的 `g_inv = inv_raw × γ`，每元素一次乘法，round half-up。
- 已通過 Attention 同學的 `tb_attention.py --tests norm_dump`。

### 3.5 `post_attention_layernorm`（#5）✅ — `hls/rmsnorm/post_attention_layernorm_hls.cpp`

- `post_attention_layernorm_hls(const acc32_t o_proj_mac_out[1536], int layer_idx, delta24_t y_out[1536])`。
- 作法：2.1；Step0 = o_proj 輸出 SRQ，M 表 `RMSNORM_STEP0_M_SRQ_ATTN`，M_FRAC 36；γ `RMSNORM_GAMMA_POST_ATTN`（F=8）；shift 21 = 20 + 8 − 7。
- 驗證：真實模型 Step0 一致率 99.999749%。
- csynth：4.823 ns、II=1、latency 3,230、DSP 27、LUT 13,055、FF 8,318、BRAM 162、URAM 0。

### 3.6 `pre_feedforward_layernorm`（#6）✅ — `hls/pre_ffn/`（交接規格：`hls/pre_ffn/pre_feedforward_layernorm_interface.md`）

- `pre_feedforward_layernorm_hls(const ap_int<26> acc1_in[1536], int layer_idx, ap_int<8> y_out[1536])`，m_axi `gmemS`。
- **輸入**：acc1 = r_in + attn，即 `residual_addA(has_mlp=0)` 的 `tap_out`，寬值直接接，不捨入、不夾位。
- **輸出**：gate_proj / up_proj 共用的 INT8 code [−128, 127]，實數 = code × checkpoint `mlp.gate_proj.input_activation_scale`（與 up_proj 35 層 bit-identical；MLP 負責人已確認）。gate/up 直接當 INT8 輸入，不再量化。
- 作法：2.2 的 Pre-Norm，輸入 26 bit：ssq 用 `ap_uint<61>` 精確累加；mean_raw > 2⁵⁶ − 1 時**飽和不繞回**（支援整數 rms < 65,536；實測最大 1,368.6，餘裕 47 倍）。
- **為什麼改版**（舊版 `hls/rmsnorm/pre_feedforward_layernorm_hls` 輸入 INT16、scale 為重新校準值，已作廢）：
  1. 舊的輸出 scale 是 WikiText 重新校準值（`global_max/127`），與 gate/up 訓練與 MLP 端使用的 checkpoint 值最多差 8.82 倍。
  2. 輸入必須是 Add① 的 acc1，舊版吃的是 INT16 residual。
- **偏離**：min|C| ≥ 2¹⁵ 在 layer 1 通道 777（C = 28,809，2^14.8）、layer 9 通道 1295（C = −7,717，2^12.9）不成立（γ 層內範圍約 2¹⁸）。產生腳本以白名單放行這兩個通道，並 assert C 捨入誤差 ≤ 2⁻¹⁰ LSB。
- 驗證：C-sim 4,730,880 元素 0 mismatch（含飽和 case）；8 種突變全抓到；真實模型對 F=7 對照組 **99.749%**，全部 ±1，夾位元素 99.969%。來源分析：把 fast_inv_unit 換成精確 1/sqrt → 99.975%，再把 1/1536 換精確 → 99.9999%；錯誤率隨 |code| 上升（0.18% → 0.64% → 1.17%），不集中在特定層或通道，所以接受為 fast_inv_unit 的已知近似。和 input_ln（99.876%）的差別：pre_ffn 的 s_in 較小 → |code| 較大 → ±1 翻轉較多。
- csynth：3.650 ns、II=1、latency 3,243、DSP 35、LUT 14,145、FF 9,123、BRAM 109、URAM 0。

### 3.7 `post_feedforward_layernorm`（#7）✅ — `hls/rmsnorm/post_feedforward_layernorm_hls.cpp`（交接規格：`hls/mlp_norm/package/mlp_norm_20261111/post_feedforward_layernorm_interface.md`）

- `post_feedforward_layernorm_hls(const acc32_t down_proj_mac_out[1536], int layer_idx, delta24_t y_out[1536])`。
- **輸入**：down_proj 的 INT32 MAC 原始整數 `mac[c] = Σ_k x_int8[k] × W_int[c][k]`，不含 bias / scale，不做 requantize。`x_int8 = clamp(round_half_even(x / s_in), −128, 127)`，s_in = `down_proj.input_activation_scale`。D_in = 6,144，|mac| ≤ 6,144 × 128 × 8 = 6,291,456 < 2³¹。
- 作法：2.1；Step0 = down_proj 輸出 SRQ（由 RMSNorm 做，MLP 端不要做），M_FRAC 34，γ `RMSNORM_GAMMA_POST`（F=8）。
- 輸出 `delta24_t` @ F=7 交給 `residual_addA(has_mlp=1)` 的 `mlp`，不飽和、不縮放。
- 驗證：C-sim 4,139,520 元素 0 mismatch（含真實 MAC 64 token × 35 層、理論 MAC 上限）；真實模型 Step0 一致率 99.999900%。
- csynth：4.823 ns、II=1、latency 3,230、DSP 27、LUT 13,086、FF 8,339、BRAM 162、URAM 0。

### 3.8 `post_per_layer_input_norm`（#8）✅ — `hls/rmsnorm/post_per_layer_input_norm_hls.cpp`

- `post_per_layer_input_norm_hls(const acc32_t per_layer_proj_mac_out[1536], int layer_idx, delta24_t y_out[1536])`。
- 輸入 per_layer_projection（256 → 1536）MAC 原始整數；作法同 2.1，M_FRAC 36，γ `RMSNORM_GAMMA_POST_PLE`。
- 輸出 `delta24_t` @ F=7 交給 `residual_addB` 的 `ple`。
- 驗證：真實模型 Step0 一致率 99.999787%。
- csynth：4.823 ns、II=1、latency 3,230、DSP 27、LUT 13,055、FF 8,317、BRAM 162、URAM 0。

### 3.9 G1 `per_layer_projection_norm` ✅ — `hls/per_layer_projection_norm/`

- `per_layer_projection_norm_hls(const ap_int<32> acc[8960], ap_uint<24> tok_q, float y_out[8960])`；decoder 之前每 token 一次，35 個 256 維切片。
- 作法：`x = acc × w_scale[c] × tok_scale`，Step0 `x_u = (acc × M × t_q + 2³⁶) >> 37`（S_G1 = 2⁻²⁶，`ap_int<80>`）；Stage1 `Σ/256 + EPS_INT`（eps 相加，`g1_ms_t = ap_ufixed<72,48>`）；Stage2 共用 fast_inv_unit（輸入先右移 8 位、輸出再乘回 2⁻⁴）；Stage3 用 float 乘 γ，輸出 FP32。型別與常數表完全獨立。
- 驗證：16/16 token max_abs_diff ≤ 1.07e-4。csynth：4.898 ns、II=1、latency 約 27k、DSP 40、BRAM 83、URAM 0。

### 3.10 G2 `model.language_model.norm` 🔶

Pre 型，輸入最後一層 residual INT16 @ F=7；輸出格式待 LM Head 決定。可直接沿用 2.2 的 Pre-Norm 架構。

---

## 4. Residual（三次加法）✅ — `hls/residual/`（交接規格：`hls/residual/residual_interface_3add.md`）

### 4.1 介面

```cpp
void residual_addA(const hid16_t r_in[1536], const delta24_t attn[1536], const delta24_t mlp[1536],
                   int has_mlp, acc2_t tap_out[1536]);
void residual_addB(const acc2_t acc2[1536], const delta24_t ple[1536], int layer_idx, hid16_t r_out[1536]);
```

| | addA, has_mlp = 0（第 1 次） | addA, has_mlp = 1（第 2 次） | addB |
|---|---|---|---|
| 計算 | acc1 = r_in + attn | acc2 = r_in + attn + mlp | r_out = sat16(((acc2 + ple) × M[L] + 2¹⁵) >> 16) |
| 輸出給 | pre_feedforward_layernorm | PLE gate 與 addB | 下一層（stored residual） |
| 範圍 | \|acc1\| ≤ 2¹⁵ + 2²³ | \|acc2\| ≤ 2¹⁵ + 2²⁴ | INT16 |

- **mlp 指標規則**：has_mlp = 0 時 mlp 仍會被讀（維持 m_axi burst），**必須是合法位址**，內容不影響結果（可直接傳 attn）。
- 無 PLE 的層：addB 的 `ple` 傳全 0。
- bundle：addA `gmemA0～3`、addB `gmemB0～2`，不共用，可放不同 HBM bank。
- `M[L]` = round(layer_scalar × 2¹⁶)（Q0.16，35 層 0.027～0.89，round half-up），預設 LUT ROM。

### 4.2 作法與原因

1. **序列式更新**（HF `Gemma4TextDecoderLayer.forward`）：Add① 的結果是 MLP 分支的輸入，Add② 的結果是 PLE 分支的輸入，`layer_scalar` 在三個都加完後只乘一次。
2. **方案 A（採用）**：三分支先整數加總，最後乘一次 `layer_scalar`、捨入一次。方案 B（各項先乘再加，四次捨入）在抽樣層 MSE 全部較大。
3. **中繼值寬位寬、不飽和**：acc1 / acc2 用 `ap_int<26>`（INT16 + 2 × INT24 的精確上界）。實測 acc1 max 18,204（142.2，L0）、acc2 max 77,703（607.1，L14），都超過 INT16 @ F=7 的 ±256。只有乘完 `layer_scalar` 的值才存回 INT16（實測 max 86.5）。
4. **為什麼拆兩段（A / B）**：PLE 分支要用 Add② 之後的值，單段 kernel 無法表達這個順序依賴。拆成兩個無狀態 kernel，acc2 緩衝由上層持有。
5. **為什麼 A 加 has_mlp**：MLP 分支要 Add① 的 acc1，但 mlp 要等 MLP 算完才有，所以 A 在一層內用兩次。實作試過三種寫法：迴圈內條件讀（mlp 失去 burst）、兩個迴圈（FF +15%）、**單一迴圈無條件讀、has_mlp = 0 時遮成 0（採用，LUT +0.31%、FF +0.17%）**。
6. 單段 `residual_layer_hls` 保留作回歸比對。

### 4.3 驗證與資源

- has_mlp = 1 的輸出與加旗標前逐位元相同（SHA256 相同）；A + B 對單段 kernel 1,681 / 1,681；35 層串接 mismatch 0；has_mlp = 0 隨機 / 邊界 / 真實 2,625 筆全部相同；突變都抓到。
- csynth：

| kernel | clock | II | latency | DSP | LUT | FF | BRAM | URAM |
|---|---|---|---|---|---|---|---|---|
| `residual_addA` | 3.650 ns | 1 | 1,680 | 0 | 34,505 | 22,687 | 0 | 0 |
| `residual_addB`（LUT ROM） | 3.650 ns | 1 | 1,684 | 1 | 26,282 | 17,068 | 0 | 0 |

---

## 5. 常數表與資源

### 5.1 常數表（全部用 checkpoint 以 `safetensors.safe_open` 產生）

| 表 | 呼叫點 | 型別 / 形狀 | 產生腳本 |
|---|---|---|---|
| `ILN_C` / `ILN_C_FRAC` / `ILN_EPS_RAW` | #1 | int32 [35×1536] / [35] / [35] | `hls/input_ln/generate_input_ln_tables.py` |
| `QKV_STEP0_M_{Q,K,V}`、`QKV_GAMMA_{Q,K}`、`QKV_EPS_OVER_S2_*` | #2～4 | int32 86,016 / 4,608 / 4,608；int16 [35] / [15] | `hls/qkv/generate_rmsnorm_qkv_const_tables.py` |
| `RMSNORM_STEP0_M_SRQ_{ATTN,MLP,PLE}`、`RMSNORM_EPS_OVER_S2_*` | #5、7、8 | int32 [35][1536]；uint32 [35] | `golden_model/generate_rmsnorm_srq_tables.py` |
| `RMSNORM_GAMMA_POST` / `_POST_ATTN` / `_POST_PLE` | #7 / 5 / 8 | int16 [35][1536]，F=8 | `golden_model/generate_rmsnorm_const_tables.py` |
| `PFN_C` / `PFN_C_FRAC` / `PFN_EPS_RAW` | #6 | int32 [35×1536] / [35] / [35] | `hls/pre_ffn/generate_pre_ffn_tables.py`（預設 `--scale-source checkpoint`） |
| `RMSNORM_G1_STEP0_M`、G1 γ | G1 | int32 [8960]；float [256] | `hls/per_layer_projection_norm/generate_g1_const_tables.py` |
| residual `M[35]` | addB | Q0.16 | residual golden（`layer_scalar`） |

**已作廢、只為編譯保留**：`RMSNORM_GAMMA_PRE`、`RMSNORM_INV_GATE_UP_SCALE*`（重新校準 scale）、`RMSNORM_PRE_DROP_BITS`、`RMSNORM_STAGE3_SHIFT_PRE`、`RMSNORM_STEP0_M_POST`（舊 Step0）。`rmsnorm_kernel.h` 會 include 它們，但現行路徑不使用。

### 5.2 儲存規則

- 大表在 top 內 `#pragma HLS BIND_STORAGE ... type=ROM_1P impl=BRAM`；小表（[35]）由 HLS 放 LUT ROM。
- **不可綁 URAM**（C-sim / csynth 都看不出錯，上板才會全 0）。`hls/build_csim.sh` 開頭的 `[uram-check]` 會讓出現 `impl=URAM` 的 build 失敗（residual 的 `-DRESIDUAL_M_URAM` 對照組除外）；Verilog 不應有 ram_style 為 ultra 的屬性。
- 可改成 HBM 逐層串流（每層 1,536 筆，可雙緩衝），只要內容與 `[layer][channel]` 排列不變，結果就不變；片上緩衝是執行時寫入，可用 BRAM 或 URAM。
- ROM 以 plain `int16_t` / `int32_t` 存放（g++ 8.1 編譯大型 `ap_int` 靜態陣列會 crash）。
- BRAM 實際值 = ceil(words/512) × ceil(bits/36)；HLS 報告對大型 ROM 偏低（報 16 / 8），不要引用。

### 5.3 資源總表（U280：BRAM_18K 4,032、DSP 9,024、LUT 1,303,680、FF 2,607,360）

| kernel | clock | DSP | LUT | FF | BRAM_18K | URAM |
|---|---|---|---|---|---|---|
| input_layernorm | 3.650 | 34 | 14,664 | 9,924 | 107 | 0 |
| q_norm | 3.650 | 28 | — | — | 172 | 0 |
| k_norm / v_norm | 3.650 | 28 / 25 | — | — | 17 / 17 | 0 |
| post_attention | 4.823 | 27 | 13,055 | 8,318 | 162 | 0 |
| pre_feedforward | 3.650 | 35 | 14,145 | 9,123 | 109 | 0 |
| post_feedforward | 4.823 | 27 | 13,086 | 8,339 | 162 | 0 |
| post_per_layer_input | 4.823 | 27 | 13,055 | 8,317 | 162 | 0 |
| G1 | 4.898 | 40 | — | — | 83 | 0 |
| residual_addA / addB | 3.650 | 0 / 1 | 34,505 / 26,282 | 22,687 / 17,068 | 0 | 0 |

**RMSNorm 常數表 BRAM 合計約 870 BRAM_18K（21.6%）**，URAM 0（任務 K 後；= v6.3 的 818 − 舊 PRE γ 53 + pre_ffn C 105）。所有迴圈 II = 1，clock 全部 < 5 ns。

---

## 6. 驗證方法（所有呼叫點相同）

1. **整數 golden**（`golden_model/`）：與 HLS 逐位元相同的 Python 模型（含 `fast_inv_unit` 位元精確模型 `rmsnorm_golden_model.fast_inv_unit_python`）。
2. **C-sim**：HLS 對 golden 逐位元比對，向量含隨機、離群值、邊界 / 極值、真實資料（WikiText-2 抓的真實 MAC / residual）、理論上限，全部 0 mismatch。`hls/build_csim.sh` 跑回歸。
3. **突變測試**：half-up、不夾位、−127 下限、無 eps、C_FRAC / M_FRAC 錯、錯層表等，必須全部被抓到。
4. **真實模型一致率**：WikiText-2 test 4 × 512 token，掛 hook 比對：(i) 對 HF float、(ii) F=7 對照組 vs HF、(iii) 整數路徑 vs F=7 對照組。
5. **csynth**：clock < 5 ns、II = 1、URAM 0、BRAM 依公式計算。
6. **e2e perplexity**：WikiText-2 test 40 chunk（每 chunk 512 token，含手動 BOS），bootstrap CI。

**未做**：cosim、上板（全部呼叫點）。

---

## 7. 交付包與待辦

| 對象 | 包 |
|---|---|
| Attention | `hls/qkv/package/attention_norm_20261105.zip`（input_layernorm、q/k/v_norm、post_attention） |
| MLP | `hls/mlp_norm/package/mlp_norm_20261111.zip`（pre_feedforward、post_feedforward） |

待辦 / 待確認：
1. MLP：gate/up 是否接受 −128；`MLP.cpp` 的 down_proj 能否輸出 INT32 MAC 原始整數（`notes_for_MLP.md` b、c）。
2. acc1 是否縮成 INT16：等 40 chunk 量測（目前 4 chunk max 142.2 < 256）。
3. G2 輸出格式（LM Head 需求）。
4. 全部呼叫點 cosim、上板。
5. `layer_scalar` 改讀 safetensors（目前硬編碼在 residual golden）。
