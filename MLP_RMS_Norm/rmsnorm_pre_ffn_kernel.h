// rmsnorm_pre_ffn_kernel.h — pre_feedforward_layernorm（方案 Q，任務 K 步驟 C，2026-11-10）
// 以 hls/input_ln/rmsnorm_input_ln_kernel.h 為範本（input_ln 本身未修改）。
// HF：y = SRQ(pre_feedforward_layernorm(acc1), s_in)，s_in = mlp.gate_proj.input_activation_scale（up_proj 同值）。
// 輸入：acc1 = r_in + attn（residual_addA 在 has_mlp = 0 的 tap_out），acc2_t = ap_int<26> @ F=PFN_RES_F（預設 7），
//       寬值，不捨入、不夾位。
// 輸出：gate_proj / up_proj 共用的 INT8 輸入 code（act8_t）。
//
//   Stage1：ssq = Σ x²（x 26 位 → x² ≤ 2^50，ssq ≤ 1536 × 2^50 < 2^61，ap_uint<61> 精確）；
//           mean_raw = ssq × (ms_t)(1/1536) 的原始整數（F=24，與 input_ln 的 (ms_t)((ssq_t)ssq × inv_d) 逐位元相同）
//                      + eps_raw（eps/s_x²，s_x = 2^-RES_F）；下限 2^-12（只保護 fast_inv_unit）。
//   支援範圍：mean_raw ≤ 2^56 − 1（ms_t = ap_ufixed<56,32>，整數 32 位）⇔ 整數 rms < 65,536（實數 512.0 @ F=7）。
//           超出時 mean_raw **飽和**到 2^56 − 1（不繞回）：inv 偏大，輸出往 ±127/−128 夾位。
//           實測（步驟 A）：max|acc1| 18,204、rms 最大 1,368.6 → 餘裕 47 倍；全元素 = 18,204 時 mean = 3.3e8，餘裕 13 倍。
//   Stage2：fast_inv_unit<ms_t, rsq_t>，原樣使用（rsq_t F=20）。
//   Stage3 + requant：code = clamp(round_half_even(x × inv_raw × C[c] >> (20 + C_FRAC[L])), -128, 127)
//           C[c] = round(γ[c] / s_in × 2^C_FRAC[L])。
//   位寬：x 26 位有號 × inv_raw 32 位無號 → ap_int<59>；× C（|C| < 2^31）→ ap_int<91>；全寬計算、不截斷，夾位為全寬比較。
//
// 突變測試（預設全關）：-DPFN_MUT_HALF_UP、-DPFN_MUT_NO_CLAMP、-DPFN_MUT_LO127、-DPFN_MUT_NO_EPS
#ifndef RMSNORM_PRE_FFN_KERNEL_H
#define RMSNORM_PRE_FFN_KERNEL_H

#include <stdint.h>
#include <ap_int.h>
#include "rmsnorm_types.h"
#include "fast_inv_unit.h"
#include "rmsnorm_pre_ffn_table.h"

// acc1 的小數位（編譯期參數，預設 7 = stored residual 的 F）。只影響 eps/s_x²（在常數表內），表必須用同一個值產生。
#ifndef PFN_RES_F
#define PFN_RES_F 7
#endif
static_assert(PFN_RES_F == PFN_RES_F_TABLE, "rmsnorm_pre_ffn_table.h 的 RES_F 與 PFN_RES_F 不同，請用 --res-f 重新產生表");

#define PFN_D             1536
#define PFN_NUM_LAYERS    35
#define PFN_X_BITS        26      // 與 residual_kernel.h 的 acc2_t（ap_int<26>）相同
#define PFN_INV_RMS_FRAC  20      // rsq_t 的小數位
#define PFN_MS_FLOOR_LOG2 12      // mean_sq 下限 2^-12
#define PFN_MS_BITS       56      // ms_t 總位元

typedef ap_int<PFN_X_BITS>  pfn_acc1_t;   // = residual acc2_t，@ F=PFN_RES_F
typedef ap_int<8>           pfn_act8_t;
typedef ap_uint<61>         pfn_ssq_t;    // 1536 × 2^50 < 2^61
typedef ap_uint<75>         pfn_mraw_t;   // ssq × 10923（< 2^14）
typedef ap_int<59>          pfn_t_t;      // x（26）× inv_raw（32 無號 → 33 有號）
typedef ap_int<91>          pfn_p_t;      // × C（32）

static_assert(PFN_X_BITS == 26, "輸入必須與 residual acc2_t 同寬");
static_assert(2 * (PFN_X_BITS - 1) + 11 <= 61, "ssq 位寬不足：1536 × (2^25)^2 < 2^61");
static_assert(PFN_X_BITS + 33 <= 59 && 59 + 32 <= 91, "Stage3 乘積位寬不足");

// 全寬乘積的 round-half-even 右移 + 夾位 [-128, 127]
static inline pfn_act8_t pfn_requant(pfn_p_t p, int shift)
{
#pragma HLS INLINE
    const pfn_p_t fl = p >> shift;                                  // floor
    const pfn_p_t rem = p - (fl << shift);                          // 0 ≤ rem < 2^shift
    const pfn_p_t half = pfn_p_t(1) << (shift - 1);
#ifdef PFN_MUT_HALF_UP
    const bool up = (rem >= half);
#else
    const bool up = (rem > half) || (rem == half && fl[0]);
#endif
    pfn_p_t q = up ? (pfn_p_t)(fl + 1) : fl;
#ifndef PFN_MUT_NO_CLAMP
    if (q > 127) q = 127;
#ifdef PFN_MUT_LO127
    if (q < -127) q = -127;
#else
    if (q < -128) q = -128;
#endif
#endif
    return (pfn_act8_t)q;
}

static inline void rmsnorm_pre_ffn_core(
    const pfn_acc1_t acc1_in[PFN_D],
    int              layer_idx,
    pfn_act8_t       y_out[PFN_D])
{
#pragma HLS INLINE
    pfn_acc1_t xbuf[PFN_D];
#pragma HLS BIND_STORAGE variable=xbuf type=RAM_2P impl=BRAM

    // ---- Stage1：平方和 -> mean_sq ----
    pfn_ssq_t ssq = 0;
STAGE1_LOOP:
    for (int i = 0; i < PFN_D; i++) {
#pragma HLS PIPELINE II=1
        const pfn_acc1_t x = acc1_in[i];
        xbuf[i] = x;
        ssq += (ap_uint<51>)(x * x);                                // (-2^25)^2 = 2^50
    }
    const ms_t inv_d = (ms_t)(1.0 / PFN_D);                         // 原始整數 10923（F=24）
    const ap_uint<14> inv_d_raw = inv_d.range(13, 0);
    pfn_mraw_t mraw = (pfn_mraw_t)ssq * inv_d_raw;
#ifndef PFN_MUT_NO_EPS
    mraw += (pfn_mraw_t)PFN_EPS_RAW[layer_idx];
#endif
    const pfn_mraw_t MS_RAW_MAX = (pfn_mraw_t(1) << PFN_MS_BITS) - 1;
    if (mraw > MS_RAW_MAX) mraw = MS_RAW_MAX;                       // 超出支援範圍：飽和，不繞回
    const pfn_mraw_t MS_FLOOR_RAW = pfn_mraw_t(1) << (24 - PFN_MS_FLOOR_LOG2);
    if (mraw < MS_FLOOR_RAW) mraw = MS_FLOOR_RAW;
    ms_t mean_sq;
    mean_sq.range(PFN_MS_BITS - 1, 0) = mraw.range(PFN_MS_BITS - 1, 0);

    // ---- Stage2：rsqrt ----
    const rsq_t inv_rms = fast_inv_unit<ms_t, rsq_t>(mean_sq, false);
    const ap_uint<32> inv_raw = inv_rms.range(31, 0);

    // ---- Stage3 + requant ----
    const int c_base = layer_idx * PFN_D;
    const int shift = PFN_INV_RMS_FRAC + (int)PFN_C_FRAC[layer_idx];  // 35～44
STAGE3_LOOP:
    for (int i = 0; i < PFN_D; i++) {
#pragma HLS PIPELINE II=1
        const pfn_t_t t = (pfn_t_t)xbuf[i] * (pfn_t_t)inv_raw;
        const pfn_p_t p = (pfn_p_t)t * (pfn_p_t)PFN_C[c_base + i];
        y_out[i] = pfn_requant(p, shift);
    }
}

#endif  // RMSNORM_PRE_FFN_KERNEL_H
