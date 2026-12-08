// =====================================================================
// rmsnorm_g1_kernel.h — G1 per_layer_projection_norm（PLE融合模組中段）
// =====================================================================
// 位置：前段(庭慈) INT2×INT8 → acc INT32 [35][256] → 【本模組】→ FP32 [35][256] → 後段(庭慈)
//
// 公式（官方）：
//   x[k]   = acc[k] × w_scale[k] × tok_scale                     k = 0..8959
//   y[l,d] = x[l,d] / sqrt( mean_d(x[l,:]²) + eps ) × γ[d]       eps = 1e-6（相加），γ不加1
//
// 設計（2026-10-30 定案，取代交接文件 5.1~5.3）：
//   Step0  ：x_u = (acc × M[c] × t_q + 2^(SHIFT-1)) >> SHIFT，clip INT24
//            t_q = round(tok_scale × 2^TOK_FRAC)，每token由外部傳入（top的純量輸入）
//            M[c] = round(w_scale[c] / S_G1 × 2^M_FRAC)，SHIFT = M_FRAC + TOK_FRAC（固定）
//            → x_u = x / S_G1，S_G1 = 2^-RMSNORM_G1_S_EXP
//   Stage1 ：mean_sq = Σx_u²/256 + EPS_INT（相加），EPS_INT = 1e-6 / S_G1² 為編譯期常數
//   Stage2 ：inv_rms = 1/sqrt(mean_sq)（共用 fast_inv_unit，見 g1_stage2 說明）
//   Stage3 ：y = (float)x_u × (float)inv_rms × γ（float32，含負值；不截斷、不飽和）
//
// G1 專用型別（不改共用 kernel.h）：g1_ssq_t、g1_ms_t、g1_rsq_t。
// 不共用 PRE/POST 的常數表、S_STEP0、RMSNORM_INV_S_RES_SHIFT；不 include rmsnorm_kernel.h。
// 常數表：rmsnorm_g1_table.h（generate_g1_const_tables.py 產生，所有格式巨集都在那裡）
// =====================================================================
#ifndef RMSNORM_G1_KERNEL_H
#define RMSNORM_G1_KERNEL_H

#include <cstdint>
#include <ap_fixed.h>
#include <ap_int.h>
#include "kernel.h"            // ms_t（只在 fast_inv_unit 介面使用）
#include "fast_inv_unit.h"
#include "rmsnorm_g1_table.h"

#define RMSNORM_G1_STEP0_SHIFT (RMSNORM_G1_M_FRAC + RMSNORM_G1_TOK_FRAC)

typedef ap_int<32>  g1_acc_t;   // 前段 INT32 累加器
typedef ap_uint<RMSNORM_G1_TOK_BITS> g1_tok_t;   // t_q：tok_scale @ F=TOK_FRAC（無號）
typedef ap_int<24>  g1_x_t;     // x_u @ S_G1。全詞表 |x|max=0.012457 → |x_u| ≤ 835,985 < 2^23
typedef ap_int<80>  g1_prod_t;  // acc × M × t_q：2^31 × 2^23 × 2^24 = 2^78 < 2^79（acc 取 int32 全範圍也不溢位）

// Σx_u²：全詞表 rms(x_u) ≤ 2.84e5（> 原 ssq_t 的 131,072）；|x_u|<2^23 時 Σ < 2^54
typedef ap_uint<56> g1_ssq_t;
// mean_sq + EPS_INT：EPS_INT ≈ 4.5e9 > 2^32，最壞 Σ/256 < 2^46 → 整數位 48、F=24
typedef ap_ufixed<72, 48> g1_ms_t;
// inv_rms 真值 ∈ (1/sqrt(2^48), 1/sqrt(4.5e9)) ≈ (6e-8, 1.5e-5)。存放 fast_inv_unit 的輸出
//（= inv_rms × 2^(MS_PRESHIFT/2)），值 < 2^-12 → ap_ufixed<32,-11>，F=43
typedef ap_ufixed<32, -11> g1_rsq_t;

// =====================================================================
// Step0：x_u[c] = round(acc[c] × M[c] × t_q >> SHIFT)，clip INT24；輸出兩份給DATAFLOW
// =====================================================================
static void g1_step0_dup(
    const g1_acc_t acc[RMSNORM_G1_N],
    g1_tok_t       tok_q,
    g1_x_t         x_s1[RMSNORM_G1_N],
    g1_x_t         x_s3[RMSNORM_G1_N])
{
#pragma HLS INLINE off
    // URAM 沒有 bitstream 初始值（csynth HLS 214-221，同 residual 的結論）→ BRAM ROM（35KB）
#pragma HLS BIND_STORAGE variable=RMSNORM_G1_STEP0_M type=ROM_1P impl=BRAM
    const g1_prod_t qmax = (1 << 23) - 1;
    const g1_prod_t qmin = -(1 << 23);
    const g1_prod_t half = (g1_prod_t)1 << (RMSNORM_G1_STEP0_SHIFT - 1);
G1_STEP0_LOOP:
    for (int i = 0; i < RMSNORM_G1_N; i++) {
#pragma HLS PIPELINE II=1
        g1_prod_t mt   = (g1_prod_t)RMSNORM_G1_STEP0_M[i] * (g1_prod_t)tok_q;   // < 2^47
        g1_prod_t prod = (g1_prod_t)acc[i] * mt;                               // < 2^78
        g1_prod_t v    = (prod + half) >> RMSNORM_G1_STEP0_SHIFT;
        if (v > qmax) v = qmax;
        if (v < qmin) v = qmin;
        g1_x_t x = (g1_x_t)v;
        x_s1[i] = x;
        x_s3[i] = x;
    }
}

// =====================================================================
// Stage1：每個256維切片 mean_sq = Σx_u²/256 + EPS_INT（ε 相加，不是 max(mean_sq,1.0)）
// =====================================================================
static void g1_stage1(
    const g1_x_t x[RMSNORM_G1_N],
    g1_ms_t      mean_sq[RMSNORM_G1_NUM_LAYERS])
{
#pragma HLS INLINE off
    const g1_ms_t eps_int = (g1_ms_t)RMSNORM_G1_EPS_INT;
    g1_ssq_t ssq = 0;
G1_STAGE1_LOOP:
    for (int i = 0; i < RMSNORM_G1_N; i++) {
#pragma HLS PIPELINE II=1
        ap_uint<46> sq = (ap_uint<46>)((ap_int<48>)x[i] * (ap_int<48>)x[i]);
        g1_ssq_t base = ((i & (RMSNORM_G1_D - 1)) == 0) ? (g1_ssq_t)0 : ssq;
        ssq = base + (g1_ssq_t)sq;
        if ((i & (RMSNORM_G1_D - 1)) == RMSNORM_G1_D - 1) {
            g1_ms_t m = (g1_ms_t)(ssq >> 8);                     // /256 的整數部分
            m.range(23, 16) = ssq.range(7, 0);                   // /256 的小數部分（精確）
            mean_sq[i / RMSNORM_G1_D] = m + eps_int;
        }
    }
}

// =====================================================================
// Stage2：inv_rms = 1/sqrt(mean_sq)
// fast_inv_unit 與 MLP 共用、不能改；它內部 xy_t = ap_ufixed<32,18> 存 x·y ≈ sqrt(x)，
// 輸入超過 2^36 會溢位（G1 最壞 mean_sq ≈ 2.7e11），且 DT 寬度也受 7-bit LOD 限制。
// 所以輸入前右移 MS_PRESHIFT（偶數），轉成共用 ms_t（< 2^32），輸出等於 inv_rms × 2^(MS_PRESHIFT/2)，
// Stage3 再乘回 2^-(MS_PRESHIFT/2)。4 的冪次縮放對 rsqrt 是精確的。
// =====================================================================
static void g1_stage2(
    const g1_ms_t mean_sq[RMSNORM_G1_NUM_LAYERS],
    g1_rsq_t      inv_rms[RMSNORM_G1_NUM_LAYERS])
{
#pragma HLS INLINE off
G1_STAGE2_LOOP:
    for (int l = 0; l < RMSNORM_G1_NUM_LAYERS; l++) {
#pragma HLS PIPELINE II=1
        ms_t ms = (ms_t)(mean_sq[l] >> RMSNORM_G1_MS_PRESHIFT);
        inv_rms[l] = fast_inv_unit<ms_t, g1_rsq_t>(ms, /*mode_recip=*/false);
    }
}

// =====================================================================
// Stage3：y = (float)x_u × (float)inv_rms × γ（FP32；S_G1 自動消去）
// 輸出順序 [layer][dim]，以256維切片為單位依序寫出
// =====================================================================
static void g1_stage3(
    const g1_x_t   x[RMSNORM_G1_N],
    const g1_rsq_t inv_rms[RMSNORM_G1_NUM_LAYERS],
    float          y_out[RMSNORM_G1_N])
{
#pragma HLS INLINE off
#pragma HLS BIND_STORAGE variable=RMSNORM_G1_GAMMA type=ROM_1P impl=BRAM
    const float pre_comp = 1.0f / (float)(1 << (RMSNORM_G1_MS_PRESHIFT / 2));   // 2的冪次，精確
G1_STAGE3_LOOP:
    for (int i = 0; i < RMSNORM_G1_N; i++) {
#pragma HLS PIPELINE II=1
        float xf  = (float)x[i].to_int();                    // |x_u| < 2^23，float精確
        float inv = inv_rms[i / RMSNORM_G1_D].to_float() * pre_comp;
        y_out[i] = xf * inv * RMSNORM_G1_GAMMA[i & (RMSNORM_G1_D - 1)];
    }
}

// =====================================================================
// 頂層 core（DATAFLOW region 內只有函式呼叫）
// =====================================================================
static void rmsnorm_g1_core(
    const g1_acc_t acc[RMSNORM_G1_N],
    g1_tok_t       tok_q,
    float          y_out[RMSNORM_G1_N])
{
#pragma HLS DATAFLOW
    g1_x_t   x_s1[RMSNORM_G1_N];
    g1_x_t   x_s3[RMSNORM_G1_N];
    g1_ms_t  mean_sq[RMSNORM_G1_NUM_LAYERS];
    g1_rsq_t inv_rms[RMSNORM_G1_NUM_LAYERS];
#pragma HLS BIND_STORAGE variable=x_s1 type=RAM_2P impl=BRAM
#pragma HLS BIND_STORAGE variable=x_s3 type=RAM_2P impl=BRAM

    g1_step0_dup(acc, tok_q, x_s1, x_s3);
    g1_stage1(x_s1, mean_sq);
    g1_stage2(mean_sq, inv_rms);
    g1_stage3(x_s3, inv_rms, y_out);
}

extern "C" {
// tok_q = round(tok_scale × 2^RMSNORM_G1_TOK_FRAC)，Host 每 token 提供（見 README）
void per_layer_projection_norm_hls(
    const g1_acc_t acc[RMSNORM_G1_N],
    g1_tok_t       tok_q,
    float          y_out[RMSNORM_G1_N]);
}

#endif // RMSNORM_G1_KERNEL_H
