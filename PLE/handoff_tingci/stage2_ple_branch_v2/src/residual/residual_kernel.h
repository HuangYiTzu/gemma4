// =====================================================================
// residual_kernel.h — decoder layer residual累加（方案A，bit-accurate）
// =====================================================================
// v6.0（2026-10-29）：stored residual INT16 @ F=7，delta與累加器為寬位寬
// （rmsnorm_interface.md 0.4、residual_verification.md 14.3）。
//
// 對應Python：qat_verification/residual_fmt.py run_layer_fmt(fs=7, fd=7)
// （e2e Δppl量測用的同一份實作）。
//
// 資料流（忠於HF Gemma4TextDecoderLayer.forward()）：
//   acc = residual_in + attn_delta + mlp_delta [+ ple_delta]   // 寬累加器，中途不飽和
//   y   = sat16((acc * M[layer] + 2^15) >> 16)                // layer_scalar Q0.16, round-half-up
//
// 位寬：
//   residual_in INT16、delta INT24（delta24_t）→ acc最壞 |2^15 + 3*2^23| < 2^25，
//   acc26_t（26-bit有號）精確、不可能wrap。實測中繼max 729 @F=7 ≈ 93,300（約18-bit）。
//   acc x M（UINT16）→ 26+17 = 43-bit有號。
//   v5.0「INT16、每次add後飽和」已廢除：大的中繼值只存在累加器裡，只有最後寫回buffer
//   的值（乘完layer_scalar，實測max 86.5 → 11,072）需要放進INT16。
// =====================================================================

#ifndef RESIDUAL_KERNEL_H
#define RESIDUAL_KERNEL_H

#include <ap_int.h>
#include "residual_layer_scalar_table.h"

typedef ap_int<16>  hid16_t;    // stored residual，INT16 @ F=7
typedef ap_int<24>  delta24_t;  // post-norm輸出delta，INT24 @ F=7（與rmsnorm_kernel.h相同定義）
typedef ap_uint<16> lsm_t;      // layer_scalar乘數M，Q0.16無號
typedef ap_int<26>  acc26_t;    // residual + 三個delta的完整和（不飽和）
typedef ap_int<43>  prod43_t;   // acc26 x UINT16 的完整乘積

static const int RESIDUAL_HIDDEN = 1536;

// 飽和到INT16。
template <int W>
static inline hid16_t sat16(ap_int<W> v)
{
#pragma HLS INLINE
    if (v > 32767)  return hid16_t(32767);
    if (v < -32768) return hid16_t(-32768);
    return hid16_t(v);
}

// y = sat16((acc*M + 2^15) >> 16)。ap_int的>>是算術右移（往-inf），加2^15
// 後等同round-half-up，跟residual_fmt._rshift_round逐bit一致。
// v6.0：acc可以遠超INT16，sat16在這裡是真的會觸發的（不再只是介面一致）。
static inline hid16_t apply_layer_scalar_q16(acc26_t acc, lsm_t m)
{
#pragma HLS INLINE
    prod43_t p = prod43_t(acc) * prod43_t(m);
    prod43_t q = (p + prod43_t(1 << (RESIDUAL_LAYER_SCALAR_FRAC - 1))) >> RESIDUAL_LAYER_SCALAR_FRAC;
    return sat16<43>(q);
}

template <int D>
static void residual_layer_core(
    const hid16_t   residual_in[D],
    const delta24_t attn_delta[D],
    const delta24_t mlp_delta[D],
    const delta24_t ple_delta[D],
    bool            has_ple,
    lsm_t           m,
    hid16_t         residual_out[D])
{
RESIDUAL_LOOP:
    for (int i = 0; i < D; ++i) {
#pragma HLS PIPELINE II=1
        acc26_t acc = acc26_t(residual_in[i]) + acc26_t(attn_delta[i]) + acc26_t(mlp_delta[i]);
        if (has_ple) acc += acc26_t(ple_delta[i]);
        residual_out[i] = apply_layer_scalar_q16(acc, m);
    }
}

extern "C" void residual_layer_hls(
    const hid16_t   residual_in[1536],
    const delta24_t attn_delta[1536],
    const delta24_t mlp_delta[1536],
    const delta24_t ple_delta[1536],
    int             layer_idx,
    int             has_ple,
    hid16_t         residual_out[1536]);

// =====================================================================
// 兩段式（2026-11-03）：PLE分支的輸入是Add②之後的值，所以拆成A / B兩個無狀態kernel，
// acc2緩衝（1536 x acc2_t）由外部（testbench或上層）持有並傳遞。
//   A：acc2 = residual_in + attn_delta + mlp_delta           → tap_out（送PLE gate + 暫存給B）
//   B：acc3 = acc2 + ple_delta → sat16((acc3*M + 2^15) >> 16) → residual_out
// 對應Python：residual_fmt.residual_stage_A / residual_stage_B（與run_layer_fmt逐元素相同）。
// 上面的單段residual_layer_hls保留作回歸比對。
//
// 位寬：acc2最壞 |2^15 + 2*2^23| < 2^25 → 26-bit有號精確；B段acc3 = acc2 + INT24，
// 最壞 |2^15 + 3*2^23| < 2^25，沿用acc26_t。實測|acc2| max = 58,563（457.5 real），約17-bit。
// TAP_F：tap的小數位元。目前必須等於stored residual與delta的F（7），改它要同時改
// residual_fmt.TAP_F與上游格式。
// =====================================================================
#define TAP_F 7
typedef ap_int<32>  tap32_t;    // 2026-11-28：addA tap_out 的 port 型別（acc2_t 明確符號擴展成 int32，見 residual_addA_hls.cpp）
typedef ap_int<26>  acc2_t;     // Add②之後的寬tap，@F=TAP_F，不飽和、不捨入

// 任務 K（2026-11-10）：加 has_mlp。一層內 A 呼叫兩次：
//   has_mlp = 0：不讀 mlp_delta，tap_out = acc1 = residual_in + attn_delta（Add①，給 pre_feedforward / MLP）
//   has_mlp = 1：tap_out = acc2 = residual_in + attn_delta + mlp_delta（Add②，給 PLE gate 與 B），與加旗標前逐位元相同
// 兩種都是 acc2_t（26-bit 有號）、不捨入、不夾位。acc1 最壞 |2^15 + 2^23| < 2^24。
// 突變（只給測試）：RESIDUAL_MUT_IGNORE_HAS_MLP（永遠讀 mlp）、RESIDUAL_MUT_CLAMP_ACC1（has_mlp=0 時夾成 INT16）。
// 任務 K 方案 (c)：單一迴圈、mlp 無條件讀取（維持 m_axi burst），has_mlp = 0 時把讀到的值遮成 0。
// 所以 has_mlp = 0 時 mlp 仍會被讀（1536 × 24 bit），**指標必須是合法位址**，內容不影響結果
// （主機端可直接傳同一個 buffer）。迴圈內條件讀取會讓 gmemA2 的 burst 失敗（HLS 214-232），故不採用。
template <int D, typename TAP_T = acc2_t>   // TAP_T：輸出存放型別（2026-11-28，addA top 用 tap32_t）
static void residual_addA_core(
    const hid16_t   residual_in[D],
    const delta24_t attn_delta[D],
    const delta24_t mlp_delta[D],
    bool            has_mlp,
    TAP_T           tap_out[D])
{
#ifdef RESIDUAL_MUT_IGNORE_HAS_MLP
    has_mlp = true;
#endif
ADD_A_LOOP:
    for (int i = 0; i < D; ++i) {
#pragma HLS PIPELINE II=1
        const delta24_t mv = mlp_delta[i];                  // 無條件讀
        acc2_t t = acc2_t(residual_in[i]) + acc2_t(attn_delta[i]) + (has_mlp ? acc2_t(mv) : acc2_t(0));
#ifdef RESIDUAL_MUT_CLAMP_ACC1
        if (!has_mlp) t = acc2_t(sat16<26>(t));
#endif
        tap_out[i] = TAP_T(t);                              // 累加器仍為 acc2_t；TAP_T 較寬時為符號擴展
    }
}

template <int D>
static void residual_addB_core(
    const acc2_t    acc2[D],
    const delta24_t ple_delta[D],
    lsm_t           m,
    hid16_t         residual_out[D])
{
ADD_B_LOOP:
    for (int i = 0; i < D; ++i) {
#pragma HLS PIPELINE II=1
        acc26_t acc3 = acc26_t(acc2[i]) + acc26_t(ple_delta[i]);
        residual_out[i] = apply_layer_scalar_q16(acc3, m);
    }
}

extern "C" void residual_addA(
    const hid16_t   r_in[1536],
    const delta24_t attn[1536],
    const delta24_t mlp[1536],
    int             has_mlp,
    tap32_t         tap_out[1536]);

extern "C" void residual_addB(
    const acc2_t    acc2[1536],
    const delta24_t ple[1536],
    int             layer_idx,
    hid16_t         r_out[1536]);

#endif // RESIDUAL_KERNEL_H
