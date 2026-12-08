// ple_inject_hls.h -- decoder 內 PLE 注入 kernel(residual tap → Q1 → gate → GELU LUT → ×pli → Q3 → projection → acc_p)
// 數值與 golden/ple_inject_golden.py 的 inject_layer(wide=True) 逐值相同。
#ifndef PLE_INJECT_HLS_H
#define PLE_INJECT_HLS_H
#include <stdint.h>
#include <ap_int.h>

// ---- 維度 ----
#define PLE_INJ_LAYERS 35
#define PLE_INJ_D      1536   // hidden(gate K、proj N)
#define PLE_INJ_G      256    // gate N、proj K

// ---- 權重打包(NPC = 權重 port 數;改 NPC 要用 repack 腳本並增減 top 的 port 參數)----
#ifndef PLE_INJ_NPC
#define PLE_INJ_NPC 2
#endif
#define PLE_INJ_BEAT_B   64                                   // 512-bit = 64 B = 64 個 int8
#define PLE_INJ_RG       (PLE_INJ_G / PLE_INJ_NPC)            // gate 每 port 列數(128)
#define PLE_INJ_RP       (PLE_INJ_D / PLE_INJ_NPC)            // proj 每 port 列數(768)
#define PLE_INJ_G_BEATS  (PLE_INJ_D / PLE_INJ_BEAT_B)         // gate 每列 beat 數(24)
#define PLE_INJ_P_BEATS  (PLE_INJ_G / PLE_INJ_BEAT_B)         // proj 每列 beat 數(4)
#define PLE_INJ_GW_LAYER (PLE_INJ_RG * PLE_INJ_G_BEATS)       // gate 每 port 每層 512-bit word 數(3072)
#define PLE_INJ_PW_LAYER (PLE_INJ_RP * PLE_INJ_P_BEATS)       // proj 每 port 每層 word 數(3072)
#define PLE_INJ_MSH_REC  8                                    // msh 每筆 8 B:int32 M | int8 sh | 3 B pad
#define PLE_INJ_MSH_PER_WORD (PLE_INJ_BEAT_B / PLE_INJ_MSH_REC)   // 8
#define PLE_INJ_MW_LAYER (PLE_INJ_RG / PLE_INJ_MSH_PER_WORD)  // msh 每 port 每層 word 數(16)

#if PLE_INJ_NPC != 2
#error "top 目前寫死 2 個權重 port(NPC=2);改 NPC 需同步增減 gate_w*/proj_w*/gate_msh* 參數"
#endif

typedef ap_uint<512> ple_w512_t;
typedef ap_int<26>   ple_accg_t;   // gate 累加器(理論最壞 1536*128*128 < 2^25)
typedef ap_int<24>   ple_accp_t;   // proj 累加器(理論最壞 256*128*128 = 2^22)

// ---- prefetch 模式(PLE_INJ_PREFETCH)的 mode bit ----
#define PLE_INJ_MODE_DIRECT  0   // 直接從 DDR 串流本層權重(與無 prefetch 版相同)
#define PLE_INJ_MODE_FETCH   1   // 把 pf_layer 的權重/msh 讀進片上 buf[pf_layer & 1]
#define PLE_INJ_MODE_COMPUTE 2   // 用片上 buf[layer & 1] 計算 layer

// ---- M+shift 再量化:clamp((v*M + 2^(sh-1)) >> sh, -128, 127),round half up,64-bit ----
static inline int ple_requant8(int64_t v, int32_t M, int sh)
{
#pragma HLS INLINE
    int64_t p = v * (int64_t)M;
#ifdef PLE_INJ_MUT_HALF_EVEN
    // 突變:round half even
    int64_t fl   = p >> sh;
    int64_t rem  = p - (fl << sh);
    int64_t half = (int64_t)1 << (sh - 1);
    int64_t r    = (rem > half || (rem == half && (fl & 1))) ? fl + 1 : fl;
#else
    int64_t r = (p + ((int64_t)1 << (sh - 1))) >> sh;   // 算術右移
#endif
#ifdef PLE_INJ_MUT_NO_CLAMP
    return (int)(int8_t)r;          // 突變:不夾位(截成 8 bit,溢位繞回)
#else
    return r > 127 ? 127 : (r < -128 ? -128 : (int)r);
#endif
}

#ifndef __SYNTHESIS__
// csim 專用:kernel 把最後一次計算的各級中間結果放這裡,testbench 用來定位第一個不同的級別
struct ple_inj_debug_t { int8_t q1[PLE_INJ_D]; int8_t q2[PLE_INJ_G]; int8_t q3[PLE_INJ_G]; };
extern ple_inj_debug_t ple_inj_dbg;
#endif

extern "C" {
// h      : [1536] int32(acc2 tap,26 bit 有號 @F=7,符號擴展)                 bundle gmem_h
// pli    : per_layer_inputs [35][256] int16 @2^-10(讀 pli[layer*256 + k])     bundle gmem_pli
// gate_w0/1, proj_w0/1, gate_msh0/1 : NPC=2 打包檔 pc00 / pc01(512-bit)        bundle gmem_w0 / gmem_w1
// acc_p  : [1536] int32 輸出(MAC2 累加器符號擴展)                              bundle gmem_o
void ple_inject_hls(
    const int32_t    *h,
    const int16_t    *pli,
    const ple_w512_t *gate_w0,  const ple_w512_t *gate_w1,
    const ple_w512_t *proj_w0,  const ple_w512_t *proj_w1,
    const ple_w512_t *gate_msh0, const ple_w512_t *gate_msh1,
    int               layer,
#ifdef PLE_INJ_PREFETCH
    int               mode,       // PLE_INJ_MODE_* 的 bit-or(0 = DIRECT)
    int               pf_layer,   // MODE_FETCH 要預取的層
#endif
    int32_t          *acc_p);
}
#endif
