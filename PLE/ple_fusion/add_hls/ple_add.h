// =====================================================================
// ple_add.h — PLE 融合模組「後段」：(norm + ple) × float32(1/√2) → INT16 @ 2^-10
// =====================================================================
// golden：ple_add_golden.py（ple_add_to_int16）
//   s   = norm + ple                     float32
//   y   = s × float32(1/√2)              float32（0x3F3504F3），順序固定，不能改成 norm×c + ple×c
//   out = clamp(rint(y × 1024), -32768, 32767)   rint = 四捨五入取偶數（RNE）
// 實作：y 直接轉成 ap_fixed<16,6,AP_RND_CONV,AP_SAT>（10 個小數位元 = ×1024；
//       AP_RND_CONV = 取最近、平手取偶數；AP_SAT = 飽和到 [-32, 32-2^-10]），
//       它的 16 個 bit 就是 INT16 輸出。float → 定點的轉換是精確的（先取 y 的完整值再捨入一次）。
// 輸入 norm：G1 的 y_out（float32 [35][256]）；ple：Host 的 PLE LUT（float32 [35][256]）
// 輸出：INT16 [35][256]，順序 [layer][dim]
// =====================================================================
#ifndef PLE_ADD_H
#define PLE_ADD_H

#include <ap_int.h>
#include <ap_fixed.h>

#define ADD_N 8960   // 35 × 256

typedef ap_int<16>                               add_out_t;
typedef ap_fixed<16, 6, AP_RND_CONV, AP_SAT>     add_q_t;    // INT16 @ 2^-10

// float32(2^-0.5) = 0x3F3504F3，與 ple_add_golden.INV_SQRT2 同一個值
#define ADD_INV_SQRT2 0.707106769084930419921875f

// 單一元素（給 top 與串接 testbench 共用）
static inline add_out_t ple_add_one(float norm, float ple)
{
#pragma HLS INLINE
    float s = norm + ple;
    float y = s * ADD_INV_SQRT2;
    add_q_t q = y;
    add_out_t o;
    o.range(15, 0) = q.range(15, 0);
    return o;
}

extern "C" {
// 一次一個 token。⚠️ port 暫定（PLE 從哪裡進來、與 G1 / decoder 如何串接尚未決定）
void ple_add_top(const float norm[ADD_N], const float ple[ADD_N], add_out_t out[ADD_N]);
}

#endif // PLE_ADD_H
