#include "rmsnorm_kernel.h"
#include "rmsnorm_post_attn_ple_table.h"
#ifndef RMSNORM_POST_LEGACY_STEP0
#include "rmsnorm_srq_tables.h"
#endif

// v6.0（2026-10-29）骨架：post_per_layer_input_norm（Add3前）。
// 與post_feedforward_layernorm_hls同一份rmsnorm_core（IS_POST_NORM=true），
// 只換Step0 M表與gamma表；輸出delta24_t @ F=7（RMSNORM_INV_S_RES_SHIFT）。
// Step0 K尚未掃描（表內全0），見rmsnorm_post_attn_ple_table.h。
extern "C" {

void post_per_layer_input_norm_hls(
    const acc32_t per_layer_proj_mac_out[1536],
    int           layer_idx,
    delta24_sx32_t y_out[1536])   // 2026-11-28：ap_int<32>，delta24 值明確符號擴展（m_axi 對 ap_int<24> 不保證）
{
#pragma HLS INTERFACE m_axi port=per_layer_proj_mac_out offset=slave bundle=gmemS depth=1536
#pragma HLS INTERFACE m_axi port=y_out                  offset=slave bundle=gmemS depth=1536
#pragma HLS INLINE off
#ifdef RMSNORM_POST_LEGACY_STEP0
    rmsnorm_core<1536, /*IS_POST_NORM=*/true, /*HAS_GAMMA=*/true,
                 acc32_t, delta24_t, 0, 0, delta24_sx32_t>(
        per_layer_proj_mac_out, RMSNORM_STEP0_M_POST_PLE[layer_idx], layer_idx,
        RMSNORM_GAMMA_POST_PLE, y_out);
#else
    // 任務 C（2026-11-03）：STEP0_MODE = 1（方案 Q）。輸入 = per_layer_projection 的 INT32 MAC
    // （INT8 輸入 x INT8 權重整數，不含縮放），Step0 = 該 Linear 的輸出 SRQ；γ 表不變；輸出 delta24 @ F=7，不飽和。
#pragma HLS BIND_STORAGE variable=RMSNORM_STEP0_M_SRQ_PLE type=ROM_1P impl=BRAM
    rmsnorm_core<1536, /*IS_POST_NORM=*/true, /*HAS_GAMMA=*/true,
                 acc32_t, delta24_t, /*STEP0_MODE=*/1, RMSNORM_STEP0_M_FRAC_SRQ_PLE, delta24_sx32_t>(
        per_layer_proj_mac_out, RMSNORM_STEP0_M_SRQ_PLE[layer_idx], layer_idx,
        RMSNORM_GAMMA_POST_PLE, y_out, RMSNORM_EPS_OVER_S2_PLE[layer_idx]);
#endif
}

}  // extern "C"
