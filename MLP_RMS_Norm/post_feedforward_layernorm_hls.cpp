#include "rmsnorm_kernel.h"
#ifndef RMSNORM_POST_LEGACY_STEP0
#include "rmsnorm_srq_tables.h"
#endif

// 2026-10-14修正：原本pre_/post_兩個top function本體共用一份
// rmsnorm_hls.cpp，但kernel專案裡每個Hardware Function各自獨立
// v++ -c --kernel編譯，IDE預設把src/底下所有檔案都餵給每個Hardware
// Function編譯，於是這份.cpp被編進pre_...跟post_...兩個.xo，
// --link階段兩邊都看到兩個符號各自定義一次，爆multiple definition。
// 拆成一個top function一個.cpp檔，各自只給對應的Hardware Function
// Source Files勾選，才不會重複。
//
// extern "C"：跟rmsnorm_kernel.h裡的宣告linkage對齊（v++/XRT用符號
// 名稱找kernel，避免C++ name mangling），跟MLP.cpp的top function
// 慣例一致。
extern "C" {

void post_feedforward_layernorm_hls(
    const acc32_t down_proj_mac_out[1536],
    int           layer_idx,
    delta24_t     y_out[1536])
{
#pragma HLS INTERFACE m_axi port=down_proj_mac_out offset=slave bundle=gmemS depth=1536
#pragma HLS INTERFACE m_axi port=y_out             offset=slave bundle=gmemS depth=1536
#pragma HLS INLINE off
#ifdef RMSNORM_POST_LEGACY_STEP0
    rmsnorm_core<1536, /*IS_POST_NORM=*/true, /*HAS_GAMMA=*/true,
                 acc32_t, delta24_t>(
        down_proj_mac_out, RMSNORM_STEP0_M_POST[layer_idx], layer_idx,
        RMSNORM_GAMMA_POST, y_out);
#else
    // 任務 C（2026-11-03）：STEP0_MODE = 1（方案 Q），與 post_per_layer_input_norm_hls 同一做法。
    // 輸入 = Linear 的 INT32 MAC（INT8 輸入 x 權重整數，不含縮放），Step0 = 該 Linear 的輸出 SRQ；γ 表不變；
    // 輸出 delta24 @ F=7，不飽和。
#pragma HLS BIND_STORAGE variable=RMSNORM_STEP0_M_SRQ_MLP type=ROM_1P impl=BRAM
    rmsnorm_core<1536, /*IS_POST_NORM=*/true, /*HAS_GAMMA=*/true,
                 acc32_t, delta24_t, /*STEP0_MODE=*/1, RMSNORM_STEP0_M_FRAC_SRQ_MLP>(
        down_proj_mac_out, RMSNORM_STEP0_M_SRQ_MLP[layer_idx], layer_idx,
        RMSNORM_GAMMA_POST, y_out, RMSNORM_EPS_OVER_S2_MLP[layer_idx]);
#endif
}

}  // extern "C"
