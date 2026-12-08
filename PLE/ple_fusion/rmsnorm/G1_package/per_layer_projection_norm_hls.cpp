#include "rmsnorm_g1_kernel.h"

// G1（2026-10-30）：per_layer_projection_norm，PLE融合模組中段。
// acc：前段INT32累加器 [35][256]；tok_scale：該token的embedding_scale（Host提供）；
// y_out：FP32 [35][256]，以256維切片為單位依序寫出。
extern "C" {

void per_layer_projection_norm_hls(
    const g1_acc_t acc[RMSNORM_G1_N],
    g1_tok_t       tok_q,
    float          y_out[RMSNORM_G1_N])
{
#pragma HLS INTERFACE m_axi port=acc   offset=slave bundle=gmemG1 depth=8960
#pragma HLS INTERFACE m_axi port=y_out offset=slave bundle=gmemG1 depth=8960
#pragma HLS INTERFACE s_axilite port=tok_q
#pragma HLS INTERFACE s_axilite port=return
#pragma HLS INLINE off
    rmsnorm_g1_core(acc, tok_q, y_out);
}

}  // extern "C"
