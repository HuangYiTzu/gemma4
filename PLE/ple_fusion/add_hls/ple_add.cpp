// =====================================================================
// ple_add.cpp — PLE 融合模組後段（說明見 ple_add.h）
// =====================================================================
#include "ple_add.h"

extern "C" {

void ple_add_top(const float norm[ADD_N], const float ple[ADD_N], add_out_t out[ADD_N])
{
#pragma HLS INTERFACE m_axi port=norm offset=slave bundle=gmem_n depth=8960
#pragma HLS INTERFACE m_axi port=ple  offset=slave bundle=gmem_p depth=8960
#pragma HLS INTERFACE m_axi port=out  offset=slave bundle=gmem_o depth=8960
#pragma HLS INTERFACE s_axilite port=norm
#pragma HLS INTERFACE s_axilite port=ple
#pragma HLS INTERFACE s_axilite port=out
#pragma HLS INTERFACE s_axilite port=return
ADD_LOOP:
    for (int i = 0; i < ADD_N; i++) {
#pragma HLS PIPELINE II=1
        out[i] = ple_add_one(norm[i], ple[i]);
    }
}

}  // extern "C"
