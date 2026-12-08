#include "residual_kernel.h"

// 兩段式residual的B段（2026-11-03）：acc3 = acc2 + ple（Add③）→ x layer_scalar（Q0.16，
// round-half-up）→ clip INT16。acc2是A段的tap_out（外部暫存），本kernel無狀態。
// 無PLE的層：ple傳全0（結果與單段kernel的has_ple=0相同）。
// M表與單段kernel相同：預設const ROM（LUTROM），-DRESIDUAL_M_URAM為對照組。
extern "C" {

void residual_addB(
    const acc2_t    acc2[1536],
    const delta24_t ple[1536],
    int             layer_idx,
    hid16_t         r_out[1536])
{
    // bundle分開（不像單段kernel的residual_in / residual_out共用gmemR0）：
    // 單段kernel共用是因為r_in與r_out是同一個residual buffer（原地更新），
    // B段讀的是acc2（另一個buffer，每元素32-bit），寫的是INT16 residual，兩者沒有對應關係；
    // 分開後讀寫各有自己的AXI port，可以放在不同HBM bank、讀寫突發不互相搶仲裁，
    // 也避免host把acc2與r_out配置成重疊位址時的讀寫相依問題。
#pragma HLS INTERFACE m_axi port=acc2  offset=slave bundle=gmemB0 depth=1536
#pragma HLS INTERFACE m_axi port=ple   offset=slave bundle=gmemB1 depth=1536
#pragma HLS INTERFACE m_axi port=r_out offset=slave bundle=gmemB2 depth=1536
#pragma HLS INTERFACE s_axilite port=layer_idx
#pragma HLS INTERFACE s_axilite port=return

    int li = layer_idx;
    if (li < 0) li = 0;
    if (li >= RESIDUAL_NUM_LAYERS) li = RESIDUAL_NUM_LAYERS - 1;

#ifndef RESIDUAL_M_URAM
    lsm_t m = RESIDUAL_LAYER_SCALAR_M[li];
#else
    lsm_t m_table[RESIDUAL_NUM_LAYERS];
#pragma HLS BIND_STORAGE variable=m_table type=ram_1p impl=uram
INIT_M:
    for (int i = 0; i < RESIDUAL_NUM_LAYERS; ++i) {
        m_table[i] = RESIDUAL_LAYER_SCALAR_M[i];
    }
    lsm_t m = m_table[li];
#endif

    residual_addB_core<1536>(acc2, ple, m, r_out);
}

}  // extern "C"
