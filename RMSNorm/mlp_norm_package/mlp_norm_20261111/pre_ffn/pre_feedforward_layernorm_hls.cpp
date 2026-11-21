#include "rmsnorm_pre_ffn_kernel.h"

// pre_feedforward_layernorm（Pre，35 層都有）+ gate_proj / up_proj 的 input SRQ 合併（方案 Q，任務 K）
// 輸入：acc1 = r_in + attn（residual_addA 在 has_mlp = 0 時的 tap_out），acc2_t = ap_int<26> @ F=7，1536 通道。
//       m_axi 上每元素 32 bit（int32 符號擴展），與 residual_addA 的 tap_out 相同，可直接接上。
// 輸出：gate_proj / up_proj 共用的 INT8 code（-128～127），實數 = code × s_in，
//       s_in = 該層 mlp.gate_proj.input_activation_scale（checkpoint 值，與 up_proj 相同）。
// layer_idx 為 runtime 參數（0～34），風格同 input_layernorm_hls。
// 舊版 hls/rmsnorm/pre_feedforward_layernorm_hls（INT16 輸入、重新校準 scale）保留作回歸，未修改。
extern "C" {

void pre_feedforward_layernorm_hls(
    const pfn_acc1_t acc1_in[PFN_D],
    int              layer_idx,
    pfn_act8_t       y_out[PFN_D])
{
#pragma HLS INTERFACE m_axi port=acc1_in offset=slave bundle=gmemS depth=1536
#pragma HLS INTERFACE m_axi port=y_out   offset=slave bundle=gmemS depth=1536
#pragma HLS INLINE off
#pragma HLS BIND_STORAGE variable=PFN_C type=ROM_1P impl=BRAM
    rmsnorm_pre_ffn_core(acc1_in, layer_idx, y_out);
}

}  // extern "C"
