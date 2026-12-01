/*******************************************************************************
** mlp_collect.cpp -- KERNEL 3: the cross-SLR reduction, 1 compute unit, SLR0.
**
** Reads the three INT32 partial-sum lanes in lockstep (all engines emit the
** same block order), adds them and writes p, the RAW down_proj MAC.
**
** Since the RMSNorm integration (2026-11-24) this is the hand-over point to
** post_feedforward_layernorm_hls: its input is "down_proj's INT32 MAC, no
** bias / s_in / weight scale / output scale, no requantize", and its Step0 is
** the down_proj output SRQ.  The c_down multiplier and the INT16 clamp that
** used to sit here are gone -- applying them would quantize twice.
**
** One kernel per source file: v++ copies the source into every .xo for
** software emulation, so kernels sharing a .cpp collide at link time.
*******************************************************************************/

#include "mlp_common.h"

// ###########################################################################
// KERNEL 3: mlp_collect  (1 CU, SLR0)
//
//   p_out[j] = (ps0 + ps1 + ps2)[j]          (INT32, natural channel order)
//
// Each engine's partial sum covers its 4096-wide K slice, so the sum is the
// full 12288-term dot product W_down[j] . h.  |p| <= F*2*128 < 2^22, so the
// INT32 sum of three INT32 lanes cannot wrap.
// ###########################################################################
extern "C" void mlp_collect(raw32_t *p_out,
                            hls::stream<pstrm_t> &ps0,
                            hls::stream<pstrm_t> &ps1,
                            hls::stream<pstrm_t> &ps2)
{
#pragma HLS INTERFACE axis port=ps0
#pragma HLS INTERFACE axis port=ps1
#pragma HLS INTERFACE axis port=ps2
#pragma HLS INTERFACE m_axi port=p_out offset=slave bundle=gmemC depth=1536

rq_blk:
	for (int blk = 0; blk < MLP_JOBS_DN; ++blk) {
		// the engines walk the down blocks in this order, 128 lanes each
		const int j0 = (blk / MLP_NPASS) * MLP_DN
		             + (blk % MLP_NPASS) * MLP_NLANE;
	rq_down:
		for (int nl = 0; nl < MLP_NLANE; ++nl) {
#pragma HLS PIPELINE II=1
			// ---- cross-SLR integer reduction (the three K slices) ----
			const acc_t p = (acc_t)(ap_int<32>)ps0.read()
			              + (acc_t)(ap_int<32>)ps1.read()
			              + (acc_t)(ap_int<32>)ps2.read();
			p_out[j0 + nl] = (raw32_t)p;
		}
	}
}
