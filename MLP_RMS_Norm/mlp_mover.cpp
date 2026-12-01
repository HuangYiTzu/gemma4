/*******************************************************************************
** mlp_mover.cpp -- KERNEL 1 of the Gemma-4-E2B MLP accelerator: the weight
**                  data mover.  MLP_NMV = 4 IDENTICAL COMPUTE UNITS in SLR0.
**
** CU j owns MLP_NPC_MV = 8 HBM pseudo-channels (local AXI, zero SLL) and hands
** every engine MLP_WSTREAMS_MV = 1 of its MLP_WSTREAMS = 4 weight lanes.  The
** four CUs together deliver every HBM address of the three SLRs at
** 768 B/cycle, the rate the 4-lane link (kernel.h, FOUR LANES PER ENGINE)
** allows: 4 cycles per address.
**
** NOTHING here knows which CU it is.  Which HBM banks a CU reads and which
** engine lane it drives are decided entirely by sp= and stream_connect= in
** mlp_link.cfg, so all four CUs are one netlist:
**
**     CU j  ->  HBM[8j .. 8j+7]  ->  engine lane j of engines 1..3
**
** WHY FOUR AND NOT ONE.  A single mover put every SLR-crossing net in the same
** place, and SLLs are allocated per COLUMN: route_design measured 207 % demand
** on one column against 14 % on another and refused the design (VPL 35-3,
** global congestion level 7) even though the boundary TOTAL was only 83 %.
** Four CUs, each anchored to its own contiguous block of HBM banks, start
** their crossings from four points spread across the die width.  kernel.h has
** the full argument; mlp_link.cfg pins the placement down with a pblock per CU.
**
** SEQUENTIAL READS (2026-10-19).  The mover used to read, for every address,
** one beat of each SLR's region -- b0 + b, b1 + b, b2 + b, 96 KB apart -- from
** the same port.  Those three sequences interleave on one AXI port, so HLS
** could not form a burst ("Fail 214-231, access is clobbered by load"), every
** request was a single 32 B beat, and 16 outstanding requests against the HBM
** read latency held a mover to ~22 cycles per address on the board instead of
** 4.  The host now uploads each channel in exactly the order consumed here
** (HBM beat n = 3 * a + s, kernel.h HBM UPLOAD ORDER), so the three reads of
** an iteration are beats 3a, 3a+1, 3a+2 and every port walks its channel
** 0, 1, 2, ... 13823: csynth infers ONE sequential burst of 13824 beats per
** port (the m_axi adapter cuts it into 16-beat requests).  What the engines
** receive, beat for beat, is unchanged.
**
** The control plane (x_q / r_g / r_u -> the ctrl lanes) lives in its own
** kernel, mlp_ctrl.cpp: if it stayed here, CU 1 would need three AXIS ports
** the other three CUs do not have and the four could not be one kernel.
**
** One kernel per source file: v++ copies the source into every .xo for
** software emulation, so kernels sharing a .cpp collide at link time.
*******************************************************************************/

#include "mlp_common.h"

// ###########################################################################
// KERNEL 1: mlp_mover  (MLP_NMV CUs, SLR0)
// ###########################################################################

// the literal II=4 of mv_seq below (HLS pragmas cannot take a #define)
typedef char mlp_mv_ii_assert[(MLP_MV_II == 4) ? 1 : -1];

// ---- every address of the three SLRs, in HBM upload order -----------------
//
// The addresses are the same in every channel image and therefore in every
// mover CU -- only the SET of channels read differs, and that is a link-time
// decision.  Address a = 0 .. 4607 runs through the 16 gate/up jobs (192
// addresses each) and then the 12 down jobs (128 each); the jobs need no loop
// of their own any more, they are just consecutive runs of a.
//
// One address for every SLR per iteration: 3 consecutive reads per HBM port
// and MLP_WSUB = 4 writes per lane, so the lane sets II = 4 (MLP_MV_II) --
// 8 ports x 32 B x 3/4 = 192 B/cycle here, 768 B/cycle once the four CUs are
// counted.  (With 8 lanes: II = 3, 1024 B/cycle.)
static void mv_seq(MLP_HBM_PORTS(MLP_HBM_ARG)
                   hls::stream<wstrm_t> &w0_0,
                   hls::stream<wstrm_t> &w1_0,
                   hls::stream<wstrm_t> &w2_0)
{
mv_seq:
	for (int a = 0; a < MLP_ADDRS_SLR; ++a) {
#pragma HLS PIPELINE II=4
		hbm_word_t c0[MLP_NPC_MV], c1[MLP_NPC_MV], c2[MLP_NPC_MV];
#pragma HLS ARRAY_PARTITION variable=c0 complete dim=1
#pragma HLS ARRAY_PARTITION variable=c1 complete dim=1
#pragma HLS ARRAY_PARTITION variable=c2 complete dim=1

		// beats 3a (SLR0), 3a+1 (SLR1), 3a+2 (SLR2) of every port
#define MLP_RD(i) c0[i] = w_hbm_##i[MLP_NSLR * a + 0]; \
                  c1[i] = w_hbm_##i[MLP_NSLR * a + 1]; \
                  c2[i] = w_hbm_##i[MLP_NSLR * a + 2];
		MLP_HBM_PORTS(MLP_RD)
#undef MLP_RD

		send_addr(c0, w0_0);
		send_addr(c1, w1_0);
		send_addr(c2, w2_0);
	}
}

extern "C" void mlp_mover(MLP_HBM_PORTS(MLP_HBM_ARG)
                          hls::stream<wstrm_t> &w0_0,
                          hls::stream<wstrm_t> &w1_0,
                          hls::stream<wstrm_t> &w2_0)
{
	// ---- this CU's MLP_NPC_MV pseudo-channels, all local to SLR0 ---------
	// The ports are numbered from zero in EVERY CU; mlp_link.cfg decides
	// which HBM banks CU j actually sees.  depth still counts the whole
	// channel image (13824 = MLP_CH_BYTES / 32): the split is across
	// channels, not within one.
	//
	// max_widen_bitwidth=256 keeps each port at the HBM's native 256 bit.
	// Without it HLS widens the now-sequential access to 512 bit, which
	// doubles the read buffer (16 -> 30 BRAM18 per port, ~450 BRAM18 over
	// the four CUs in SLR0) and makes v++ add a width converter in front of
	// all 32 HBM ports -- for no bandwidth: the lane, not the port, sets II.
#pragma HLS INTERFACE m_axi port=w_hbm_0 offset=slave bundle=hbm0 depth=13824 max_widen_bitwidth=256
#pragma HLS INTERFACE m_axi port=w_hbm_1 offset=slave bundle=hbm1 depth=13824 max_widen_bitwidth=256
#pragma HLS INTERFACE m_axi port=w_hbm_2 offset=slave bundle=hbm2 depth=13824 max_widen_bitwidth=256
#pragma HLS INTERFACE m_axi port=w_hbm_3 offset=slave bundle=hbm3 depth=13824 max_widen_bitwidth=256
#pragma HLS INTERFACE m_axi port=w_hbm_4 offset=slave bundle=hbm4 depth=13824 max_widen_bitwidth=256
#pragma HLS INTERFACE m_axi port=w_hbm_5 offset=slave bundle=hbm5 depth=13824 max_widen_bitwidth=256
#pragma HLS INTERFACE m_axi port=w_hbm_6 offset=slave bundle=hbm6 depth=13824 max_widen_bitwidth=256
#pragma HLS INTERFACE m_axi port=w_hbm_7 offset=slave bundle=hbm7 depth=13824 max_widen_bitwidth=256

	// CU-to-CU links (v++ stream_connect, see mlp_link.cfg)
#pragma HLS INTERFACE axis port=w0_0
#pragma HLS INTERFACE axis port=w1_0
#pragma HLS INTERFACE axis port=w2_0

	mv_seq(MLP_HBM_PORTS(MLP_HBM_PASS)
	       w0_0, w1_0, w2_0);
}
