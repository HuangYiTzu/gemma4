/*******************************************************************************
** mlp_engine.cpp -- KERNEL 2: the compute engine, ONE COMPUTE UNIT PER SLR.
**
** 3 CUs of this identical kernel (SLR0 / SLR1 / SLR2), free-running
** (ap_ctrl_none, stream ports only: the host never enqueues them, they block
** on the control lane until a token starts).  No SLR parameter is needed --
** the mover already selected this engine's tiles, so the local h index is a
** pure function of (job, pass, DSP column):
**     local = job*256 + (d/2)*8 + 2*np + (d&1)
** which is what the SLR-parameterised version reduced to.  The (d/2)*8 shape
** comes from the lane relabeling that makes the 32 pseudo-channels of one HBM
** address hit 32 different lane memories (see mlp_common.h).
**
** ONE MAC array (1536 DSP48E2) and ONE working set serve both projections:
**   job  0..15 : fused gate/up macro tile -> h[0..4095] of this SLR
**                (SRQ -> G' LUT -> INT8)
**   job 16..27 : down_proj block over the SLR's K slice, which is exactly the
**                h it just produced -> 128 INT32 partial sums to the collector
** Jobs retire in order, so h is complete before job 16 reads it.
**
** ROUTING-DRIVEN SHAPE.  Two Hardware builds failed in route_design with
** global congestion level 7, and report_design_analysis put THIS kernel at the
** top of every congested window in every SLR: the MAC pipeline (34-65 % of the
** cells) and the jbuf ping-pong (13-35 %).  Three changes answer that:
**   o) NO DATAFLOW.  One working set (128 URAM instead of 256) and no 2:1
**      ping-pong select on its 8192-bit read path.  (Builds 9-12 then let
**      load and compute take turns on that one buffer; job_slot below gets
**      the overlap back WITHOUT the second buffer -- see DOUBLE BUFFER IN
**      ONE URAM.)
**   o) 24 K-LANES, NOT 32: 1536 DSPs instead of 2048, fed through a 4-phase
**      gearbox (mlp_common.h) because a 64-bit word holds 32 weights.
**   o) THE ACCUMULATORS STAY IN THE DSPs.  The third Hardware build routed
**      every net but left 9,024 conflicting nodes, mostly at the input pins
**      of the MAC DSPs: HLS had built each "P += a * q" as DSP -> fabric
**      copy + two muxes -> back into the DSP (49,152 LUT/FF per engine).  The
**      MAC is now the RTL blackbox mlp_dsp_mac.v (see job_slot), so this
**      kernel must be synthesised with mlp_blackbox.tcl registered
**      (mlp_engine_compile.cfg for v++, run_hls.tcl locally).
**   (A DSP cascade for the K reduction was tried and measured; written in
**    HLS C++ it does not become a cascade -- see job_drain.)
**
** DOUBLE BUFFER IN ONE URAM (2026-11-20).  Builds 9-12 loaded a job and then
** computed it on the one working set: 18,572 of the 34,647 csynth cycles of a
** token were spent moving weights from the lane FIFOs into jbuf while the MAC
** array waited.  A lane's URAM holds 4096 words and a job uses 192 of them, so
** the second buffer costs no memory at all: each URAM is split by ADDRESS into
** region 0 (words 0..191) and region 1 (words 256..447).  Job j computes out
** of region j & 1 on one port while the weights of job j+1 stream into the
** other region on the other port.  What the failed builds paid for a second
** buffer does not come back:
**   - no second set of 128 URAMs, so the engine is not spread further apart;
**   - no select on the 8192-bit read path: the region is the TOP ADDRESS BIT
**     ({r, slot}), the URAM output still goes straight to the gearbox;
**   - each port has ONE user (A = MAC reads, B = intake writes), so the old
**     load/compute select in front of the read port disappears as well.
** HLS would build a ping-pong with DATAFLOW again, so there is none: job_slot
** is ONE II=1 loop that runs the MAC steps, the epilogue and the intake side by
** side.  The intake reads its lanes NON-BLOCKING, because the MAC pipeline must
** never stall (mlp_dsp_mac.v).  For the intake to need only one write per URAM
** per cycle, the host stores the weights in a different order inside every HBM
** address (mlp_shuffle_for_intake in mlp_model.h); jbuf ends up holding exactly
** the words it held before, so the MAC side is unchanged.
**
** One kernel per source file: v++ copies the source into every .xo for
** software emulation, so kernels sharing a .cpp collide at link time.
*******************************************************************************/

#include "mlp_common.h"

// ###########################################################################
// KERNEL 2: mlp_engine  (3 CUs, one per SLR, free-running)
// ###########################################################################

// ---- control block -> the engine's local tables --------------------------
static void recv_ctrl(hls::stream<wstrm_t> &ctrl, act_t xq[MLP_K],
                      acc_t rq_g[MLP_F_SLR], acc_t rq_u[MLP_F_SLR])
{
rc_x:
	for (int i = 0; i < MLP_K; i += MLP_VPW) {
#pragma HLS PIPELINE II=1
		axis_word_t d = ctrl.read();
		for (int v = 0; v < MLP_VPW; ++v) {
#pragma HLS UNROLL
			xq[i + v] = (act_t)(ap_int<8>)(ap_int<32>)
			            d.range(32 * v + 31, 32 * v);
		}
	}
rc_rg:
	for (int i = 0; i < MLP_F_SLR; i += MLP_VPW) {
#pragma HLS PIPELINE II=1
		axis_word_t d = ctrl.read();
		for (int v = 0; v < MLP_VPW; ++v) {
#pragma HLS UNROLL
			rq_g[i + v] = (acc_t)(ap_int<32>)d.range(32 * v + 31, 32 * v);
		}
	}
rc_ru:
	for (int i = 0; i < MLP_F_SLR; i += MLP_VPW) {
#pragma HLS PIPELINE II=1 
		axis_word_t d = ctrl.read();
		for (int v = 0; v < MLP_VPW; ++v) {
#pragma HLS UNROLL
			rq_u[i + v] = (acc_t)(ap_int<32>)d.range(32 * v + 31, 32 * v);
		}
	}
}

// ---- the intake: one sub-beat of the next job's weights into jbuf ---------
// An HBM address reaches the engine as MLP_WSUB = 4 sub-beats; sub-beat u is
// word u of all four lanes, 4 x 512 bit = 32 words of 64 bit.  Word k of a
// sub-beat is bits [64 * (k % 8) +: 64] of lane k / 8.
//
// Which (lane memory, slot) a word lands in is the job's working-set layout
// (mlp_common.h), unchanged since build 9: an address fills one slot group
// of 4 consecutive words in 32 of the 128 lane memories,
//     gate/up : lanes 4p + j % 4, slots (j / 4) * 48 + (b % 12) * 4 + 0..3
//               (b = address 0..191 of the job, j = b / 12)
//     down    : lanes 4p + r,     slots               (b % 32) * 4 + 0..3
//               (b = 0..127, r = b / 32)
// for p = 0..31.  Before this change pseudo-channel p's 256-bit beat held
// ALL FOUR words of lane 4p + c, so a sub-beat wrote 4 words into each of 8
// memories -- 4 writes per memory per cycle, one port could not keep up.  The
// host now stores the address transposed (mlp_shuffle_for_intake): sub-beat
// u carries slot u of all 32 lanes, word k for lane 4k + c.  So every sub-beat
// is exactly ONE write into each of 32 different memories, the data of memory
// nl is always word nl / 4 (a fixed wire, no select), and only the write
// enable depends on the address (nl % 4 == c).
static inline wbuf_t in_word(const axis_word_t d[MLP_WSTREAMS], int k)
{
#pragma HLS INLINE
	return (wbuf_t)d[k / MLP_WPW].range(64 * (k % MLP_WPW) + 63,
	                                    64 * (k % MLP_WPW));
}

// ---- the 24-of-32 gearbox: one step's slice of a lane ---------------------
// cur = the word this step reads, prev = the word the previous step read.
// Phase s % 4 picks where the 24 weights (48 bits) start inside {cur, prev};
// the table is in mlp_common.h.  Four constant bit ranges -> a 4:1 select per
// output bit, one LUT each, sitting right at the URAM output.
static inline ap_uint<64> gear_slice(wbuf_t cur, wbuf_t prev, int ph)
{
#pragma HLS INLINE
	const ap_uint<128> win = ((ap_uint<128>)cur << 64) | (ap_uint<128>)prev;
	ap_uint<64> seg = 0;
	switch (ph) {
	case 0:  seg.range(47, 0) = win.range(64 + 47, 64); break; // cur [ 0..23]
	case 1:  seg.range(47, 0) = win.range(48 + 47, 48); break; // prev[24..31] cur[0..15]
	case 2:  seg.range(47, 0) = win.range(32 + 47, 32); break; // prev[16..31] cur[0.. 7]
	default: seg.range(47, 0) = win.range(16 + 47, 16); break; // prev[ 8..31]
	}
	return seg;
}

// ---- one job slot: compute job `job`, take in job + 1 -------------------
//
// This is the ONLY multiply loop of the engine.  It appears once in the source
// and is called from one place, so HLS builds exactly one 1536-DSP array and
// both projections take turns on it.
//
//   gate/up (job < 16): 4 passes x 3 K tiles, operands from x_q,
//                       epilogue = SRQ -> G' LUT -> INT8 h
//   down    (job >= 16): 1 pass  x 8 K tiles, operands from h,
//                       epilogue = push the INT32 partial sums
//
// A K tile (512 K terms = 16 words per lane) takes MLP_KSTEP_HW = 22 steps of
// MLP_KLANE_HW = 24 K terms; the last step has 8 live K terms and zeroes the
// other 16 activations, so the garbage weights it sees multiply by 0.
//
// ONE II=1 LOOP, THREE THINGS PER CYCLE.  Every iteration of slot_cycle may
//   1) run one MAC step of the current pass      (jbuf region job & 1,     port A)
//   2) run one epilogue item of the current pass (one (gate, up) pair or one
//      partial sum) -- MAC step and epilogue are phases of the same schedule,
//      so a pass is 66 + 64 (gate/up) or 176 + 128 (down) iterations
//   3) take one sub-beat of job + 1             (jbuf region (job+1) & 1, port B)
// and the loop runs until both the compute schedule and the intake are done.
// job = -1 is the token's first slot: intake only (job 0's weights), which
// also runs while the engine still waits for the control block -- the host
// starts the movers before mlp_ctrl.  job = 27 has nothing to take in.
//
// Gate/up slots are intake-bound (768 sub-beats against 4 x 130 = 520 compute
// iterations), down slots too (512 against 304): the token now costs about
// what moving its weights costs, instead of moving plus computing.
//
// THE RULE THE BLACKBOX NEEDS: the 22 calls of a K tile arrive on consecutive
// clocks (mlp_dsp_mac.v has no clock enable).  So nothing in this loop may
// stall it:
//   - the intake reads its four lanes only after checking that ALL FOUR hold
//     a word (empty()), so a read never waits;
//   - the partial-sum write of a down epilogue goes into a 2048-deep FIFO
//     (mlp_link.cfg) that a whole token (1536 words) cannot fill.
// The blackbox is called on EVERY iteration; outside a K tile its inputs are
// don't-care (s == 0 there, so each call just restarts P), and only the drain
// of a tile's last step reads its output.  That is the "idle clocks between
// tiles" case mlp_dsp_mac.v allows.  After any change here, check "Final
// II = 1" for slot_cycle in the csynth log.
//
// DEPENDENCES HLS CANNOT SEE THROUGH:
//   buf : the MAC reads region job & 1, the intake writes region (job+1) & 1
//         -- never the same word.
//   h   : a gate/up epilogue writes h, every MAC step reads it -- but a gate/up
//         slot throws the h operands away (q takes x_q), and a down slot never
//         writes h.  The writes of job 15 have left the pipeline before the
//         job 16 slot starts (a loop only returns once it has drained).
// acc needs nothing: it is a register file, so HLS keeps the epilogue's read
// of it behind the drain's write on its own (it schedules that read later in
// the pipeline instead of raising the II).
static void job_slot(MLP_ELANES(MLP_EARG) job_buf_t buf, int job,
                     const act_t xq[MLP_K],
                     const acc_t rq_g[MLP_F_SLR],
                     const acc_t rq_u[MLP_F_SLR],
                     act_t h[MLP_F_SLR],
                     hls::stream<pstrm_t> &ps)
{
	// ---- the compute schedule of job ----
	const bool is_gu   = (job < MLP_JOBS_GU);
	const int  npass   = is_gu ? MLP_NPASS    : 1;              // 4 : 1
	const int  nktile  = is_gu ? MLP_KTILE_GU : MLP_KTILE_DN;   // 3 : 8
	const int  nepi    = is_gu ? MLP_PAIRS    : MLP_NLANE;      // 64 : 128
	const unsigned rd_base = (job & 1) * MLP_JBUF_REGION;

	// ---- the intake of job + 1 ----
	const int  nxt     = job + 1;
	const bool nxt_gu  = (nxt < MLP_JOBS_GU);
	const int  in_ncol = nxt_gu ? MLP_CPP      : MLP_CPP_D;     // 16 : 4
	const int  in_nbw  = nxt_gu ? MLP_GU_BPCOL : MLP_DN_BPROW;  // 12 : 32
	const unsigned wr_base = (nxt & 1) * MLP_JBUF_REGION;

	// gearbox history: the word each lane read on the previous step.  Only
	// phases 1..3 look at it, and phase 0 is the first step of every K tile,
	// so what it holds across a tile, pass or epilogue never matters.
	wbuf_t prev[MLP_NLANE];
#pragma HLS ARRAY_PARTITION variable=prev complete dim=1
	for (int i = 0; i < MLP_NLANE; ++i) {
#pragma HLS UNROLL
		prev[i] = 0;
	}

	// the pass's 128 column sums (gate/up: 64 (gate, up) pairs)
	acc_t acc[MLP_NLANE];
#pragma HLS ARRAY_PARTITION variable=acc complete dim=1

#ifndef __SYNTHESIS__
	// Software model only: the P registers of the 1536 DSPs (MLP_MAC in
	// mlp_common.h).  In hardware they are inside the DSP48E2s themselves,
	// so this array does not exist in the synthesised design at all.
	dsp_t mac_st[MLP_DSPS][MLP_KLANE_HW];
#endif

	// compute position: pass np, K tile kt, step s, or epilogue item e.
	// These are loop-carried state now, not loop indices, so HLS no longer
	// knows their range: as plain ints the activation address below became a
	// 32-bit signed multiply-and-divide chain in ONE stage (csynth estimate
	// 5.24 ns against 2.8 ns for the old loop).  Unsigned and exactly as wide
	// as they need to be, kb / 32 and friends are wiring again.
	ap_uint<3> np = 0;                    // 0..3
	ap_uint<4> kt = 0;                    // 0..7
	ap_uint<5> s  = 0;                    // 0..21
	ap_uint<8> e  = 0;                    // 0..127
	bool in_epi   = false;
	bool cmp_done = (job < 0);
	// intake position: column / row col, beat bw inside it, sub-beat u
	ap_uint<5> col = 0;                   // 0..15
	ap_uint<6> bw  = 0;                   // 0..31
	ap_uint<2> u   = 0;                   // 0..3
	bool in_done  = (nxt >= MLP_JOBS);

slot_cycle:
	while (!(cmp_done && in_done)) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=304 max=768
#pragma HLS DEPENDENCE variable=buf type=inter dependent=false
#pragma HLS DEPENDENCE variable=buf type=intra dependent=false
#pragma HLS DEPENDENCE variable=h   type=inter dependent=false
		const bool mac = !cmp_done && !in_epi;
		const bool epi = !cmp_done &&  in_epi;

		// ================= 1) one MAC step =================
		const unsigned su  = s;
		const unsigned ktu = kt;
		const unsigned npu = np;
		// gate/up: pass np lives in slot np*48 of every lane; down: slot 0
		const unsigned wbase = is_gu ? npu * MLP_GU_WORDS : 0;
		const unsigned ph    = su & (MLP_GEAR_PHASES - 1);  // gearbox phase
		// the word this step reads: the last one it touches, clamped so the
		// half-empty last step never reads past its K tile
		const unsigned wg    = MLP_GEAR_WORD(su);
		const unsigned wi    = rd_base + wbase + ktu * MLP_KSTEP
		                     + (wg < MLP_KSTEP ? wg : MLP_KSTEP - 1);

		// ---- activations: 24 consecutive K terms from 32 banks ----
		// K term kb + kl lives in bank (kb + kl) % 32, row (kb + kl) / 32.
		// kb % 32 is 0 / 24 / 16 / 8, so bank b holds the operand from
		// row r0 when b >= kb % 32 and from row r0 + 1 otherwise.  Every
		// bank is read exactly ONCE per cycle at a computed row, which is
		// what keeps the 32 reads conflict-free (a plain xq[kb + kl]
		// with a run-time kb % 32 is not provably conflict-free and
		// would cost II).  Rows past the end only feed zeroed lanes, so
		// they are clamped to stay in range.
		const unsigned kb  = ktu * MLP_DN + su * MLP_KLANE_HW;   // first K term
		const unsigned r0  = kb / MLP_QBANKS;
		const unsigned kph = (kb / 8) & (MLP_GEAR_PHASES - 1); // kb % 32 / 8

		act_t bx[MLP_QBANKS], bh[MLP_QBANKS];
#pragma HLS ARRAY_PARTITION variable=bx complete dim=1
#pragma HLS ARRAY_PARTITION variable=bh complete dim=1
		for (int b = 0; b < MLP_QBANKS; ++b) {
#pragma HLS UNROLL
			const unsigned r  = ((unsigned)b >= kph * 8) ? r0 : r0 + 1;
			// Operand mux: x_q for gate/up, h for down.  is_gu is a
			// RUN-TIME value, so HLS schedules BOTH reads every cycle;
			// the unused one must still be in range and hit bank b.
			const unsigned rx = is_gu ? (r < MLP_XQ_ROWS ? r : MLP_XQ_ROWS - 1) : 0;
			const unsigned rh = (r < MLP_H_ROWS ? r : MLP_H_ROWS - 1);
			bx[b] = xq[rx * MLP_QBANKS + b];
			bh[b] = h [rh * MLP_QBANKS + b];
		}

		act_t q[MLP_KLANE_HW];
#pragma HLS ARRAY_PARTITION variable=q complete dim=1
		for (int kl = 0; kl < MLP_KLANE_HW; ++kl) {
#pragma HLS UNROLL
			// (kph*8 + kl) & 31: the low 3 bits are the constant kl & 7,
			// so this is a 4:1 select per operand, not a 32:1
			const unsigned b    = (kph * 8 + kl) & (MLP_QBANKS - 1);
			const bool     live = (su * MLP_KLANE_HW + kl) < MLP_DN;
			q[kl] = live ? (is_gu ? bx[b] : bh[b]) : (act_t)0;
		}

		// ---- weights: one word per lane, 24 weights out of the gearbox
		ap_uint<64> seg[MLP_NLANE];
#pragma HLS ARRAY_PARTITION variable=seg complete dim=1
		for (int nl = 0; nl < MLP_NLANE; ++nl) {
#pragma HLS UNROLL
			const wbuf_t cur = buf[nl][wi];
			seg[nl]  = gear_slice(cur, prev[nl], ph);
			prev[nl] = cur;
		}

		// ---- 1536 DSP48E2: each accumulates in its own P register ----
		// Each one accumulates the K tile in its OWN P register (mlp_dsp_mac,
		// an RTL blackbox).  There is no P array here and no "P = 0" before
		// the tile: step s == 0 tells the DSPs to start over, and the tile's
		// sums come out of the DSPs on the last step, where they are drained
		// straight away (below).
		//
		// WHY NOT "P += a * q" IN C++.  That is what this loop used to say,
		// and HLS built every accumulator as DSP P -> fabric copy register +
		// pipeline-bypass mux (ap_sig_allocacmp) + "first step ? 0" mux ->
		// back into the DSP's C port.  Per engine that is 1536 x 32 = 49,152
		// LUTs and FFs and ~100 k wires, all switched by
		// ap_enable_reg_pp0_iter8 -- the 49,152-load net of the third
		// Hardware build's high_fanout.rpt -- and the input-pin (IMUX)
		// conflicts that failed its route_design sat right at those DSPs.
		// Three C++ codings were synthesised on a small copy of this loop
		// (reset per tile, never reset + difference, one flat loop with
		// "s == 0 ? m : P + m"): every one kept P in the fabric, because HLS
		// inserts that bypass mux for any loop-carried variable of a
		// pipelined loop.  Only RTL keeps it in the DSP.
		//
		// w_lo / w_hi are the two packed columns; the (w_hi << 18) + w_lo
		// packing happens in the DSP pre-adder (mlp_dsp_mac.v).  r[d][kl] is
		// that DSP's P[31:0] after this step; only a tile's last step is read.
		const bool first = (s == 0);
		dsp_out_t r[MLP_DSPS][MLP_KLANE_HW];
#pragma HLS ARRAY_PARTITION variable=r complete dim=0
	job_dsp:
		for (int d = 0; d < MLP_DSPS; ++d) {
#pragma HLS UNROLL
			for (int kl = 0; kl < MLP_KLANE_HW; ++kl) {
#pragma HLS UNROLL
				r[d][kl] = MLP_MAC(mac_st[d][kl],
				                   w_at(seg[2 * d    ], kl),
				                   w_at(seg[2 * d + 1], kl),
				                   q[kl], first);
			}
		}

		// ---- last step of a K tile: drain -> PRE-ADD -> split -> acc ----
		// The packed format is additive (mlp_common.h), so the K-lanes are
		// summed as raw accumulators FIRST and the borrow correction runs once
		// per MLP_SPLIT_SPAN = 12 lanes: 64 x 2 = 128 corrections.
		// MLP_SPLIT_SPAN x MLP_KSTEP_HW products stay inside the low field's
		// window (asserted in mlp_common.h).  The 32-bit DSP outputs are
		// widened to 48 bits before the sum (12 x |P| can exceed 2^31).  The
		// first tile of a pass starts the column sums over (kt == 0), which
		// replaces the "acc = 0" that used to sit in front of the pass.
		//
		// The drain reads the DSP outputs the cycle they appear instead of
		// parking 1536 x 32 bits in fabric registers until the pass ends.
		//
		// NOT A DSP CASCADE.  Summing the 12 lanes on the DSPs' own
		// PCOUT -> PCIN wires instead of this adder tree was tried and
		// measured on one DSP column (Vivado 2022.1 synthesis, xcu280):
		//   tree  (this code)  : 24 DSP,  745 LUT, 1136 FF, 47.6 k pins
		//   chain (HLS C++)    : 24 DSP,  837 LUT, 1342 FF, 46.7 k pins,
		//                        0 PCIN driven by a PCOUT
		// HLS keeps every partial sum in its own fabric register between two
		// DSPs, which is exactly what stops Vivado from inferring the cascade.
		// A real cascade would have to be part of mlp_dsp_mac.v.
		if (mac && s == MLP_KSTEP_HW - 1) {
		job_drain:
			for (int d = 0; d < MLP_DSPS; ++d) {
#pragma HLS UNROLL
				acc_t sl = 0, sh = 0;
			job_split:
				for (int g = 0; g < MLP_SPLIT_GROUPS; ++g) {
#pragma HLS UNROLL
					dsp_t sum = 0;
					for (int k = 0; k < MLP_SPLIT_SPAN; ++k) {
#pragma HLS UNROLL
						sum += (dsp_t)r[d][g * MLP_SPLIT_SPAN + k];
					}
					acc_t lo, hi;
					dsp_split(sum, lo, hi);
					sl += lo;
					sh += hi;
				}
				acc[2 * d    ] = (kt == 0 ? (acc_t)0 : acc[2 * d    ]) + sl;
				acc[2 * d + 1] = (kt == 0 ? (acc_t)0 : acc[2 * d + 1]) + sh;
			}
		}

		// ================= 2) one epilogue item =================
		if (epi) {
			if (is_gu) {
				// 128 fused columns done = 64 (gate, up) pairs; this is pair
				// e.  The engine owns exactly the h slice its 16 tiles
				// produce, so the local index needs no SLR term -- but it does
				// have to undo the lane relabeling of the working set
				// (mlp_common.h):
				//     lane 2d of pass np = fused column
				//         lc = (2d / 4) * 16 + 4 * np + (2d % 4)
				//     intermediate channel i = (job * 512 + lc) / 2
				//                            = job * 256 + (d / 2) * 8 + 2 * np + (d & 1)
				// d = 0..63 and np = 0..3 cover 0..255 exactly once, so the
				// whole 256-channel slice of a tile is still written once.
				const int d     = (int)e;
				const int local = job * (MLP_DN / 2)
				                + (d / MLP_GU_HG) * (MLP_CPP / 2)
				                + MLP_GU_HG * (int)npu
				                + (d % MLP_GU_HG);

				// SRQ at the gate_proj / up_proj output scales
				ap_int<64> pg = (ap_int<64>)acc[2 * d    ]
				              * (ap_int<64>)rq_g[local];
				ap_int<64> pu = (ap_int<64>)acc[2 * d + 1]
				              * (ap_int<64>)rq_u[local];
				act_t q_g = clamp_i8((ap_int<32>)rne_sh<MLP_RQ_SHIFT>(pg));
				act_t q_u = clamp_i8((ap_int<32>)rne_sh<MLP_RQ_SHIFT>(pu));

				// G' folds dequant -> GELU -> rescale to S_H (exact), int16
				// with MLP_GLUT_FRAC fraction bits; |G' * q_u| < 2^23 fits int32
				ap_int<32> gp = (ap_int<32>)
				                (ap_int<16>)GELU_LUT_I16[(int)q_g + 128];
				ap_int<32> hv = gp * (ap_int<32>)q_u;
				h[local] = clamp_i8(rne_sh<MLP_GLUT_FRAC>(hv));
			} else {
				// the collector adds the three engines lane by lane, so the
				// block order (job) and the lane order are the whole protocol
				ps_put(ps, acc[(int)e]);
			}
		}

		// ================= 3) one intake sub-beat =================
		// All four checks are made unconditionally and combined with '&', not
		// '&&': short-circuit evaluation made HLS chain them one after another
		// (4 x 1 ns of "axis request" in front of the read, csynth 5.2 ns).
		const bool v0 = !w_0.empty();
		const bool v1 = !w_1.empty();
		const bool v2 = !w_2.empty();
		const bool v3 = !w_3.empty();
		if (!in_done & v0 & v1 & v2 & v3) {
			axis_word_t d[MLP_WSTREAMS];
#pragma HLS ARRAY_PARTITION variable=d complete dim=1
			d[0] = w_0.read();
			d[1] = w_1.read();
			d[2] = w_2.read();
			d[3] = w_3.read();

			// gate/up: column j = col of the PC block, pass np = j / 4
			// down   : row r = col of the PC block
			const unsigned colu = col;
			const unsigned c    = colu % MLP_GU_GRP;
			const unsigned slot = wr_base
			                    + (nxt_gu ? (colu / MLP_GU_GRP) * MLP_GU_WORDS : 0)
			                    + (unsigned)bw * MLP_WPB_AXI + (unsigned)u;
		in_store:
			for (int nl = 0; nl < MLP_NLANE; ++nl) {
#pragma HLS UNROLL
				if ((unsigned)(nl % MLP_GU_GRP) == c)
					buf[nl][slot] = in_word(d, nl / MLP_GU_GRP);
			}

			if (u == MLP_WSUB - 1) {
				u = 0;
				if (bw == in_nbw - 1) {
					bw = 0;
					if (col == in_ncol - 1) in_done = true;
					else                    ++col;
				} else {
					++bw;
				}
			} else {
				++u;
			}
		}

		// ================= advance the compute schedule =================
		if (mac) {
			if (s == MLP_KSTEP_HW - 1) {
				s = 0;
				if (kt == nktile - 1) { kt = 0; in_epi = true; }
				else                  { ++kt; }
			} else {
				++s;
			}
		} else if (epi) {
			if (e == nepi - 1) {
				e = 0;
				in_epi = false;
				if (np == npass - 1) cmp_done = true;
				else                 ++np;
			} else {
				++e;
			}
		}
	}
}

extern "C" void mlp_engine(hls::stream<wstrm_t> &ctrl,
                           MLP_ELANES(MLP_EARG)
                           hls::stream<pstrm_t> &ps)
{
#pragma HLS INTERFACE axis port=ctrl
#pragma HLS INTERFACE axis port=w_0
#pragma HLS INTERFACE axis port=w_1
#pragma HLS INTERFACE axis port=w_2
#pragma HLS INTERFACE axis port=w_3
#pragma HLS INTERFACE axis port=ps
	// free-running: no control registers, no host enqueue, started by data
#pragma HLS INTERFACE ap_ctrl_none port=return

	// NOT static: the three CUs are three instances of this same kernel, and in
	// software emulation they are three threads of ONE process -- function-scope
	// statics would be SHARED storage and the engines would overwrite each
	// other's requant tables and h slice (plausible-looking but wrong results,
	// only the all-zero test case still passing).  As automatic arrays each CU
	// gets its own, which is also the physical truth in hardware: HLS turns
	// them into this module's own on-chip memories either way.
	act_t xq[MLP_K];
	acc_t rq_g[MLP_F_SLR], rq_u[MLP_F_SLR];
	act_t h[MLP_F_SLR];
	// The banking factor follows the WIDEST access of each array:
	//   xq / h    : job_slot reads 24 CONSECUTIVE operands per cycle from a
	//               start that moves by 24 per step; with 32 banks each bank is
	//               read once per cycle at a computed row (see job_slot), so
	//               the reads never collide and the loop keeps II=1.  Both
	//               arrays are INT8 and tiny (1.5 KB / 4 KB), so the banks cost
	//               LUTRAM/FF, not BRAM or URAM.
	//   rq_g/rq_u : written 16 per control word, read ONE per cycle by the
	//               gate/up epilogue -- 16 is already the widest access, more
	//               banks would only split the 32 BRAMs they sit in.
#pragma HLS ARRAY_PARTITION variable=xq   cyclic factor=32 dim=1
#pragma HLS ARRAY_PARTITION variable=rq_g cyclic factor=16 dim=1
#pragma HLS ARRAY_PARTITION variable=rq_u cyclic factor=16 dim=1
#pragma HLS ARRAY_PARTITION variable=h    cyclic factor=32 dim=1

	// The working set: 128 lane memories, each split into two job regions
	// (DOUBLE BUFFER IN ONE URAM at the top of this file).  Job j computes out
	// of region j & 1 while job j + 1 streams into the other one, so 2 x 192 KB
	// of job data live in the same 128 URAMs that held one job before: a lane
	// uses words 0..191 and 256..447 of its 4096.
	//
	// There used to be two working sets: the job loop was a DATAFLOW region, so
	// HLS double-buffered jbuf as TWO sets of memories (256 URAM, 80 % of an
	// SLR) and put a 2:1 select on every one of the 8192 bits the MAC array
	// reads per cycle -- 13-35 % of the cells in the congested windows of the
	// failed builds.  Here the region is the top bit of the ADDRESS, so neither
	// comes back; job_slot is written without DATAFLOW for the same reason.
	//
	// TRUE dual port: both ports can read OR write.  job_slot uses one for the
	// MAC's read and the other for the intake's write in the same cycle.  RAM_2P
	// has one write port only, and HLS used to buy a second one by silently
	// partitioning dim 2 cyclic-2 (HLS 214-270) -- which DOUBLED the memory
	// count.  Asking for T2P directly avoids that.
	//   impl=URAM : 1 URAM per lane -> 128 of the 320 per SLR
	//   impl=BRAM : 4 BRAM18 per lane -> 512 of the 1344 per SLR
	job_buf_t jbuf;
#pragma HLS ARRAY_PARTITION variable=jbuf complete dim=1
//#pragma HLS BIND_STORAGE variable=jbuf type=RAM_T2P impl=BRAM
#pragma HLS BIND_STORAGE variable=jbuf type=RAM_T2P impl=URAM

	// One token = 29 job slots.  Slot -1 only takes in job 0, and it comes
	// BEFORE the control block on purpose: the host starts the movers first,
	// so job 0 is usually in place by the time x_q arrives.  Every later slot
	// computes one job and takes in the next.  One call site for job_slot, so
	// HLS builds ONE MAC array (recv_ctrl sits inside the loop for the same
	// reason).
token_loop:
	for (;;) {
	job_loop:
		for (int job = -1; job < MLP_JOBS; ++job) {
			// blocks here until mlp_ctrl starts the token
			if (job == 0) recv_ctrl(ctrl, xq, rq_g, rq_u);
			job_slot(MLP_ELANES(MLP_EPASS) jbuf, job, xq, rq_g, rq_u, h, ps);
		}

#ifndef __SYNTHESIS__
		break;            // C simulation: exactly one token per call
#endif
	}
}
