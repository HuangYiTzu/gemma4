/*******************************************************************************
** tb_MLP.cpp -- C-simulation testbench for the Gemma-4-E2B MLP layer together
**               with the two RMSNorm kernels around it (package
**               mlp_norm_20261111):
**
**     acc1 -> pre_feedforward_layernorm_hls -> x_q (packed INT8)
**          -> mlp_ctrl + 4 x mlp_mover + 3 x mlp_engine + mlp_collect
**          -> p (raw INT32 down_proj MAC)
**          -> post_feedforward_layernorm_hls -> delta24 (INT24 @ F=7)
**
**   1) loads the real INT2 weights and scales of layer 15 from the
**      bin_packing_mlp.py export (mlp_bin_output/layer_15, format at the top
**      of mlp_model.h).  The 32 x 4 weight files are the HBM pseudo-channel
**      images in region layout; like host.cpp, image_to_axi re-orders them
**      into the HBM UPLOAD ORDER (kernel.h) before the mover sees them;
**   2) checks the packing contract directly: 80000 randomly chosen weights
**      are decoded straight out of the HBM image with the kernel's own
**      address arithmetic and compared against the sequentially decoded
**      matrices the golden model uses;
**   3) derives the per-channel requant multipliers r_g / r_u from the
**      checkpoint's weight and activation scales (once per layer);
**   4) runs every test case through the kernels and compares each stage
**      against the reference chain, BIT-EXACTLY.
**
** Two kinds of test case:
**   x_q cases    (MLP_NB_TESTS, default 11): one INT8 activation vector from
**                mlp_gen_x (mlp_model.h, MLP_TC_*) is written straight into
**                x_q, i.e. pre_ffn is skipped -- the MLP's own corner cases.
**   chain cases  (MLP_NB_CHAIN, default 4): one real acc1 vector of this
**                layer from the package's pfn_vectors.bin goes through
**                pre_ffn first, exactly as on the board.  4 = one of each
**                kind (real, extreme, rand, outlier); the layer has 88.
**
** Reference model ("method A", see rms_ref.h): mlp_golden (C, independent)
** for x_q -> p, and the RMSNorm package's own HLS C++ functions for the two
** RMSNorm stages.  Checked per case:
**   x_q (chain)  DUT pre_ffn  == rms_ref_pre_ffn(acc1)  == the Python golden's
**                expected codes stored in pfn_vectors.bin
**   p            DUT MLP      == mlp_golden(x_ref)
**   delta24      DUT post_ffn(DUT p) == rms_ref_post_ffn(golden p)
** In C simulation the RMSNorm DUT and its reference are the same C++ code, so
** what is tested there is the INTEGRATION: the packed x_q hand-over into
** mlp_ctrl, the raw-MAC hand-over into post_ffn and the layer index.  The
** independent check of pre_ffn is the Python golden column.
**
** csim is slow, so the suite size is a compile-time knob:
**     -DMLP_NB_TESTS=5    the five hand-picked x_q corners only
**     -DMLP_NB_CHAIN=0    no chain cases (no pfn_vectors.bin needed)
** The export directory is found via $MLP_LAYER_DIR, -DMLP_LAYER_DIR=path or
** by walking up from the cwd; pfn_vectors.bin via $MLP_PFN_VECTORS or by
** walking up to mlp_norm_20261111/ (rms_ref.cpp).
*******************************************************************************/

#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "kernel.h"
#include "mlp_model.h"
#include "rms_ref.h"

#ifndef MLP_NB_CHAIN
#define MLP_NB_CHAIN 4
#endif

// ---------------------------------------------------------------------------
// Images and vectors (static: far too large for the stack)
// ---------------------------------------------------------------------------
static mlp_img_t   img;                                   // 32 x 432 KB, file (region) layout
static mlp_img_t   img_hbm;                               // same bytes in HBM upload order
static hbm_word_t  ch[MLP_NPC][MLP_CH_WORDS];             // 256-bit AXI view of img_hbm
static mlp_layer_t layer;

// The CU-to-CU links of the four MLP kernels (hls::stream is unbounded in
// csim, so the kernels can be called one after another instead of
// concurrently).  tb_w[s][i] is lane i of engine s; mover CU j drives lanes
// j*MLP_WSTREAMS_MV .. +MLP_WSTREAMS_MV-1, exactly as stream_connect does.
static hls::stream<wstrm_t> tb_ctrl[MLP_NSLR];
static hls::stream<wstrm_t> tb_w[MLP_NSLR][MLP_WSTREAMS];
static hls::stream<pstrm_t> tb_ps[MLP_NSLR];

// run_case below spells out the mover's port list, so it is the one place that
// hard-codes the CU's arity.  Retuning MLP_NMV must update it.
typedef char tb_mover_arity_assert[
	(MLP_NPC_MV == 8 && MLP_WSTREAMS_MV == 1) ? 1 : -1];

static int x_q[MLP_K], r_g[MLP_F], r_u[MLP_F];

// ---- the global-memory buffers, as the kernels see them -------------------
//   PLRAM[0]: k_acc1 (pre_ffn in), k_xq8 (pre_ffn out = mlp_ctrl's x_q, which
//             reads the SAME bytes as k_xw, 128-bit words), k_rg, k_ru
//   PLRAM[1]: k_p (mlp_collect out = post_ffn in), k_y (post_ffn out)
static ap_int<26>  k_acc1[MLP_RMS_D];
static ap_int<8>   k_xq8[MLP_K];
static xq_word_t   k_xw[MLP_XQ_WORDS];
static axis_word_t k_rg[MLP_RQ_WORDS], k_ru[MLP_RQ_WORDS];
static raw32_t     k_p[MLP_N_DOWN];
static ap_int<32>  k_mac[MLP_N_DOWN];
static ap_int<24>  k_y[MLP_N_DOWN];

// The mover reads r_g / r_u AS 512-bit words (kernel.h): value i sits at bits
// [32*(i%16)+31 : 32*(i%16)] of word i/16, which is where a little-endian AXI
// master would place the i-th INT32 of a plain int array.
static void mlp_pack_i32(axis_word_t *dst, const int *src, int n)
{
	for (int i = 0; i < n; ++i) {
		const int v = i % MLP_VPW;
		dst[i / MLP_VPW].range(32 * v + 31, 32 * v) =
			(ap_uint<32>)(ap_int<32>)src[i];
	}
}

// mlp_ctrl reads the INT8 buffer pre_ffn wrote as 128-bit words: byte i at
// bits [8*(i%16)+7 : 8*(i%16)] of word i/16 (little endian, plain int8 array).
static void mlp_pack_i8(xq_word_t *dst, const ap_int<8> *src, int n)
{
	for (int i = 0; i < n; ++i) {
		const int v = i % MLP_VPW;
		dst[i / MLP_VPW].range(8 * v + 7, 8 * v) = (ap_uint<8>)src[i];
	}
}

// ---- reference chain ------------------------------------------------------
static signed char ref_x8[MLP_K];         // rms_ref_pre_ffn(acc1)
static int         g_h [MLP_F];
static long long   g_ps[MLP_N_DOWN];      // mlp_golden: raw MAC
static int         g_p32[MLP_N_DOWN];
static int         ref_y[MLP_N_DOWN];     // rms_ref_post_ffn(golden p)

static rms_pfn_case_t *chain = 0;         // the chain cases (pfn_vectors.bin)
static int             nb_chain = 0;

// file image -> HBM upload order (exactly what host.cpp uploads: interleave,
// then the intake transpose) -> 256-bit AXI words (little endian, as on any
// AXI master)
static void image_to_axi()
{
	for (int p = 0; p < MLP_NPC; ++p)
		mlp_interleave_for_mover(img[p], img_hbm[p]);
	unsigned char *hbm[MLP_NPC];
	for (int p = 0; p < MLP_NPC; ++p) hbm[p] = img_hbm[p];
	mlp_shuffle_for_intake(hbm);
	for (int p = 0; p < MLP_NPC; ++p)
		for (int w = 0; w < MLP_CH_WORDS; ++w)
			for (int u = 0; u < 4; ++u) {
				unsigned long long v = 0;
				const unsigned char *s =
				    &img_hbm[p][(size_t)w * MLP_AXI_BYTES + 8 * u];
				for (int n = 7; n >= 0; --n) v = (v << 8) | s[n];
				ch[p][w].range(64 * u + 63, 64 * u) = v;
			}
}

typedef struct {
	int x_mis_ref, x_mis_py;  // chain cases: x_q vs rms_ref / vs Python golden
	int p_mis;                // p vs mlp_golden
	int y_mis;                // delta24 vs rms_ref_post_ffn(golden p)
	int y_min, y_max;
} tb_res_t;

static const char *tb_case_name(int tc)
{
	if (tc < MLP_NB_TESTS) return mlp_case_name(tc);
	return rms_pfn_kind_name(chain[tc - MLP_NB_TESTS].kind);
}

// ---- run one test case: stimulus -> reference -> kernels -> compare -------
static bool run_case(int tc, tb_res_t *r, mlp_cov_t *cov)
{
	const bool is_chain = tc >= MLP_NB_TESTS;
	r->x_mis_ref = r->x_mis_py = r->p_mis = r->y_mis = 0;

	if (is_chain) {
		// ---- pre_ffn: acc1 -> x_q (PLRAM[0]) ----
		const rms_pfn_case_t *c = &chain[tc - MLP_NB_TESTS];
		for (int i = 0; i < MLP_RMS_D; ++i) k_acc1[i] = c->x[i];
		pre_feedforward_layernorm_hls(k_acc1, MLP_LAYER_IDX, k_xq8);

		rms_ref_pre_ffn(c->x, MLP_LAYER_IDX, ref_x8);
		for (int i = 0; i < MLP_K; ++i) {
			const int hw = k_xq8[i].to_int();
			if (hw != ref_x8[i]) {
				if (r->x_mis_ref++ < 5)
					printf("TB-Error: case %d x_q[%4d] hw=%4d ref=%4d\n", tc, i, hw, ref_x8[i]);
			}
			if (hw != c->expected[i]) {
				if (r->x_mis_py++ < 5)
					printf("TB-Error: case %d x_q[%4d] hw=%4d python=%4d\n",
					       tc, i, hw, c->expected[i]);
			}
			x_q[i] = ref_x8[i];               // the reference chain continues from ref
		}
	} else {
		// ---- x_q case: the host writes x_q directly, pre_ffn is skipped ----
		mlp_gen_x(&layer, x_q, tc);
		for (int i = 0; i < MLP_K; ++i) k_xq8[i] = x_q[i];
	}
	mlp_pack_i8(k_xw, k_xq8, MLP_K);           // the same 1536 bytes, mlp_ctrl's view

	mlp_golden(&layer, x_q, r_g, r_u, g_h, g_ps, cov);
	for (int j = 0; j < MLP_N_DOWN; ++j) g_p32[j] = (int)g_ps[j];
	rms_ref_post_ffn(g_p32, MLP_LAYER_IDX, ref_y);

	// ---- the MLP: ctrl + MLP_NMV movers (SLR0) -> the three free-running
	// engines -> collector (SLR0).  In hardware these nine compute units run
	// concurrently over AXI4-Stream; in csim the streams are unbounded, so
	// running them in dependency order produces exactly the same data.
	mlp_ctrl(k_xw, k_rg, k_ru, tb_ctrl[0], tb_ctrl[1], tb_ctrl[2]);

	// Mover CU j owns HBM pseudo-channels [j*MLP_NPC_MV, +MLP_NPC_MV) and
	// engine lanes [j*MLP_WSTREAMS_MV, +MLP_WSTREAMS_MV).  This loop is the
	// software copy of the sp= / stream_connect= mapping in mlp_link.cfg -- if
	// the two ever disagree, csim passes and hardware returns wrong codes, so
	// keep them side by side.
	for (int j = 0; j < MLP_NMV; ++j) {
		const int p0 = j * MLP_NPC_MV;              // first channel of the block
		const int l0 = j * MLP_WSTREAMS_MV;         // the engine lane it drives
		mlp_mover(ch[p0 + 0], ch[p0 + 1], ch[p0 + 2], ch[p0 + 3],
		          ch[p0 + 4], ch[p0 + 5], ch[p0 + 6], ch[p0 + 7],
		          tb_w[0][l0], tb_w[1][l0], tb_w[2][l0]);
	}

	for (int s = 0; s < MLP_NSLR; ++s) {
#define TB_E(i) tb_w[s][i],
		mlp_engine(tb_ctrl[s], MLP_ELANES(TB_E) tb_ps[s]);
#undef TB_E
	}

	mlp_collect(k_p, tb_ps[0], tb_ps[1], tb_ps[2]);

	for (int j = 0; j < MLP_N_DOWN; ++j) {
		const long long hw = k_p[j].to_int();
		if (hw != g_ps[j] && r->p_mis++ < 5)
			printf("TB-Error: case %d p[%4d] hw=%8lld gold=%8lld\n", tc, j, hw, g_ps[j]);
	}

	// ---- post_ffn: p (PLRAM[1]) -> delta24 (PLRAM[1]) ----
	for (int j = 0; j < MLP_N_DOWN; ++j) k_mac[j] = k_p[j];
	post_feedforward_layernorm_hls(k_mac, MLP_LAYER_IDX, k_y);

	r->y_min = 1 << 30;  r->y_max = -(1 << 30);
	for (int j = 0; j < MLP_N_DOWN; ++j) {
		const int hw = k_y[j].to_int();
		if (hw < r->y_min) r->y_min = hw;
		if (hw > r->y_max) r->y_max = hw;
		if (hw != ref_y[j] && r->y_mis++ < 5)
			printf("TB-Error: case %d delta24[%4d] hw=%8d ref=%8d\n", tc, j, hw, ref_y[j]);
	}

	return r->x_mis_ref == 0 && r->x_mis_py == 0 && r->p_mis == 0 &&
	       r->y_mis == 0 && mlp_fq_ok(cov);
}

int main()
{
	char dirbuf[1024], pfnbuf[1024];
	const char *dir = mlp_find_layer_dir(dirbuf, sizeof dirbuf);

	printf("TB-Info: Gemma-4-E2B MLP layer %d  K=%d  F=%d  INT2 weights, decode stage\n",
	       MLP_LAYER_IDX, MLP_K, MLP_F);
	printf("TB-Info: chain pre_feedforward_layernorm -> MLP -> post_feedforward_layernorm\n");
	printf("TB-Info: %d macro tiles of %dx%d (%d per SLR), "
	       "%d HBM PCs x %d B, %dx%d MAC/cycle per SLR\n",
	       MLP_TILES_GU, MLP_DN, MLP_DN, MLP_TILES_SLR,
	       MLP_NPC, MLP_CH_BYTES, MLP_NLANE, MLP_KLANE);
	printf("TB-Info: MLP output = raw INT32 down_proj MAC p (post_ffn does the SRQ)\n");
	printf("TB-Info: G' table Q%d.%d (MLP_GLUT_FRAC = %d)\n",
	       16 - MLP_GLUT_FRAC, MLP_GLUT_FRAC, MLP_GLUT_FRAC);

	// ---- the weights do not depend on the test case: load them once ------
	printf("TB-Info: loading layer export from %s ... ", dir);
	fflush(stdout);
	if (mlp_load_layer(dir, img, &layer)) {
		printf("\nTB-Error: Test Failed (cannot load the layer export)\n");
		return 1;
	}
	printf("done\n");
	if (mlp_check_packing(img, &layer)) {
		printf("TB-Error: Test Failed (HBM packing contract)\n");
		return 1;
	}
	printf("TB-Info: packing contract self-check: ok\n");
	image_to_axi();

	// ---- the chain cases: real acc1 vectors of this layer ----------------
	if (MLP_NB_CHAIN > 0) {
		const char *pfn = rms_find_pfn_vectors(pfnbuf, sizeof pfnbuf);
		nb_chain = rms_load_pfn_cases(pfn, MLP_LAYER_IDX, MLP_NB_CHAIN, &chain);
		if (nb_chain <= 0) {
			printf("TB-Error: Test Failed (no layer-%d case in %s; "
			       "set MLP_PFN_VECTORS or build with -DMLP_NB_CHAIN=0)\n",
			       MLP_LAYER_IDX, pfn);
			return 1;
		}
		printf("TB-Info: %d chain case(s) of layer %d from %s\n", nb_chain, MLP_LAYER_IDX, pfn);
	}
	const int nb_cases = MLP_NB_TESTS + nb_chain;
	printf("TB-Info: %d x_q case(s) + %d chain case(s) "
	       "(-DMLP_NB_TESTS=n / -DMLP_NB_CHAIN=n to change)\n", MLP_NB_TESTS, nb_chain);

	// ---- requant multipliers: from the checkpoint scales, once ----------
	if (mlp_layer_requant(&layer, r_g, r_u)) {
		printf("TB-Error: Test Failed (a requant multiplier does not fit INT32)\n");
		return 1;
	}
	mlp_pack_i32(k_rg, r_g, MLP_F);
	mlp_pack_i32(k_ru, r_u, MLP_F);

	int nb_failed = 0;

	printf("TB-Info: ---------------------------------------------------------------------------------------------------\n");
	printf("TB-Info: case  name         x_mis(ref/py)  p_mis       p_min      p_max  h_sat  fq_h  y_mis   y_min   y_max  res\n");
	printf("TB-Info: ---------------------------------------------------------------------------------------------------\n");

	for (int tc = 0; tc < nb_cases; ++tc) {
		tb_res_t  r;
		mlp_cov_t cov;
		const bool ok = run_case(tc, &r, &cov);
		char xm[32];
		if (tc >= MLP_NB_TESTS) snprintf(xm, sizeof xm, "%d/%d", r.x_mis_ref, r.x_mis_py);
		else                    snprintf(xm, sizeof xm, "-");

		printf("TB-Info: %4d  %-12s %13s %6d %11lld %10lld %6d %5d %6d %7d %7d  %s\n",
		       tc, tb_case_name(tc), xm, r.p_mis, cov.p_min, cov.p_max,
		       cov.h_sat, cov.fq_h_mis, r.y_mis, r.y_min, r.y_max, ok ? "PASS" : "FAIL");

		if (!ok) ++nb_failed;
	}

	printf("TB-Info: ---------------------------------------------------------------------------------------------------\n");
	printf("TB-Info: per case: x_q %d INT8 (chain cases), p %d INT32, delta24 %d INT24 -- bit-exact\n",
	       MLP_K, MLP_N_DOWN, MLP_N_DOWN);

	if (nb_failed == 0) printf("TB-Info: Test Successful (%d/%d cases)\n", nb_cases, nb_cases);
	else                printf("TB-Error: Test Failed (%d/%d cases)\n", nb_failed, nb_cases);
	mlp_free_layer(&layer);
	free(chain);
	return nb_failed ? 1 : 0;
}
