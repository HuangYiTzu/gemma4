/*******************************************************************************
** rms_ref.cpp -- see rms_ref.h.  CPU reference of the RMSNorm kernels (the
**                package's own HLS C++ functions) + the pfn_vectors.bin reader.
**
** Build: needs the Vitis HLS include directory (ap_int.h) and must be linked
** with pre_feedforward_layernorm_hls.cpp and post_feedforward_layernorm_hls.cpp
** -- the SAME files v++ compiles into the two kernels.
*******************************************************************************/

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "kernel.h"          // HLS view: declares the two RMSNorm top functions
#include "rms_ref.h"

typedef char rms_ref_width_assert[(RMS_D == MLP_RMS_D) ? 1 : -1];

void rms_ref_pre_ffn(const int *acc1, int layer, signed char *x_q)
{
	static ap_int<26> in[RMS_D];
	static ap_int<8>  out[RMS_D];
	for (int i = 0; i < RMS_D; ++i) in[i] = acc1[i];
	pre_feedforward_layernorm_hls(in, layer, out);
	for (int i = 0; i < RMS_D; ++i) x_q[i] = (signed char)out[i].to_int();
}

void rms_ref_post_ffn(const int *mac, int layer, int *delta24)
{
	static ap_int<32> in[RMS_D];
	static ap_int<24> out[RMS_D];
	for (int i = 0; i < RMS_D; ++i) in[i] = mac[i];
	post_feedforward_layernorm_hls(in, layer, out);
	for (int i = 0; i < RMS_D; ++i) delta24[i] = out[i].to_int();
}

const char *rms_pfn_kind_name(int kind)
{
	switch (kind) {
	case 0:  return "rms_rand";
	case 1:  return "rms_outlier";
	case 2:  return "rms_extreme";
	case 3:  return "rms_real";
	default: return "rms_?";
	}
}

static bool rms_file_ok(const char *p)
{
	FILE *f = fopen(p, "rb");
	if (!f) return false;
	fclose(f);
	return true;
}

const char *rms_find_pfn_vectors(char *out, int n)
{
	const char *env = getenv("MLP_PFN_VECTORS");
	if (env && rms_file_ok(env)) { snprintf(out, n, "%s", env); return out; }
	char rel[256] = "";
	for (int up = 0; up <= 6; ++up) {
		snprintf(out, n, "%smlp_norm_20261111/pre_ffn/tb_data/pfn_vectors.bin", rel);
		if (rms_file_ok(out)) return out;
		strncat(rel, "../", sizeof rel - strlen(rel) - 1);
	}
	snprintf(out, n, "mlp_norm_20261111/pre_ffn/tb_data/pfn_vectors.bin");
	return out;                                  // caller reports the failure
}

int rms_load_pfn_cases(const char *path, int layer, int max_cases,
                       rms_pfn_case_t **out)
{
	*out = 0;
	FILE *f = fopen(path, "rb");
	if (!f) { printf("RMS-Error: cannot open %s\n", path); return -1; }

	int n_case = 0;
	if (fread(&n_case, 4, 1, f) != 1 || n_case <= 0) {
		printf("RMS-Error: %s: bad header\n", path);
		fclose(f);
		return -1;
	}

	// pass 1: every case of this layer
	rms_pfn_case_t *all = (rms_pfn_case_t *)malloc(sizeof(rms_pfn_case_t) * (size_t)n_case);
	if (!all) { fclose(f); return -1; }
	int n_layer = 0;
	for (int c = 0; c < n_case; ++c) {
		int hdr[3];
		rms_pfn_case_t *t = &all[n_layer];
		if (fread(hdr, 4, 3, f) != 3 ||
		    fread(t->x, 4, RMS_D, f) != (size_t)RMS_D ||
		    fread(t->expected, 1, RMS_D, f) != (size_t)RMS_D) {
			printf("RMS-Error: %s: short read in case %d\n", path, c);
			free(all);
			fclose(f);
			return -1;
		}
		if (hdr[0] != layer) continue;
		t->index = c;  t->layer = hdr[0];  t->kind = hdr[1];  t->saturated = hdr[2];
		++n_layer;
	}
	fclose(f);

	// pass 2: pick (round robin over the kinds when the layer has more)
	const int n_pick = (max_cases <= 0 || max_cases >= n_layer) ? n_layer : max_cases;
	rms_pfn_case_t *sel = (rms_pfn_case_t *)malloc(sizeof(rms_pfn_case_t) * (size_t)(n_pick ? n_pick : 1));
	if (!sel) { free(all); return -1; }
	if (n_pick == n_layer) {
		memcpy(sel, all, sizeof(rms_pfn_case_t) * (size_t)n_layer);
	} else {
		static const int order[4] = { 3, 2, 0, 1 };     // real, extreme, rand, outlier
		int next[4] = { 0, 0, 0, 0 };                    // scan position per kind
		int got = 0;
		while (got < n_pick) {
			bool any = false;
			for (int o = 0; o < 4 && got < n_pick; ++o) {
				int &i = next[o];
				while (i < n_layer && all[i].kind != order[o]) ++i;
				if (i < n_layer) { sel[got++] = all[i++]; any = true; }
			}
			if (!any) break;
		}
	}
	free(all);
	*out = sel;
	return n_pick;
}
