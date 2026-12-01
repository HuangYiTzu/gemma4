/*******************************************************************************
** rms_ref.h -- CPU reference of the two RMSNorm kernels around the MLP, and
**              the reader for the package's real acc1 test vectors.
**
** REFERENCE MODEL ("method A").  The RMSNorm team's golden model is Python
** (mlp_norm_20261111/golden_model).  Instead of porting it, the reference
** here IS their HLS C++ top functions, compiled for the CPU:
**     rms_ref_pre_ffn  -> pre_feedforward_layernorm_hls
**     rms_ref_post_ffn -> post_feedforward_layernorm_hls
** Their package proves those functions bit-exact against the Python golden
** (C-sim: 3,080 + 2,695 cases, 0 mismatch; re-run on ic13 2026-11-24).  So
** the chain
**     acc1 -> rms_ref_pre_ffn -> x_q -> mlp_golden -> p -> rms_ref_post_ffn
** is a bit-exact model of the whole integrated datapath, and every hardware
** output (x_q, p, delta24) is compared against it EXACTLY.  The pre_ffn
** output is additionally compared against the Python golden's own expected
** codes stored in pfn_vectors.bin, which is independent of the C++ code.
**
** Plain C++ interface (int / signed char arrays): host.cpp includes this with
** MLP_HOST_ONLY, i.e. without the HLS headers.  rms_ref.cpp itself, and the
** two package .cpp files it calls, need the HLS include directory.
*******************************************************************************/

#ifndef RMS_REF_H
#define RMS_REF_H

#define RMS_D          1536
#define RMS_NUM_LAYERS 35

// acc1[1536] (INT26 @ F=7 in int) -> x_q[1536] INT8 code at gate_proj s_in
void rms_ref_pre_ffn(const int *acc1, int layer, signed char *x_q);

// mac[1536] (raw INT32 down_proj MAC) -> delta24[1536] (INT24 @ F=7 in int)
void rms_ref_post_ffn(const int *mac, int layer, int *delta24);

// post_ffn's y_out is ap_int<24> in a 4-byte slot of which the hardware only
// writes the low 3 bytes; this is how an int32 view of it must be read.
static inline int rms_sext24(int raw)
{
	return (int)((unsigned)raw << 8) >> 8;
}

// ---------------------------------------------------------------------------
// pfn_vectors.bin of the package (pre_ffn/tb_data), little endian:
//     int32 n_case, then per case
//     int32 layer, int32 kind (0 rand, 1 outlier, 2 extreme, 3 real),
//     int32 saturated, int32 x[1536] (acc1), int8 expected[1536] (Python
//     golden pre_ffn output)
// ---------------------------------------------------------------------------
typedef struct {
	int         index;              // position in the file
	int         layer, kind, saturated;
	int         x[RMS_D];           // acc1 @ F=7
	signed char expected[RMS_D];    // Python golden INT8 code
} rms_pfn_case_t;

const char *rms_pfn_kind_name(int kind);

// Locate pfn_vectors.bin: $MLP_PFN_VECTORS, then
// mlp_norm_20261111/pre_ffn/tb_data/pfn_vectors.bin relative to the cwd and up
// to six parent levels (csim runs deep inside the HLS project).
const char *rms_find_pfn_vectors(char *out, int n);

// Load the cases of ONE layer, picking at most max_cases of them (max_cases
// <= 0 or >= the layer's count: all).  When it has to pick, it goes round
// robin over the kinds real, extreme, rand, outlier, so a small selection
// still contains every kind.  Returns the number loaded (cases malloc'ed into
// *out, free() it), or -1 on a read error.
int rms_load_pfn_cases(const char *path, int layer, int max_cases,
                       rms_pfn_case_t **out);

#endif // RMS_REF_H
