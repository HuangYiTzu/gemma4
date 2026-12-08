// ple_lut.cpp -- 對應 ple_lut_golden.py 的 decode_offset_binary(…,4) + ple_lut_lookup()
#include "ple_lut.h"

#include <cstdio>
#include <cstdlib>

static long file_size(FILE *f) {
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    return n;
}

int ple_table_load(PleTable *t, const char *qpath, const char *spath) {
    t->quantized = nullptr; t->scale = nullptr; t->vocab_size = 0;

    FILE *fq = fopen(qpath, "rb");
    if (!fq) { fprintf(stderr, "HOST-Error: cannot open %s\n", qpath); return -1; }
    long nq = file_size(fq);
    if (nq <= 0 || nq % PLE_BPC != 0) {
        fprintf(stderr, "HOST-Error: %s size %ld is not a multiple of %d\n", qpath, nq, PLE_BPC);
        fclose(fq); return -2;
    }
    size_t vocab = (size_t)nq / PLE_BPC;

    FILE *fs = fopen(spath, "rb");
    if (!fs) { fprintf(stderr, "HOST-Error: cannot open %s\n", spath); fclose(fq); return -3; }
    long ns = file_size(fs);
    if ((size_t)ns != vocab * PLE_NUM_LAYERS * sizeof(float)) {
        fprintf(stderr, "HOST-Error: %s size %ld != vocab(%zu) * %d * 4\n", spath, ns, vocab, PLE_NUM_LAYERS);
        fclose(fq); fclose(fs); return -4;
    }

    t->quantized = (uint8_t *)malloc((size_t)nq);
    t->scale = (float *)malloc((size_t)ns);
    if (!t->quantized || !t->scale) {
        fprintf(stderr, "HOST-Error: out of memory\n");
        fclose(fq); fclose(fs); ple_table_free(t); return -5;
    }
    size_t rq = fread(t->quantized, 1, (size_t)nq, fq);
    size_t rs = fread(t->scale, 1, (size_t)ns, fs);
    fclose(fq); fclose(fs);
    if (rq != (size_t)nq || rs != (size_t)ns) {
        fprintf(stderr, "HOST-Error: short read\n");
        ple_table_free(t); return -6;
    }
    t->vocab_size = vocab;
    return 0;
}

void ple_table_free(PleTable *t) {
    free(t->quantized); free(t->scale);
    t->quantized = nullptr; t->scale = nullptr; t->vocab_size = 0;
}

// offset-binary 4-bit 解碼:value = code - 8,同一 byte 低 nibble 是前一個元素。
// (跟主 embedding 的 2-bit 版本同一個規則,不是 two's-complement)
int ple_lookup_float(const PleTable *t, int token_id, float *out) {
    if (token_id < 0 || (size_t)token_id >= t->vocab_size) return -1;
    const uint8_t *row = t->quantized + (size_t)token_id * PLE_BPC;
    const float *sc = t->scale + (size_t)token_id * PLE_NUM_LAYERS;

    for (int byte_idx = 0; byte_idx < PLE_BPC; byte_idx++) {
        const uint8_t packed = row[byte_idx];
        for (int lane = 0; lane < 2; lane++) {
            const int d = byte_idx * 2 + lane;          // 0..8959
            const int layer = d / PLE_DIM;
            const int code = ((packed >> (lane * 4)) & 0xF) - 8;
            // 與真實模型相同的 float32 運算順序:(code * scale) * 16
            // 16 是 2 的冪次,第二次乘法不引入額外捨入。
            out[d] = ((float)code * sc[layer]) * PLE_SQRT_DIM;
        }
    }
    return 0;
}
