// tb_pre_ffn.cpp — pre_feedforward_layernorm_hls（方案 Q）C-sim，對整數 golden（golden_model/rmsnorm_pre_ffn_golden.py）逐位元比對
// 向量：gen_pre_ffn_tb_vectors.py → tb_data/pfn_vectors.bin（35 層，rand / outlier / extreme / real）
//       tb_data/pfn_requant_unit.bin（requant 單元測試，含所有 .5 tie；half-up 突變靠它抓）
// extreme 內含支援界限兩側（全 65,535 在界內、全 65,536 剛好超出）與全 ±2^25：超出時 mean_sq 飽和，HLS 必須與 golden 相同。
#include <cstdio>
#include <vector>
#include "rmsnorm_pre_ffn_kernel.h"

extern "C" void pre_feedforward_layernorm_hls(const pfn_acc1_t acc1_in[PFN_D], int layer_idx, pfn_act8_t y_out[PFN_D]);

static const char* KIND[] = {"rand", "outlier", "extreme", "real"};

static long run_requant_unit() {
    FILE* f = fopen("tb_data/pfn_requant_unit.bin", "rb");
    if (!f) { printf("[requant] cannot open tb_data/pfn_requant_unit.bin\n"); return 1; }
    int32_t n = 0;
    if (fread(&n, 4, 1, f) != 1) return 1;
    long bad = 0;
    for (int i = 0; i < n; i++) {
        int64_t p; int32_t sq[2];
        if (fread(&p, 8, 1, f) != 1 || fread(sq, 4, 2, f) != 2) { printf("[requant] truncated\n"); return 1; }
        const int got = (int)pfn_requant((pfn_p_t)p, sq[0]);
        if (got != sq[1]) {
            if (bad < 3) printf("[requant] p=%lld shift=%d hls=%d golden=%d\n", (long long)p, sq[0], got, sq[1]);
            bad++;
        }
    }
    fclose(f);
    printf("[requant] %d pairs (with .5 ties): %ld mismatch\n", n, bad);
    return bad;
}

int main(int argc, char** argv) {
    const long unit_bad = run_requant_unit();
    const char* path = argc > 1 ? argv[1] : "tb_data/pfn_vectors.bin";
    FILE* f = fopen(path, "rb");
    if (!f) { printf("cannot open %s\n", path); return 1; }
    int32_t ncase = 0;
    if (fread(&ncase, 4, 1, f) != 1) return 1;
    std::vector<int32_t> xr(PFN_D);
    std::vector<int8_t> ex(PFN_D);
    std::vector<pfn_acc1_t> x(PFN_D);
    std::vector<pfn_act8_t> y(PFN_D);
    long n_el = 0, n_bad = 0, n_lo = 0, n_hi = 0;
    int kc[4] = {0}, kb[4] = {0}, n_sat = 0, n_sat_bad = 0;
    bool seen[PFN_NUM_LAYERS] = {false};
    for (int c = 0; c < ncase; c++) {
        int32_t h[3];
        if (fread(h, 4, 3, f) != 3 || fread(xr.data(), 4, PFN_D, f) != (size_t)PFN_D ||
            fread(ex.data(), 1, PFN_D, f) != (size_t)PFN_D) { printf("truncated\n"); return 1; }
        for (int i = 0; i < PFN_D; i++) { x[i] = xr[i]; y[i] = (pfn_act8_t)0x5A; }
        pre_feedforward_layernorm_hls(x.data(), h[0], y.data());
        int bad = 0;
        for (int i = 0; i < PFN_D; i++) {
            n_lo += (ex[i] == -128); n_hi += (ex[i] == 127);
            if ((int)y[i] != (int)ex[i]) {
                if (bad < 3) printf("case %d L%d %s i=%d x=%d hls=%d golden=%d\n", c, h[0], KIND[h[1]], i, xr[i],
                                    (int)y[i], (int)ex[i]);
                bad++;
            }
        }
        n_el += PFN_D; n_bad += bad; kc[h[1]]++; kb[h[1]] += (bad != 0); seen[h[0]] = true;
        n_sat += h[2]; n_sat_bad += h[2] && bad;
    }
    fclose(f);
    int nl = 0;
    for (int L = 0; L < PFN_NUM_LAYERS; L++) nl += seen[L];
    printf("[pre_ffn] %d cases, %d layers, %ld elements: %ld mismatch（golden 的 -128 %ld 個、+127 %ld 個）\n",
           ncase, nl, n_el, n_bad, n_lo, n_hi);
    for (int k = 0; k < 4; k++)
        if (kc[k]) printf("      %-8s %5d cases  %d fail\n", KIND[k], kc[k], kb[k]);
    printf("      超出支援範圍（mean_sq 飽和）%d cases  %d fail\n", n_sat, n_sat_bad);
    n_bad += unit_bad;
    printf(n_bad ? "*** FAIL (%ld)\n" : "*** PASS\n", n_bad);
    return n_bad ? 1 : 0;
}
