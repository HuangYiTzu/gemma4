// tb_postnorm_srq.cpp — 任務 C：post-norm STEP0_MODE=1（SRQ）C-sim，對 golden_model/rmsnorm_srq_postnorm_golden.py 逐位元比對
// 向量由 gen_postnorm_srq_tb_vectors.py 產生（tb_data/postsrq_*_vectors.bin）。
// 用法：tb_postnorm_srq [PLE,ATTN,MLP]（預設 PLE）。只會測有連結進來的 top（-DTB_NO_ATTN / -DTB_NO_MLP 排除）。
// 另外：Step0 單元測試（讀 hls/qkv/tb_data/qkv_step0_unit.bin，任務 D 的正負 .5 tie 向量），
// 確認 rmsnorm_step0_srq_q 與任務 D 的 golden（= qkv_step0_srq）逐位元相同。
// 打包用（2026-11-11，mlp_norm_20261111）：由 hls/rmsnorm/tb_postnorm_srq.cpp 複製，只測 post_feedforward_layernorm（-DTB_NO_PLE -DTB_NO_ATTN）；Step0 單元向量改讀 tb_data/qkv_step0_unit.bin。
#include <cstdio>
#include <cstring>
#include <vector>
#include "rmsnorm_kernel.h"

static const char* KIND[] = {"rand", "rand_int32", "zero", "single", "mac_extreme", "real", "mac_theory_max"};

template <typename T>
static bool rd(FILE* f, T* p, size_t n) { return fread(p, sizeof(T), n, f) == n; }

typedef void (*top_fn)(const acc32_t[1536], int, delta24_t[1536]);

static int run_site(const char* site, top_fn top) {
    char path[96];
    snprintf(path, sizeof(path), "tb_data/postsrq_%s_vectors.bin", site);
    FILE* f = fopen(path, "rb");
    if (!f) { printf("[%s] cannot open %s\n", site, path); return 1; }
    int32_t ncase = 0;
    rd(f, &ncase, 1);
    std::vector<acc32_t> acc(1536);
    std::vector<delta24_t> out(1536);
    std::vector<int32_t> raw(1536), exp(1536);
    long n_el = 0, n_bad = 0;
    int fails = 0, kc[7] = {0}, kb[7] = {0}, maxy = 0;
    bool seen[35] = {false};
    for (int c = 0; c < ncase; c++) {
        int32_t hdr[2];
        if (!rd(f, hdr, 2)) { printf("[%s] truncated\n", site); return 1; }
        const int L = hdr[0], kind = hdr[1];
        rd(f, raw.data(), 1536);
        rd(f, exp.data(), 1536);
        for (int i = 0; i < 1536; i++) { acc[i] = raw[i]; out[i] = 0x5A5A5A; }
        top(acc.data(), L, out.data());
        int bad = 0;
        for (int i = 0; i < 1536; i++) {
            const int y = (int)out[i];
            if (y != exp[i]) {
                if (bad < 3) printf("[%s] case %d L%d %s i=%d hls=%d golden=%d\n", site, c, L, KIND[kind], i, y, exp[i]);
                bad++;
            }
            if (y > maxy) maxy = y;
            if (-y > maxy) maxy = -y;
        }
        n_el += 1536; n_bad += bad; kc[kind]++;
        if (bad) { fails++; kb[kind]++; }
        seen[L] = true;
    }
    fclose(f);
    int nl = 0;
    for (bool s : seen) nl += s;
    printf("[%s] %d cases, %d layers, %ld elements: %ld mismatch, %d failing cases, |y| max=%d (delta24 limit 8388607)\n",
           site, ncase, nl, n_el, n_bad, fails, maxy);
    for (int k = 0; k < 7; k++)
        if (kc[k]) printf("      %-15s %4d cases  %d fail\n", KIND[k], kc[k], kb[k]);
    return fails;
}

template <int MF>
static int step0_group(const std::vector<int32_t>& mac, const std::vector<int32_t>& m, const std::vector<int32_t>& q) {
    int bad = 0;
    for (size_t i = 0; i < mac.size(); i++)
        if ((int)rmsnorm_step0_srq_q<MF>((acc32_t)mac[i], m[i]) != q[i]) bad++;
    return bad;
}

static int run_step0_unit() {
    FILE* f = fopen("tb_data/qkv_step0_unit.bin", "rb");
    if (!f) { printf("[step0] cannot open tb_data/qkv_step0_unit.bin\n"); return 1; }
    int32_t ng = 0;
    rd(f, &ng, 1);
    int fails = 0;
    for (int g = 0; g < ng; g++) {
        int32_t hdr[2];
        rd(f, hdr, 2);
        std::vector<int32_t> mac(hdr[1]), m(hdr[1]), q(hdr[1]);
        rd(f, mac.data(), hdr[1]); rd(f, m.data(), hdr[1]); rd(f, q.data(), hdr[1]);
        int bad = hdr[1];
        if (hdr[0] == 34) bad = step0_group<34>(mac, m, q);
        if (hdr[0] == 36) bad = step0_group<36>(mac, m, q);
        printf("[step0 vs task-D golden] M_FRAC=%d: %d pairs (incl. 2000 exact .5 ties), %d mismatch\n", hdr[0], hdr[1], bad);
        fails += (bad != 0);
    }
    fclose(f);
    return fails;
}

int main(int argc, char** argv) {
    int fails = run_step0_unit();
    const char* sites = argc > 1 ? argv[1] : "MLP";
#ifndef TB_NO_PLE
    if (strstr(sites, "PLE")) fails += run_site("PLE", post_per_layer_input_norm_hls);
#endif
#ifndef TB_NO_ATTN
    if (strstr(sites, "ATTN")) fails += run_site("ATTN", post_attention_layernorm_hls);
#endif
#ifndef TB_NO_MLP
    if (strstr(sites, "MLP")) fails += run_site("MLP", post_feedforward_layernorm_hls);
#endif
    printf(fails ? "*** FAIL (%d)\n" : "*** PASS\n", fails);
    return fails ? 1 : 0;
}
