// 2026-11-28 符號擴展修正：addA tap_out / #8 y_out 的 port 改為 ap_int<32>（符號擴展的 int32）。
// 注意：記憶體高位符號擴展只能在 hw_emu（或上板）以 Host 讀回 int32 檢查；C-sim / sw_emu 的 ap_int 陣列
//       不經過 m_axi，看不到 RTL 寫出的高位，本 tb 無法偵測此問題。
// =====================================================================
// tb_addA_hasmlp.cpp — 任務 K 步驟 B3：residual_addA 的 has_mlp 測試（對 residual_fmt golden 逐位元）
// =====================================================================
// 每筆 case（tb_data/addA_hasmlp_vectors.bin，gen_addA_hasmlp_vectors.py 產生）：
//   H0  第一次呼叫 has_mlp=0（mlp 給非零垃圾值）：tap_out == golden acc1 = r_in + attn
//   H1  第二次呼叫 has_mlp=1：tap_out == golden 一次三輸入 acc2，且 == acc1 + mlp（兩次呼叫串接）
//   HB  B(acc2, ple) == golden r_out
// 編譯：hls/build_csim.sh residual_hasmlp
//   突變：-DRESIDUAL_MUT_IGNORE_HAS_MLP、-DRESIDUAL_MUT_CLAMP_ACC1 必須 FAIL
// =====================================================================
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include "residual_kernel.h"

static const int D = RESIDUAL_HIDDEN;
static const char* CAT[] = {"RAND", "BOUND", "REAL"};

int main(int argc, char** argv)
{
    const char* path = argc > 1 ? argv[1] : "tb_data/addA_hasmlp_vectors.bin";
    FILE* f = fopen(path, "rb");
    if (!f) { printf("無法開啟 %s（先跑 gen_addA_hasmlp_vectors.py）\n", path); return 2; }
    char magic[8];
    int32_t n;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "ADDAHM01", 8) != 0 || fread(&n, 4, 1, f) != 1) {
        printf("格式錯誤\n"); return 2;
    }
    std::vector<int16_t> rb(D), yb(D);
    std::vector<int32_t> ab(D), mb(D), pb(D), e1(D), e2(D);
    static hid16_t r[D], y[D];
    static delta24_t a[D], m[D], p[D], z[D];
    static tap32_t t1[D], t2[D];   // addA tap_out port = ap_int<32>
    static acc2_t t2n[D];          // addB 的 acc2 port 仍為 acc2_t（讀低 26 bit）
    for (int i = 0; i < D; ++i) z[i] = 0;
    long tot[3] = {0}, ok0[3] = {0}, ok1[3] = {0}, okb[3] = {0};
    long el0 = 0, el1 = 0, elc = 0, elb = 0;
    long long amin = 0, amax = 0;
    int shown = 0;
    for (int c = 0; c < n; ++c) {
        int32_t h[3];
        if (fread(h, 4, 3, f) != 3 || fread(rb.data(), 2, D, f) != (size_t)D || fread(ab.data(), 4, D, f) != (size_t)D ||
            fread(mb.data(), 4, D, f) != (size_t)D || fread(pb.data(), 4, D, f) != (size_t)D ||
            fread(e1.data(), 4, D, f) != (size_t)D || fread(e2.data(), 4, D, f) != (size_t)D ||
            fread(yb.data(), 2, D, f) != (size_t)D) {
            printf("讀取 case %d 失敗\n", c); return 2;
        }
        int cat = h[0], L = h[1], has_ple = h[2];
        for (int i = 0; i < D; ++i) { r[i] = rb[i]; a[i] = ab[i]; m[i] = mb[i]; p[i] = pb[i]; }
        residual_addA(r, a, m, 0, t1);                     // 第一次：acc1
        residual_addA(r, a, m, 1, t2);                     // 第二次：acc2
        for (int i = 0; i < D; ++i) t2n[i] = (acc2_t)t2[i];
        residual_addB(t2n, has_ple ? p : z, L, y);
        int n0 = 0, n1 = 0, nc = 0, nb = 0;
        for (int i = 0; i < D; ++i) {
            long long v1 = t1[i].to_int64(), v2 = t2[i].to_int64();
            if (v1 < amin) amin = v1;
            if (v1 > amax) amax = v1;
            n0 += v1 != e1[i];
            n1 += v2 != e2[i];
            nc += v2 != v1 + mb[i];
            nb += y[i].to_int() != yb[i];
            if ((v1 != e1[i] || v2 != e2[i] || y[i].to_int() != yb[i]) && shown < 10) {
                printf("  FAIL %s case=%d L=%d i=%d: acc1 exp=%d got=%lld, acc2 exp=%d got=%lld, y exp=%d got=%d\n",
                       CAT[cat], c, L, i, e1[i], v1, e2[i], v2, yb[i], y[i].to_int());
                ++shown;
            }
        }
        tot[cat]++;
        ok0[cat] += n0 == 0;
        ok1[cat] += n1 == 0 && nc == 0;
        okb[cat] += nb == 0;
        el0 += n0; el1 += n1; elc += nc; elb += nb;
    }
    fclose(f);
    long s0 = 0, s1 = 0, sb = 0, st = 0;
    printf("\n%-6s %12s %16s %10s\n", "cat", "H0 acc1", "H1 acc2(2-call)", "HB r_out");
    for (int k = 0; k < 3; ++k) {
        printf("%-6s %5ld/%-6ld %7ld/%-8ld %4ld/%-5ld\n", CAT[k], ok0[k], tot[k], ok1[k], tot[k], okb[k], tot[k]);
        s0 += ok0[k]; s1 += ok1[k]; sb += okb[k]; st += tot[k];
    }
    printf("H0 has_mlp=0 tap == r_in + attn          : %ld/%ld case（elem mismatch %ld），acc1 範圍 [%lld, %lld]\n",
           s0, st, el0, amin, amax);
    printf("H1 has_mlp=1 tap == 一次三輸入 == acc1+mlp : %ld/%ld case（elem mismatch %ld / %ld）\n", s1, st, el1, elc);
    printf("HB B(acc2) == golden                     : %ld/%ld case（elem mismatch %ld）\n", sb, st, elb);
    bool ok = s0 == st && s1 == st && sb == st && st > 0;
    printf("-> %s\n", ok ? "ALL PASS (bit-exact)" : "FAIL");
    return ok ? 0 : 1;
}
