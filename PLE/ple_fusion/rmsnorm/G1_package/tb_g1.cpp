// =====================================================================
// tb_g1.cpp — G1 per_layer_projection_norm C-simulation testbench
// =====================================================================
// 基準：rmsnorm_standin（標準 float32 RMSNorm，generate_g1_testbench_vectors.py），容許誤差比對。
// 每個 token 記錄（35 個切片取最差）：
//   cos_sim、max_abs_diff、max 相對誤差（|y_ref| ≥ 1% 切片最大值的元素）—— 對 standin
//   max_abs_diff 對 float64（區分 kernel 誤差與 float32 基準本身的誤差）
// 另外直接呼叫各 stage，印出：
//   max|x_u| 與 clip 數（Step0 是否 clip）
//   inv_rms 相對誤差：Stage2 輸出 vs 1/sqrt(Σx_u²/256 + EPS_INT) 的 double 精確值
//
// 暫定通過條件（以後段 INT16 scale 2^-10 為準）：
//   無 NaN/Inf；y_ref 全0的切片輸出也必須全0；x_u 沒有 clip；max_abs_diff ≤ 2^-12（後段 LSB 的 1/4）。
//   cos_sim、相對誤差只記錄不判定：acc 接近0的合成切片（x 比全詞表最小切片 rms 小35倍以上）
//   x_u 只剩幾個 LSB，cos 會到 0.99998，但絕對誤差仍只有後段 LSB 的 1/20 以下。
//
// 編譯/執行：hls/build_csim.sh g1
// =====================================================================
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>

#include "rmsnorm_g1_kernel.h"

static const double ABS_MAX   = 1.0 / 4096;   // 2^-12
static const double COS_FLOOR = 1.0 / 1024;   // 2^-10：只統計 max|y_ref| ≥ 此值的切片的 cos

int main(int argc, char** argv)
{
    const char* path = argc > 1 ? argv[1] : "tb_data/g1_vectors.bin";
    FILE* f = fopen(path, "rb");
    if (!f) { printf("無法開啟 %s（先跑generate_g1_testbench_vectors.py）\n", path); return 2; }
    int32_t S = 0;
    if (fread(&S, 4, 1, f) != 1) return 2;

    const int N = RMSNORM_G1_N, D = RMSNORM_G1_D, L = RMSNORM_G1_NUM_LAYERS;
    std::vector<g1_acc_t> acc(N);
    std::vector<int32_t>  acc_raw(N);
    std::vector<float>    y_ref(N), y64(N), y(N);
    std::vector<g1_x_t>   xs1(N), xs3(N);
    g1_ms_t  ms[RMSNORM_G1_NUM_LAYERS];
    g1_rsq_t inv[RMSNORM_G1_NUM_LAYERS];
    const double pre_comp = 1.0 / (double)(1 << (RMSNORM_G1_MS_PRESHIFT / 2));

    int fail_tokens = 0;
    double w_cos = 1.0, w_abs = 0.0, w_rel = 0.0, w_abs64 = 0.0, w_inv = 0.0;
    long   w_xu = 0;
    printf("%-4s %-10s %-9s %-11s %-10s %-10s %-10s %-10s %-8s %-6s %s\n",
           "tok#", "tok_scale", "t_q", "min cos", "max|d|", "max rel", "|d| f64", "inv rel", "max|x_u|", "clip", "result");
    for (int s = 0; s < S; s++) {
        uint32_t tq = 0; float tok = 0.f;
        if (fread(&tq, 4, 1, f) != 1 || fread(&tok, 4, 1, f) != 1 ||
            fread(acc_raw.data(), 4, N, f) != (size_t)N ||
            fread(y_ref.data(), 4, N, f) != (size_t)N ||
            fread(y64.data(), 4, N, f) != (size_t)N) {
            printf("讀檔失敗（token %d）\n", s); return 2;
        }
        for (int i = 0; i < N; i++) acc[i] = acc_raw[i];
        const g1_tok_t tok_q = tq;

        per_layer_projection_norm_hls(acc.data(), tok_q, y.data());

        // ---- 逐 stage 診斷 ----
        g1_step0_dup(acc.data(), tok_q, xs1.data(), xs3.data());
        g1_stage1(xs1.data(), ms);
        g1_stage2(ms, inv);
        long xu_max = 0; int clip = 0;
        for (int i = 0; i < N; i++) {
            long v = xs1[i].to_long(), a = v < 0 ? -v : v;
            if (a > xu_max) xu_max = a;
            if (v == (1L << 23) - 1 || v == -(1L << 23)) clip++;
        }
        double inv_rel = 0;
        for (int l = 0; l < L; l++) {
            double ssq = 0;
            for (int d = 0; d < D; d++) { double v = xs1[l * D + d].to_double(); ssq += v * v; }
            double exact = 1.0 / std::sqrt(ssq / D + RMSNORM_G1_EPS_INT);
            double hw = inv[l].to_double() * pre_comp;
            inv_rel = std::fmax(inv_rel, std::fabs(hw - exact) / exact);
        }

        // ---- 輸出比對 ----
        bool ok = (clip == 0);
        double t_cos = 1.0, t_abs = 0.0, t_rel = 0.0, t_abs64 = 0.0;
        for (int l = 0; l < L; l++) {
            const float* yr = &y_ref[l * D];
            const float* yo = &y[l * D];
            double dot = 0, nr = 0, no = 0, absd = 0, rmax = 0;
            for (int d = 0; d < D; d++) {
                if (!std::isfinite(yo[d])) ok = false;
                dot += (double)yr[d] * yo[d];
                nr  += (double)yr[d] * yr[d];
                no  += (double)yo[d] * yo[d];
                absd = std::fmax(absd, std::fabs((double)yo[d] - yr[d]));
                rmax = std::fmax(rmax, std::fabs((double)yr[d]));
                t_abs64 = std::fmax(t_abs64, std::fabs((double)yo[d] - y64[l * D + d]));
            }
            if (rmax == 0.0) {
                if (no != 0.0) ok = false;
                continue;
            }
            for (int d = 0; d < D; d++)
                if (std::fabs(yr[d]) >= 0.01 * rmax)
                    t_rel = std::fmax(t_rel, std::fabs((double)yo[d] - yr[d]) / std::fabs(yr[d]));
            double cs = (no > 0) ? dot / std::sqrt(nr * no) : 0.0;
            if (absd > ABS_MAX) ok = false;
            if (rmax >= COS_FLOOR) t_cos = std::fmin(t_cos, cs);
            t_abs = std::fmax(t_abs, absd);
        }
        printf("%-4d %-10.5g %-9u %-11.8f %-10.3g %-10.3g %-10.3g %-10.3g %-8ld %-6d %s\n",
               s, tok, tq, t_cos, t_abs, t_rel, t_abs64, inv_rel, xu_max, clip, ok ? "PASS" : "FAIL");
        if (!ok) fail_tokens++;
        w_cos = std::fmin(w_cos, t_cos);   w_abs = std::fmax(w_abs, t_abs);
        w_rel = std::fmax(w_rel, t_rel);   w_abs64 = std::fmax(w_abs64, t_abs64);
        w_inv = std::fmax(w_inv, inv_rel); if (xu_max > w_xu) w_xu = xu_max;
    }
    fclose(f);
    printf("\n[G1] %d/%d tokens PASS（基準 rmsnorm_standin float32）\n", S - fail_tokens, S);
    printf("     最差 cos_sim=%.8f、max_abs_diff=%.3g、max 相對誤差=%.3g；對 float64 max_abs_diff=%.3g\n",
           w_cos, w_abs, w_rel, w_abs64);
    printf("     inv_rms 最大相對誤差=%.3g；max|x_u|=%ld（clip 門檻 %d）\n", w_inv, w_xu, (1 << 23) - 1);
    printf(fail_tokens ? "有FAIL。\n" : "全部測試PASS。\n");
    return fail_tokens ? 1 : 0;
}
