// =====================================================================
// tb_chain.cpp — PLE 融合模組串接 C-sim：前段 → G1（同學，原封不動）→ 後段
// =====================================================================
// 用法：tb_chain <ple_fusion 資料夾>（預設 ".."）
// 每個 token：
//   (a) 碼 → ple_proj_top → acc            vs bdry/proj_acc_int32.bin        逐值相同
//   (b) acc, tok_q → per_layer_projection_norm_hls → y_g1
//                                           vs 標準 float32 RMSNorm（替身）    絕對誤差 ≤ 2^-12（G1 的通過條件）
//   (c) y_g1 + PLE → ple_add_top → INT16    vs golden INT16（替身算的）        |diff| ≤ 1 LSB，並統計逐值相同比例
// 測資：bdry/（5 個邊界 token）、chain_data/（gen_chain_vectors.py 產生）
// 對應 D1/D6：三個 kernel 之間的 HBM buffer 在這裡就是 acc[8960]（int32）與 y_g1[8960]（float32），順序 [layer][dim]。
// =====================================================================
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include "ple_proj.h"
#include "proj_tb_weights.h"
#include "rmsnorm_g1_kernel.h"   // 同學的 G1：per_layer_projection_norm_hls 的宣告與型別
#include "ple_add.h"

static std::string g_dir = "..";

template <typename T>
static bool read_vec(const std::string &rel, std::vector<T> &v, size_t count)
{
    std::string path = g_dir + "/" + rel;
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) { printf("[ERR] 打不開 %s\n", path.c_str()); return false; }
    v.resize(count);
    size_t n = fread(v.data(), sizeof(T), count, f);
    fclose(f);
    if (n != count) { printf("[ERR] %s 只讀到 %zu / %zu 個\n", path.c_str(), n, count); return false; }
    return true;
}

int main(int argc, char **argv)
{
    if (argc > 1) g_dir = argv[1];
    printf("=== PLE 融合模組串接 C-sim（前段 → G1 → 後段，NPC=%d）　資料夾：%s ===\n", PROJ_NPC, g_dir.c_str());
    const int S = 5;
    const double G1_TOL = 1.0 / 4096.0;   // 2^-12，G1 說明書的通過條件

    // ---- 權重：邏輯陣列依 NPC 打包（NPC=32 時與 Python 打包檔比對）----
    std::vector<std::vector<proj_wword_t>> pc;
    {
        std::vector<int8_t> W((size_t)PROJ_N * PROJ_K);
        if (!proj_tb_read_exact(g_dir + "/plmp_bin_output/plmp_weight_int8_logical.bin", W.data(), W.size())) return 2;
        proj_tb_repack(W, pc);
        if (PROJ_NPC == 32 && proj_tb_compare_pc_files(g_dir, pc) != 0) { printf("[ERR] PC 檔與打包規則不一致\n"); return 2; }
    }

    // ---- 測資 ----
    std::vector<int8_t> codes; std::vector<int32_t> acc_gold, ids; std::vector<uint32_t> tokq;
    std::vector<float> ple, norm_ref; std::vector<int16_t> out_gold;
    if (!read_vec("bdry/codes_int8.bin", codes, (size_t)S * PROJ_K)) return 2;
    if (!read_vec("bdry/proj_acc_int32.bin", acc_gold, (size_t)S * PROJ_N)) return 2;
    if (!read_vec("bdry/tok_q_u32.bin", tokq, S)) return 2;
    if (!read_vec("bdry/token_ids_i32.bin", ids, S)) return 2;
    if (!read_vec("chain_data/ple_f32.bin", ple, (size_t)S * PROJ_N)) return 2;
    if (!read_vec("chain_data/norm_standin_f32.bin", norm_ref, (size_t)S * PROJ_N)) return 2;
    if (!read_vec("chain_data/out_golden_i16.bin", out_gold, (size_t)S * PROJ_N)) return 2;

    int fails = 0;
    long tot_exact = 0, tot_n = 0;
    std::vector<float> all_y((size_t)S * PROJ_N);       // 給 sw_emu 逐值比對用
    std::vector<int16_t> all_out((size_t)S * PROJ_N);
    printf("%-8s | %-14s | %-26s | %-34s\n", "token", "(a) acc", "(b) G1 vs 替身 max|err|", "(c) INT16 逐值相同 / 最大差");
    for (int s = 0; s < S; s++) {
        static proj_code_in_t cin[PROJ_CODES_IN_LEN];
        static proj_out_t acc[PROJ_N];
        static float y_g1[PROJ_N];
        static add_out_t out[PROJ_N];
        const int8_t *c = &codes[(size_t)s * PROJ_K];
        for (int k = 0; k < PROJ_K; k++) cin[k] = c[k];
        // (a) 前段
#define CHAIN_PC_ARG(i) pc[i].data(),
        ple_proj_top(cin, PROJ_FOR_EACH_PC(CHAIN_PC_ARG) acc);
        int bad_acc = 0;
        for (int n = 0; n < PROJ_N; n++)
            if (acc[n].to_int() != acc_gold[(size_t)s * PROJ_N + n]) bad_acc++;

        // (b) G1（同學的 top，原封不動）
        per_layer_projection_norm_hls(acc, (g1_tok_t)tokq[s], y_g1);
        double g1_err = 0;
        bool g1_nan = false;
        for (int n = 0; n < PROJ_N; n++) {
            if (std::isnan(y_g1[n])) g1_nan = true;
            double e = std::fabs((double)y_g1[n] - (double)norm_ref[(size_t)s * PROJ_N + n]);
            if (e > g1_err) g1_err = e;
        }

        // (c) 後段
        ple_add_top(y_g1, &ple[(size_t)s * PROJ_N], out);
        int exact = 0, maxd = 0;
        for (int n = 0; n < PROJ_N; n++) {
            int d = std::abs(out[n].to_int() - (int)out_gold[(size_t)s * PROJ_N + n]);
            if (d == 0) exact++;
            if (d > maxd) maxd = d;
        }
        tot_exact += exact; tot_n += PROJ_N;
        for (int n = 0; n < PROJ_N; n++) {
            all_y[(size_t)s * PROJ_N + n]   = y_g1[n];
            all_out[(size_t)s * PROJ_N + n] = (int16_t)out[n].to_int();
        }

        bool ok = bad_acc == 0 && !g1_nan && g1_err <= G1_TOL && maxd <= 1;
        if (!ok) fails++;
        printf("%-8d | %-14s | %10.3e %-15s | %5d/%d (%6.2f%%)  最大 %d LSB  %s\n",
               ids[s], bad_acc ? "FAIL" : "逐值相同", g1_err,
               g1_nan ? "NaN!" : (g1_err <= G1_TOL ? "≤ 2^-12 OK" : "超過 2^-12"),
               exact, PROJ_N, 100.0 * exact / PROJ_N, maxd, ok ? "PASS" : "FAIL");
    }
    printf("INT16 總計：逐值相同 %ld / %ld（%.3f%%），其餘差 1 LSB（G1 rsqrt 近似造成，容許）\n",
           tot_exact, tot_n, 100.0 * tot_exact / tot_n);
    // C-sim 的 G1 輸出與最終 INT16 存檔：sw_emu 跑同一份 C 程式碼，Host 會和這兩個檔逐值比對
    {
        std::string py = g_dir + "/chain_data/csim_y_g1_f32.bin", po = g_dir + "/chain_data/csim_out_i16.bin";
        FILE *fy = fopen(py.c_str(), "wb"), *fo = fopen(po.c_str(), "wb");
        if (fy && fo) {
            fwrite(all_y.data(), sizeof(float), all_y.size(), fy);
            fwrite(all_out.data(), sizeof(int16_t), all_out.size(), fo);
            printf("已寫出 chain_data/csim_y_g1_f32.bin、csim_out_i16.bin（給 sw_emu 比對）\n");
        }
        if (fy) fclose(fy);
        if (fo) fclose(fo);
    }
    printf("=== %s（%d / %d token 通過）===\n", fails == 0 ? "全部 PASS" : "有 FAIL", S - fails, S);
    return fails == 0 ? 0 : 1;
}
