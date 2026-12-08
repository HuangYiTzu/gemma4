// =====================================================================
// tb_layer15_pli.cpp — 第 15 層串接測試的 pli：前段 → G1（同學，原封不動）→ 後段 的 C-sim
// =====================================================================
// 和 chain/tb_chain.cpp 同樣的呼叫方式（那個檔固定讀 bdry/ 的 5 個 token，不改它），
// 只是資料夾改成 layer15/data/、token 數 4。這條 C 路徑和 hw_emu / 上板的 out_b 逐位元相同（§14~§17 驗過），
// 所以它的輸出就是板上 ple_inject_hls 會讀到的 pli。
// 用法：tb_layer15_pli <ple_fusion 資料夾> <layer15/data 資料夾>
// 檢查：(a) acc 和 Python 前段 golden 逐值相同 (b) G1 vs 替身 ≤ 2^-12 (c) INT16 vs 替身版 ≤ 1 LSB
// 輸出：<data>/pli_csim_i16.bin  int16 [4][8960]（[token][layer*256+dim]）
// =====================================================================
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include "ple_proj.h"
#include "proj_tb_weights.h"
#include "rmsnorm_g1_kernel.h"
#include "ple_add.h"

static std::string g_dat;

template <typename T>
static bool read_vec(const std::string &name, std::vector<T> &v, size_t count)
{
    std::string path = g_dat + "/" + name;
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
    if (argc < 3) { printf("用法：tb_layer15_pli <ple_fusion 資料夾> <data 資料夾>\n"); return 2; }
    std::string fusion = argv[1];
    g_dat = argv[2];
    const int S = 4;
    const double G1_TOL = 1.0 / 4096.0;
    printf("=== 第 15 層 pli C-sim（前段 → G1 → 後段，NPC=%d）===\n", PROJ_NPC);

    std::vector<std::vector<proj_wword_t>> pc;
    {
        std::vector<int8_t> W((size_t)PROJ_N * PROJ_K);
        if (!proj_tb_read_exact(fusion + "/plmp_bin_output/plmp_weight_int8_logical.bin", W.data(), W.size())) return 2;
        proj_tb_repack(W, pc);
    }
    std::vector<int8_t> codes; std::vector<int32_t> acc_gold, ids; std::vector<uint32_t> tokq;
    std::vector<float> ple, norm_ref; std::vector<int16_t> out_gold;
    if (!read_vec("codes_int8.bin", codes, (size_t)S * PROJ_K)) return 2;
    if (!read_vec("proj_acc_int32.bin", acc_gold, (size_t)S * PROJ_N)) return 2;
    if (!read_vec("tok_q_u32.bin", tokq, S)) return 2;
    if (!read_vec("token_ids_i32.bin", ids, S)) return 2;
    if (!read_vec("ple_f32.bin", ple, (size_t)S * PROJ_N)) return 2;
    if (!read_vec("norm_standin_f32.bin", norm_ref, (size_t)S * PROJ_N)) return 2;
    if (!read_vec("out_golden_i16.bin", out_gold, (size_t)S * PROJ_N)) return 2;

    int fails = 0;
    std::vector<int16_t> all_out((size_t)S * PROJ_N);
    for (int s = 0; s < S; s++) {
        static proj_code_in_t cin[PROJ_CODES_IN_LEN];
        static proj_out_t acc[PROJ_N];
        static float y_g1[PROJ_N];
        static add_out_t out[PROJ_N];
        for (int k = 0; k < PROJ_K; k++) cin[k] = codes[(size_t)s * PROJ_K + k];
#define L15_PC_ARG(i) pc[i].data(),
        ple_proj_top(cin, PROJ_FOR_EACH_PC(L15_PC_ARG) acc);
        int bad_acc = 0;
        for (int n = 0; n < PROJ_N; n++)
            if (acc[n].to_int() != acc_gold[(size_t)s * PROJ_N + n]) bad_acc++;
        per_layer_projection_norm_hls(acc, (g1_tok_t)tokq[s], y_g1);
        double g1_err = 0; bool g1_nan = false;
        for (int n = 0; n < PROJ_N; n++) {
            if (std::isnan(y_g1[n])) g1_nan = true;
            double e = std::fabs((double)y_g1[n] - (double)norm_ref[(size_t)s * PROJ_N + n]);
            if (e > g1_err) g1_err = e;
        }
        ple_add_top(y_g1, &ple[(size_t)s * PROJ_N], out);
        int exact = 0, maxd = 0, exact15 = 0;
        for (int n = 0; n < PROJ_N; n++) {
            int d = std::abs(out[n].to_int() - (int)out_gold[(size_t)s * PROJ_N + n]);
            if (d == 0) { exact++; if (n / 256 == 15) exact15++; }
            if (d > maxd) maxd = d;
            all_out[(size_t)s * PROJ_N + n] = (int16_t)out[n].to_int();
        }
        bool ok = bad_acc == 0 && !g1_nan && g1_err <= G1_TOL && maxd <= 1;
        if (!ok) fails++;
        printf("id %-6d | acc %s | G1 max|err| %.3e %s | INT16 vs 替身 逐值相同 %d/%d（第 15 層 %d/256）最大 %d LSB | %s\n",
               ids[s], bad_acc ? "FAIL" : "逐值相同", g1_err, g1_err <= G1_TOL && !g1_nan ? "OK" : "超過",
               exact, PROJ_N, exact15, maxd, ok ? "PASS" : "FAIL");
    }
    std::string po = g_dat + "/pli_csim_i16.bin";
    FILE *fo = fopen(po.c_str(), "wb");
    if (!fo) { printf("[ERR] 寫不了 %s\n", po.c_str()); return 2; }
    fwrite(all_out.data(), sizeof(int16_t), all_out.size(), fo);
    fclose(fo);
    printf("已寫出 %s\n=== %s ===\n", po.c_str(), fails == 0 ? "全部 PASS" : "有 FAIL");
    return fails == 0 ? 0 : 1;
}
