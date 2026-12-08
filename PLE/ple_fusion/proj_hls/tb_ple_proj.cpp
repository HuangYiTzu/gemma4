// =====================================================================
// tb_ple_proj.cpp — 前段 C-sim testbench（整數，必須逐值相同）
// =====================================================================
// 用法：tb_ple_proj <ple_fusion 資料夾>（預設 ".."） [quick]
//       quick：只跑 [1]、[2]（5 次呼叫硬體），給 cosim 用以縮短 RTL 模擬時間
// 讀：plmp_bin_output/plmp_weight_int8_logical.bin（[8960][1536]：算參考答案，並依 NPC 打包後餵給硬體）
//     plmp_bin_output/plmp_weight_pc00~31.bin（只在 NPC=32 時讀，和 testbench 打包的結果比對）
//     bdry/codes_int8.bin（[5][1536]）、bdry/proj_acc_int32.bin（[5][35][256]）
// 檢查：
//   [1] NPC=32：Python 打包的 32 個 PC 檔 == testbench 打包結果（NPC≠32 時略過）
//   [2] 5 個邊界 token：硬體 == bdry/proj_acc_int32.bin == 一般乘法參考
//   [3] 合成碼（隨機、全同值、讓第 0 列 |acc| 最大）：硬體 == 一般乘法參考
// 編譯時 -DPROJ_NPC=N 可測其他 NPC（預設 32）
// =====================================================================
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>
#include "ple_proj.h"
#include "proj_tb_weights.h"

static std::string g_dir = "..";

static bool read_file(const std::string &rel, void *buf, size_t bytes)
{
    return proj_tb_read_exact(g_dir + "/" + rel, buf, bytes);
}

static std::vector<int8_t> g_W;                       // [8960][1536]
static std::vector<std::vector<proj_wword_t>> g_pc;   // [NPC][WORDS_PC]

// 一般乘法參考答案（int64）
static void ref_acc(const int8_t *codes, int64_t out[PROJ_N])
{
    for (int n = 0; n < PROJ_N; n++) {
        const int8_t *w = &g_W[(size_t)n * PROJ_K];
        int64_t s = 0;
        for (int k = 0; k < PROJ_K; k++) s += (int64_t)codes[k] * (int64_t)w[k];
        out[n] = s;
    }
}

// 呼叫硬體
static void run_hw(const int8_t *codes, proj_out_t out[PROJ_N])
{
    static proj_code_in_t in[PROJ_CODES_IN_LEN];
    for (int k = 0; k < PROJ_K; k++) in[k] = codes[k];
#define PROJ_TB_ARG(i) g_pc[i].data(),
    ple_proj_top(in, PROJ_FOR_EACH_PC(PROJ_TB_ARG) out);
}

// 回傳不一致個數；expect_file 可為 nullptr
static int check_case(const char *name, const int8_t *codes, const int32_t *expect_file)
{
    static proj_out_t hw[PROJ_N];
    static int64_t ref[PROJ_N];
    for (int k = 0; k < PROJ_K; k++) {
        if (codes[k] < -2 || codes[k] > 1) {
            printf("[FAIL] %-26s 碼 [%d] = %d 不在 {-2,-1,0,1}\n", name, k, codes[k]);
            return 1;
        }
    }
    ref_acc(codes, ref);
    run_hw(codes, hw);
    int bad_ref = 0, bad_file = 0, first = -1;
    int64_t maxabs = 0;
    for (int n = 0; n < PROJ_N; n++) {
        int64_t h = hw[n].to_int64();
        if (h != ref[n]) { bad_ref++; if (first < 0) first = n; }
        if (expect_file && h != (int64_t)expect_file[n]) { bad_file++; if (first < 0) first = n; }
        int64_t a = ref[n] < 0 ? -ref[n] : ref[n];
        if (a > maxabs) maxabs = a;
    }
    bool ok = bad_ref == 0 && bad_file == 0;
    printf("[%s] %-26s |acc|max=%6lld  vs參考 不同 %d/%d", ok ? "PASS" : "FAIL", name,
           (long long)maxabs, bad_ref, PROJ_N);
    if (expect_file) printf("  vs golden檔 不同 %d/%d", bad_file, PROJ_N);
    printf("\n");
    if (!ok) {
        int n = first;
        printf("       第一個不同：n=%d（layer %d, dim %d） hw=%lld ref=%lld",
               n, n / PROJ_DIM, n % PROJ_DIM, (long long)hw[n].to_int64(), (long long)ref[n]);
        if (expect_file) printf(" file=%d", expect_file[n]);
        printf("\n");
    }
    return ok ? 0 : 1;
}

int main(int argc, char **argv)
{
    if (argc > 1) g_dir = argv[1];
    const bool quick = (argc > 2 && std::string(argv[2]) == "quick");
    printf("資料夾：%s　模式：%s\n", g_dir.c_str(), quick ? "quick（只跑 [1][2]）" : "full");
    printf("=== ple_proj C-sim（int8 碼 1536 個，NPC=%d、CPP=%d）===\n", PROJ_NPC, PROJ_CPP);
    int fails = 0;

    // ---- 載入權重 ----
    g_W.resize((size_t)PROJ_N * PROJ_K);
    if (!read_file("plmp_bin_output/plmp_weight_int8_logical.bin", g_W.data(), g_W.size())) return 2;
    proj_tb_repack(g_W, g_pc);
    {
        int wmin = 127, wmax = -128;
        for (int8_t v : g_W) { if (v < wmin) wmin = v; if (v > wmax) wmax = v; }
        printf("權重範圍 [%d, %d]\n", wmin, wmax);
        if (wmin < -127) printf("[WARN] 權重含 -128（量化規格是 [-127,127]）\n");
    }

    // ---- [1] Python 打包檔 vs testbench 打包（只有 NPC=32 有檔案）----
    if (PROJ_NPC == 32) {
        long bad = proj_tb_compare_pc_files(g_dir, g_pc);
        if (bad < 0) return 2;
        printf("[%s] [1] 32 個 PC 檔 vs testbench 打包：不同 %ld / %d bytes\n",
               bad == 0 ? "PASS" : "FAIL", bad, PROJ_N * PROJ_K);
        if (bad) fails++;
    } else {
        printf("[SKIP] [1] NPC=%d 沒有 Python 打包檔，權重由 testbench 從邏輯陣列打包\n", PROJ_NPC);
    }

    // ---- [2] 邊界 token ----
    {
        const int NB = 5;
        std::vector<int8_t>  codes((size_t)NB * PROJ_K);
        std::vector<int32_t> acc((size_t)NB * PROJ_N);
        std::vector<int32_t> ids(NB);
        if (!read_file("bdry/codes_int8.bin", codes.data(), codes.size())) return 2;
        if (!read_file("bdry/proj_acc_int32.bin", acc.data(), acc.size() * 4)) return 2;
        if (!read_file("bdry/token_ids_i32.bin", ids.data(), ids.size() * 4)) return 2;
        const char *labels[NB] = {"tok_scale_min", "tok_scale_max", "acc_absmax_max",
                                  "acc_absmax_min", "synthetic_all_zero"};
        for (int s = 0; s < NB; s++) {
            char name[64];
            snprintf(name, sizeof(name), "[2] %s(%d)", labels[s], ids[s]);
            fails += check_case(name, &codes[(size_t)s * PROJ_K], &acc[(size_t)s * PROJ_N]);
        }
    }

    // ---- [3] 合成碼 ----
    if (!quick) {
        std::vector<int8_t> c(PROJ_K);
        uint32_t st = 12345;
        for (int seed = 0; seed < 3; seed++) {
            for (int k = 0; k < PROJ_K; k++) {
                st = st * 1664525u + 1013904223u;
                c[k] = (int8_t)((int)(st >> 30) - 2);
            }
            char name[64];
            snprintf(name, sizeof(name), "[3] random#%d", seed);
            fails += check_case(name, c.data(), nullptr);
        }
        const int vals[3] = {-2, -1, 1};
        for (int v : vals) {
            for (int k = 0; k < PROJ_K; k++) c[k] = (int8_t)v;
            char name[64];
            snprintf(name, sizeof(name), "[3] all %+d", v);
            fails += check_case(name, c.data(), nullptr);
        }
        // 讓第 0 列 |acc| 最大：W<0 放 -2、W≥0 放 +1（壓測累加器位寬）
        for (int k = 0; k < PROJ_K; k++) c[k] = g_W[k] < 0 ? -2 : 1;
        fails += check_case("[3] row0 adversarial", c.data(), nullptr);
    }

    printf("=== %s（失敗 %d 項）===\n", fails == 0 ? "全部 PASS" : "有 FAIL", fails);
    return fails == 0 ? 0 : 1;
}
