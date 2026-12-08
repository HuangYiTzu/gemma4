// =====================================================================
// tb_ple_add.cpp — 後段單元測試（輸入相同時，浮點運算順序相同 → INT16 必須逐值相同）
// =====================================================================
// 用法：tb_ple_add <chain_data 資料夾>（預設 "../chain_data"，由 chain/gen_chain_vectors.py 產生）
//   [1] 常數：ADD_INV_SQRT2 的 bit 樣式 == 0x3F3504F3
//   [2] 單元測資（.5 平手、飽和、±0、一般值）vs ple_add_golden：逐值相同
//   [3] 5 個邊界 token：標準 RMSNorm 替身 + 真實 PLE → INT16 vs golden：逐值相同
// =====================================================================
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include "ple_add.h"

static std::string g_dir = "../chain_data";

template <typename T>
static bool read_vec(const char *name, std::vector<T> &v)
{
    std::string path = g_dir + "/" + name;
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) { printf("[ERR] 打不開 %s\n", path.c_str()); return false; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    v.resize(sz / sizeof(T));
    size_t n = fread(v.data(), sizeof(T), v.size(), f);
    fclose(f);
    return n == v.size();
}

// 以 ADD_N 為單位呼叫硬體（不足的補 0）
static void run_hw(const float *norm, const float *ple, size_t n, std::vector<int> &out)
{
    static float bn[ADD_N], bp[ADD_N];
    static add_out_t bo[ADD_N];
    out.resize(n);
    for (size_t base = 0; base < n; base += ADD_N) {
        size_t m = (n - base < ADD_N) ? n - base : ADD_N;
        for (size_t i = 0; i < ADD_N; i++) {
            bn[i] = i < m ? norm[base + i] : 0.0f;
            bp[i] = i < m ? ple[base + i] : 0.0f;
        }
        ple_add_top(bn, bp, bo);
        for (size_t i = 0; i < m; i++) out[base + i] = bo[i].to_int();
    }
}

static int compare(const char *name, const std::vector<int> &hw, const std::vector<int16_t> &gold,
                   const float *norm, const float *ple)
{
    size_t bad = 0, first = (size_t)-1, sat = 0;
    for (size_t i = 0; i < gold.size(); i++) {
        if (hw[i] != gold[i]) { bad++; if (first == (size_t)-1) first = i; }
        if (gold[i] == 32767 || gold[i] == -32768) sat++;
    }
    printf("[%s] %-34s 不同 %zu / %zu（飽和 %zu 個）\n", bad ? "FAIL" : "PASS", name, bad, gold.size(), sat);
    if (bad)
        printf("       第一個不同 i=%zu：norm=%.9g ple=%.9g hw=%d golden=%d\n",
               first, norm[first], ple[first], hw[first], gold[first]);
    return bad ? 1 : 0;
}

int main(int argc, char **argv)
{
    if (argc > 1) g_dir = argv[1];
    printf("=== ple_add C-sim　資料夾：%s ===\n", g_dir.c_str());
    int fails = 0;

    // [1] 常數
    {
        float c = ADD_INV_SQRT2;
        uint32_t b;
        memcpy(&b, &c, 4);
        bool ok = (b == 0x3F3504F3u);
        printf("[%s] [1] 1/√2 float32 bit 樣式 0x%08X（應為 0x3F3504F3）\n", ok ? "PASS" : "FAIL", b);
        if (!ok) fails++;
    }

    // [2] 單元測資
    {
        std::vector<float> n, p;
        std::vector<int16_t> g;
        if (!read_vec("addtest_norm_f32.bin", n) || !read_vec("addtest_ple_f32.bin", p) ||
            !read_vec("addtest_out_i16.bin", g)) return 2;
        std::vector<int> hw;
        run_hw(n.data(), p.data(), n.size(), hw);
        fails += compare("[2] 單元測資（.5 平手 / 飽和 / 一般）", hw, g, n.data(), p.data());
    }

    // [3] 5 個邊界 token（替身 RMSNorm）
    {
        std::vector<float> n, p;
        std::vector<int16_t> g;
        if (!read_vec("norm_standin_f32.bin", n) || !read_vec("ple_f32.bin", p) ||
            !read_vec("out_golden_i16.bin", g)) return 2;
        std::vector<int> hw;
        run_hw(n.data(), p.data(), n.size(), hw);
        fails += compare("[3] 5 個邊界 token（替身 + 真實 PLE）", hw, g, n.data(), p.data());
    }

    printf("=== %s（失敗 %d 項）===\n", fails == 0 ? "全部 PASS" : "有 FAIL", fails);
    return fails == 0 ? 0 : 1;
}
