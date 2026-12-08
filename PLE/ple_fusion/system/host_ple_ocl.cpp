// =====================================================================
// host_ple_ocl.cpp — PLE 融合模組 Host（OpenCL 版，與 G1、MLP 的 host 同一種寫法）
// =====================================================================
// 內容與 host_ple.cpp（XRT native 版）相同，只是改用 OpenCL API：依序啟動三個 kernel（D1）、
// 檢查結果、上板時實測 XRT 開銷。kernel 一行都不用改。
//
// 用法（參數順序跟 MLP host 一樣：前三個是 vendor、device、xclbin）：
//   host_ple Xilinx <device 名稱> <ple.xclbin> [ple_fusion 資料夾] [R] [B]
//     device 名稱：emulation 時 = 平台名稱 xilinx_u280_gen3x16_xdma_1_202211_1
//                  上板時     = xilinx_u280_gen3x16_xdma_base_1（不確定就用 xbutil examine 查）
//     ple_fusion 資料夾：預設 ../..（在 build_<target>_npc<N>/ 裡執行時）
//     R、B：上板預設 1000、100；emulation 一律不量時間
//   環境變數 PLE_TOKENS=1~5：只跑前幾個邊界 token（hw_emu 很慢，可先跑 1 個），預設 5
//   sw_emu / hw_emu：XCL_EMULATION_MODE=<sw_emu|hw_emu>，emconfig.json 要在同一個資料夾
// 編譯：見 build_xclbin.sh（g++ -std=c++17 -DPROJ_NPC=N ... -lOpenCL）
//
// 每個 token（D5：一次一個）：
//   Host：碼 int8[1536]、PLE float32[8960] 搬進 HBM，tok_q 用 setArg 當純量傳入（AXI-Lite）
//   ple_proj_top(codes, w0..w{NPC-1}, acc) → per_layer_projection_norm_hls(acc, tok_q, y) → ple_add_top(y, ple, out)
//   buffer 位址在 setArg 時交給 kernel（D2）；順序都是 [layer][dim]（D6）
//   HBM：buffer 在第一次 setArg 時，XRT 依 connectivity.cfg 的 sp= 自動放到該 port 接的 PC。
//        acc、y 兩個 kernel 共用，兩邊的 port 接同一個 PC（build_xclbin.sh 已保證）。
//
// 第 1 部分：正確性（同 host_ple.cpp）
//   (a) 前段 acc  vs bdry/proj_acc_int32.bin            必須逐值相同
//   (b) G1 y      vs chain_data/csim_y_g1_f32.bin       記錄逐 bit 相同數
//   (c) 最終 INT16 vs chain_data/out_golden_i16.bin     必須 |差| ≤ 1 LSB
//                 vs chain_data/csim_out_i16.bin        記錄逐值相同數
// 第 2 部分（只有上板）：XRT 開銷實測
//   (a) 單次 enqueueTask→finish 的牆鐘時間，R 次取中位數 / p99
//   (b) 背靠背：同一個 kernel 一次排 B 個 task 再 finish，總時間 / B ≈ kernel 本身執行時間
//   (c) OpenCL event profiling 的 START→END（裝置端記錄的 kernel 執行時間），交叉確認 (b)
//   XRT 開銷 ≈ (a) − (b)
// =====================================================================
#define CL_TARGET_OPENCL_VERSION 120
#define CL_HPP_CL_1_2_DEFAULT_BUILD
#define CL_HPP_TARGET_OPENCL_VERSION 120
#define CL_HPP_MINIMUM_OPENCL_VERSION 120
#define CL_HPP_ENABLE_EXCEPTIONS
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#if __has_include(<CL/opencl.hpp>)
#include <CL/opencl.hpp>
#else
#include <CL/cl2.hpp>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#ifndef PROJ_NPC
#define PROJ_NPC 32
#endif
static const int K = 1536, N = 8960, DIM = 256, LAYERS = 35;
static const int NPC = PROJ_NPC, CPP = DIM / PROJ_NPC;
static const size_t PC_BYTES = (size_t)LAYERS * CPP * K;   // 每 PC：35 × CPP 列 × 1536 bytes
static const int S_ALL = 5;                                // 邊界 token 數

using clk = std::chrono::steady_clock;
static double us_since(clk::time_point t0) { return std::chrono::duration<double, std::micro>(clk::now() - t0).count(); }

template <typename T>
static std::vector<T> read_bin(const std::string &path, size_t count)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "[ERR] 打不開 %s\n", path.c_str()); exit(2); }
    std::vector<T> v(count);
    f.read(reinterpret_cast<char *>(v.data()), count * sizeof(T));
    if ((size_t)f.gcount() != count * sizeof(T)) { fprintf(stderr, "[ERR] %s 大小不對（預期 %zu bytes）\n", path.c_str(), count * sizeof(T)); exit(2); }
    return v;
}

static bool file_exists(const std::string &p) { std::ifstream f(p); return (bool)f; }

struct Stat { double med, p99, mn; };
static Stat stat_of(std::vector<double> v)
{
    if (v.empty()) return {0, 0, 0};
    std::sort(v.begin(), v.end());
    return {v[v.size() / 2], v[std::min(v.size() - 1, (size_t)(v.size() * 0.99))], v.front()};
}

// 4 KB 對齊的 host 記憶體（CL_MEM_USE_HOST_PTR 需要對齊，否則 XRT 會多複製一次並警告）
static void *aligned_buf(size_t bytes)
{
    void *p = nullptr;
    if (posix_memalign(&p, 4096, bytes) != 0) { fprintf(stderr, "[ERR] posix_memalign %zu bytes 失敗\n", bytes); exit(2); }
    memset(p, 0, bytes);
    return p;
}

static cl::Device find_device(const std::string &vendor, const std::string &dev_name)
{
    std::vector<cl::Platform> plats;
    cl::Platform::get(&plats);
    std::vector<std::string> seen;
    for (auto &pf : plats) {
        if (pf.getInfo<CL_PLATFORM_NAME>() != vendor) continue;
        std::vector<cl::Device> devs;
        pf.getDevices(CL_DEVICE_TYPE_ACCELERATOR, &devs);
        for (auto &d : devs) {
            std::string nm = d.getInfo<CL_DEVICE_NAME>();
            seen.push_back(nm);
            if (nm == dev_name) return d;
        }
    }
    fprintf(stderr, "[ERR] 找不到 device「%s」（vendor %s）。看到的 device：\n", dev_name.c_str(), vendor.c_str());
    for (auto &s : seen) fprintf(stderr, "        %s\n", s.c_str());
    if (seen.empty()) fprintf(stderr, "        （一個都沒有：emulation 請確認 XCL_EMULATION_MODE 有設、emconfig.json 在目前資料夾）\n");
    exit(2);
}

static double kernel_us(const cl::Event &e)   // 裝置端 START→END（ns → µs）
{
    return (e.getProfilingInfo<CL_PROFILING_COMMAND_END>() - e.getProfilingInfo<CL_PROFILING_COMMAND_START>()) / 1000.0;
}

static int run(int argc, char **argv)
{
    if (argc < 4) {
        printf("用法：%s Xilinx <device 名稱> <ple.xclbin> [ple_fusion 資料夾] [R] [B]\n", argv[0]);
        printf("  例（sw_emu）：XCL_EMULATION_MODE=sw_emu %s Xilinx xilinx_u280_gen3x16_xdma_1_202211_1 ple.xclbin ../..\n", argv[0]);
        return 1;
    }
    const std::string vendor = argv[1], dev_name = argv[2], xclbin = argv[3];
    const std::string dir = argc > 4 ? argv[4] : "../..";
    const char *emu_env = getenv("XCL_EMULATION_MODE");
    const std::string emu = emu_env ? emu_env : "";
    const bool is_emu = !emu.empty();
    const int R = argc > 5 ? atoi(argv[5]) : (is_emu ? 0 : 1000);
    const int B = argc > 6 ? atoi(argv[6]) : (is_emu ? 0 : 100);
    const char *tok_env = getenv("PLE_TOKENS");
    const int S = std::max(1, std::min(S_ALL, tok_env ? atoi(tok_env) : S_ALL));
    printf("=== PLE host（OpenCL）：模式 %s、NPC=%d、CPP=%d、每 PC %zu bytes、測 %d 個 token ===\n",
           is_emu ? emu.c_str() : "hw（上板）", NPC, CPP, PC_BYTES, S);

    // ---- 裝置、context、queue（in-order：同一個 queue 裡依序執行，正好是 D1 的前段 → G1 → 後段）----
    cl::Device dev = find_device(vendor, dev_name);
    printf("裝置：%s\n", dev.getInfo<CL_DEVICE_NAME>().c_str());
    cl::Context ctx(dev);
    cl::CommandQueue q(ctx, dev, CL_QUEUE_PROFILING_ENABLE);

    // ---- 載入 xclbin ----
    std::vector<unsigned char> bin;
    {
        std::ifstream f(xclbin, std::ios::binary);
        if (!f) { fprintf(stderr, "[ERR] 打不開 %s\n", xclbin.c_str()); return 2; }
        bin.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    cl::Program::Binaries bins{bin};
    std::vector<cl::Device> devs{dev};
    cl::Program prog(ctx, devs, bins);
    printf("xclbin 載入完成：%s（%zu bytes）\n", xclbin.c_str(), bin.size());
    cl::Kernel kf(prog, "ple_proj_top");
    cl::Kernel kg(prog, "per_layer_projection_norm_hls");
    cl::Kernel ka(prog, "ple_add_top");
    // 參數編號：前段 (codes, w0..w{NPC-1}, acc)；G1 (acc, tok_q, y)；後段 (norm, ple, out)
    const int F_ACC = 1 + NPC;

    // ---- HBM buffer（host 端 4 KB 對齊，USE_HOST_PTR）----
    int8_t  *h_codes = (int8_t *)aligned_buf(K);
    int32_t *h_acc   = (int32_t *)aligned_buf((size_t)N * 4);
    float   *h_y     = (float *)aligned_buf((size_t)N * 4);
    float   *h_ple   = (float *)aligned_buf((size_t)N * 4);
    int16_t *h_out   = (int16_t *)aligned_buf((size_t)N * 2);
    std::vector<uint8_t *> h_w(NPC);
    for (int p = 0; p < NPC; p++) h_w[p] = (uint8_t *)aligned_buf(PC_BYTES);

    cl::Buffer codes_b(ctx, CL_MEM_USE_HOST_PTR | CL_MEM_READ_ONLY, (size_t)K, h_codes);
    std::vector<cl::Buffer> w_b;
    for (int p = 0; p < NPC; p++) w_b.emplace_back(ctx, CL_MEM_USE_HOST_PTR | CL_MEM_READ_ONLY, PC_BYTES, h_w[p]);
    cl::Buffer acc_b(ctx, CL_MEM_USE_HOST_PTR | CL_MEM_READ_WRITE, (size_t)N * 4, h_acc);   // 前段寫、G1 讀
    cl::Buffer y_b  (ctx, CL_MEM_USE_HOST_PTR | CL_MEM_READ_WRITE, (size_t)N * 4, h_y);     // G1 寫、後段讀
    cl::Buffer ple_b(ctx, CL_MEM_USE_HOST_PTR | CL_MEM_READ_ONLY,  (size_t)N * 4, h_ple);
    cl::Buffer out_b(ctx, CL_MEM_USE_HOST_PTR | CL_MEM_WRITE_ONLY, (size_t)N * 2, h_out);

    // ---- 先把所有 buffer 參數設好（XRT 依此決定每個 buffer 放哪個 HBM PC），再搬資料 ----
    kf.setArg(0, codes_b);
    for (int p = 0; p < NPC; p++) kf.setArg(1 + p, w_b[p]);
    kf.setArg(F_ACC, acc_b);
    kg.setArg(0, acc_b);
    kg.setArg(1, (cl_uint)0);
    kg.setArg(2, y_b);
    ka.setArg(0, y_b);
    ka.setArg(1, ple_b);
    ka.setArg(2, out_b);

    // ---- 權重：有打包檔就用，否則由邏輯陣列依同一規則打包（D7：NPC 改了要重新打包）----
    {
        const std::string pcdir = dir + (NPC == 32 ? "/plmp_bin_output" : "/plmp_bin_output_npc" + std::to_string(NPC));
        std::vector<int8_t> W;
        int from_file = 0;
        for (int p = 0; p < NPC; p++) {
            char name[64];
            snprintf(name, sizeof(name), "/plmp_weight_pc%02d.bin", p);
            if (file_exists(pcdir + name)) {
                auto buf = read_bin<uint8_t>(pcdir + name, PC_BYTES);
                memcpy(h_w[p], buf.data(), PC_BYTES);
                from_file++;
            } else {
                if (W.empty()) {
                    printf("沒有 %s，改由邏輯陣列打包\n", (pcdir + name).c_str());
                    W = read_bin<int8_t>(dir + "/plmp_bin_output/plmp_weight_int8_logical.bin", (size_t)N * K);
                }
                for (int t = 0; t < LAYERS; t++)
                    for (int r = 0; r < CPP; r++) {
                        const size_t n = (size_t)t * DIM + p * CPP + r;
                        memcpy(&h_w[p][((size_t)t * CPP + r) * K], &W[n * K], K);
                    }
            }
        }
        std::vector<cl::Memory> wm(w_b.begin(), w_b.end());
        q.enqueueMigrateMemObjects(wm, 0);   // 0 = host → device
        q.finish();
        printf("權重寫入 HBM：%d 個 PC（%d 個來自打包檔）\n", NPC, from_file);
    }

    // ---- 測資 ----
    auto codes    = read_bin<int8_t>(dir + "/bdry/codes_int8.bin", (size_t)S_ALL * K);
    auto acc_gold = read_bin<int32_t>(dir + "/bdry/proj_acc_int32.bin", (size_t)S_ALL * N);
    auto tokq     = read_bin<uint32_t>(dir + "/bdry/tok_q_u32.bin", S_ALL);
    auto ids      = read_bin<int32_t>(dir + "/bdry/token_ids_i32.bin", S_ALL);
    auto ple      = read_bin<float>(dir + "/chain_data/ple_f32.bin", (size_t)S_ALL * N);
    auto out_gold = read_bin<int16_t>(dir + "/chain_data/out_golden_i16.bin", (size_t)S_ALL * N);
    auto y_csim   = read_bin<float>(dir + "/chain_data/csim_y_g1_f32.bin", (size_t)S_ALL * N);
    auto out_csim = read_bin<int16_t>(dir + "/chain_data/csim_out_i16.bin", (size_t)S_ALL * N);

    // 一個 token 的完整流程；t[] 回傳各段牆鐘時間（µs），ev[] 是三個 kernel 的 event
    auto one_token = [&](int s, double t[6], cl::Event ev[3]) {
        auto t0 = clk::now();
        memcpy(h_codes, &codes[(size_t)s * K], K);
        memcpy(h_ple, &ple[(size_t)s * N], (size_t)N * 4);
        q.enqueueMigrateMemObjects({codes_b, ple_b}, 0);
        q.finish();
        t[0] = us_since(t0); t0 = clk::now();
        q.enqueueTask(kf, nullptr, &ev[0]); q.finish();
        t[1] = us_since(t0); t0 = clk::now();
        kg.setArg(1, (cl_uint)tokq[s]);          // D5：tok_q 走 AXI-Lite 純量
        q.enqueueTask(kg, nullptr, &ev[1]); q.finish();
        t[2] = us_since(t0); t0 = clk::now();
        q.enqueueTask(ka, nullptr, &ev[2]); q.finish();
        t[3] = us_since(t0); t0 = clk::now();
        q.enqueueMigrateMemObjects({out_b}, CL_MIGRATE_MEM_OBJECT_HOST);
        q.finish();
        t[4] = us_since(t0);
        t[5] = t[0] + t[1] + t[2] + t[3] + t[4];
    };

    // ---- 第 1 部分：正確性 ----
    int fails = 0, warns = 0;
    long tot_gold_exact = 0, tot_csim_out = 0, tot_csim_y = 0;
    printf("\n[1] 正確性（%d 個邊界 token）\n", S);
    printf("  %-8s | %-12s | %-16s | %-26s | %-16s | %s\n",
           "token", "(a) acc", "(b) y vs C-sim", "(c) INT16 vs golden", "INT16 vs C-sim", "結果");
    for (int s = 0; s < S; s++) {
        double t[6];
        cl::Event ev[3];
        one_token(s, t, ev);
        q.enqueueMigrateMemObjects({acc_b, y_b}, CL_MIGRATE_MEM_OBJECT_HOST);
        q.finish();
        int bad_acc = 0, y_same = 0, g_exact = 0, maxd = 0, c_same = 0;
        bool nan = false;
        for (int n = 0; n < N; n++) {
            const size_t i = (size_t)s * N + n;
            if (h_acc[n] != acc_gold[i]) bad_acc++;
            if (std::isnan(h_y[n])) nan = true;
            if (std::memcmp(&h_y[n], &y_csim[i], 4) == 0) y_same++;
            int d = std::abs((int)h_out[n] - (int)out_gold[i]);
            if (d == 0) g_exact++;
            maxd = std::max(maxd, d);
            if (h_out[n] == out_csim[i]) c_same++;
        }
        tot_gold_exact += g_exact; tot_csim_out += c_same; tot_csim_y += y_same;
        bool ok = bad_acc == 0 && maxd <= 1 && !nan;
        if (!ok) fails++;
        if (y_same != N || c_same != N) warns++;
        char ca[32], cb[32], cc[48], cd[32];
        snprintf(ca, sizeof(ca), bad_acc ? "%d 個不同" : "逐值相同", bad_acc);
        snprintf(cb, sizeof(cb), "%d/%d%s", y_same, N, nan ? " NaN!" : "");
        snprintf(cc, sizeof(cc), "%d/%d 相同，最大 %d LSB", g_exact, N, maxd);
        snprintf(cd, sizeof(cd), "%d/%d", c_same, N);
        printf("  %-8d | %-12s | %-16s | %-26s | %-16s | %s\n", ids[s], ca, cb, cc, cd, ok ? "PASS" : "FAIL");
        fflush(stdout);   // hw_emu 很慢，每個 token 做完就先印出來
    }
    const long TOT = (long)S * N;
    printf("  INT16 vs golden：逐值相同 %ld / %ld（%.3f%%），其餘差 ≤ 1 LSB（串接 C-sim 是 99.938%%）\n",
           tot_gold_exact, TOT, 100.0 * tot_gold_exact / TOT);
    printf("  vs 串接 C-sim：G1 y 逐 bit 相同 %ld / %ld，INT16 逐值相同 %ld / %ld\n", tot_csim_y, TOT, tot_csim_out, TOT);
    if (warns) printf("  [WARN] 和 C-sim 不是完全相同（%d 個 token）。只要 PASS 就不影響正確性，請把輸出貼回來判斷原因。\n", warns);

    // ---- 第 2 部分：XRT 開銷實測（只有上板）----
    if (is_emu || R <= 0) {
        printf("\n[2] 時間實測：略過（%s；模擬的時間不代表硬體效能）\n", is_emu ? "模擬模式" : "R=0");
    } else {
        printf("\n[2] 時間實測（µs，牆鐘；R=%d 次，前 10 次暖機不計）\n", R);
        std::vector<double> T[6], E[3];
        for (int i = 0; i < R + 10; i++) {
            double t[6];
            cl::Event ev[3];
            one_token(i % S, t, ev);
            if (i >= 10) {
                for (int k = 0; k < 6; k++) T[k].push_back(t[k]);
                for (int k = 0; k < 3; k++) E[k].push_back(kernel_us(ev[k]));
            }
        }
        const char *names[6] = {"寫入 碼+PLE（migrate）", "前段 enqueue→finish", "G1   enqueue→finish",
                                "後段 enqueue→finish", "讀回 INT16（migrate）", "一個 token 合計"};
        printf("  %-28s %10s %10s %10s\n", "項目", "中位數", "p99", "最小");
        for (int k = 0; k < 6; k++) {
            Stat st = stat_of(T[k]);
            printf("  %-28s %10.1f %10.1f %10.1f\n", names[k], st.med, st.p99, st.mn);
        }
        if (B > 0) {
            // 背靠背：B 個 task 一起排再一起等 → 平均 ≈ kernel 本身執行時間
            auto back_to_back = [&](cl::Kernel &k) {
                auto t0 = clk::now();
                for (int i = 0; i < B; i++) q.enqueueTask(k);
                q.finish();
                return us_since(t0) / B;
            };
            memcpy(h_codes, &codes[0], K);
            memcpy(h_ple, &ple[0], (size_t)N * 4);
            q.enqueueMigrateMemObjects({codes_b, ple_b}, 0);
            q.finish();
            kg.setArg(1, (cl_uint)tokq[0]);
            double bf = back_to_back(kf), bg = back_to_back(kg), ba = back_to_back(ka);
            double sf = stat_of(T[1]).med, sg = stat_of(T[2]).med, sa = stat_of(T[3]).med;
            double ef = stat_of(E[0]).med, eg = stat_of(E[1]).med, ea = stat_of(E[2]).med;
            printf("\n  %-10s %14s %18s %18s %16s\n", "kernel", "單次(中位數)", "背靠背平均(≈執行)", "event START→END", "XRT 開銷/次");
            printf("  %-10s %14.1f %18.1f %18.1f %16.1f\n", "前段", sf, bf, ef, sf - bf);
            printf("  %-10s %14.1f %18.1f %18.1f %16.1f\n", "G1", sg, bg, eg, sg - bg);
            printf("  %-10s %14.1f %18.1f %18.1f %16.1f\n", "後段", sa, ba, ea, sa - ba);
            printf("  三個 kernel 的 XRT 開銷合計 ≈ %.1f µs / token；完整一個 token ≈ %.1f µs（中位數）\n",
                   (sf - bf) + (sg - bg) + (sa - ba), stat_of(T[5]).med);
            printf("  （背靠背平均與 event START→END 應該接近；差很多的話請把輸出貼回來）\n");
        }
    }

    printf("\n=== %s ===\n", fails == 0 ? "正確性全部 PASS" : "正確性有 FAIL");
    return fails == 0 ? 0 : 1;
}

int main(int argc, char **argv)
{
    try {
        return run(argc, argv);
    } catch (const cl::Error &e) {
        fprintf(stderr, "[ERR] OpenCL 錯誤：%s（錯誤碼 %d）\n", e.what(), e.err());
        return 3;
    }
}
