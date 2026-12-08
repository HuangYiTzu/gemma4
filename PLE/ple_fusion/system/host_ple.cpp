// =====================================================================
// host_ple.cpp — PLE 融合模組 Host：依序啟動三個 kernel（D1），檢查結果，（上板時）實測 XRT 開銷
// =====================================================================
// 用法：host_ple <ple.xclbin> <ple_fusion 資料夾> [重複次數 R] [背靠背批次 B]
//   sw_emu / hw_emu：XCL_EMULATION_MODE=sw_emu ./host_ple ple.xclbin ../..
//                    只做正確性檢查，不量時間（模擬的時間沒有意義）。emconfig.json 要在同一個資料夾。
//   hw            ：./host_ple ple.xclbin ../.. 1000 100（R、B 預設 1000、100）
//   裝置：環境變數 PLE_DEVICE = 裝置編號（預設 0）或 PCIe BDF（例如 0000:3b:00.1）。
//         XRT 用編號或 BDF 開裝置，不能用名稱開；開啟後會印出裝置名稱，
//         上板時若不是 xilinx_u280_gen3x16_xdma_base_1 會警告。
// 編譯：見 build_xclbin.sh（g++ -std=c++17 -DPROJ_NPC=N ... -lxrt_coreutil）
//
// 每個 token（D5：一次一個）：
//   Host：碼 int8[1536]、PLE float32[8960] 寫進 HBM，tok_q 用 AXI-Lite 純量傳入
//   ple_proj_top(codes, w0..w{NPC-1}, acc)            → acc int32[8960]（HBM）
//   per_layer_projection_norm_hls(acc, tok_q, y)       → y float32[8960]（HBM）
//   ple_add_top(y, ple, out)                           → out int16[8960]（HBM）→ 讀回 Host
//   buffer 位址都在啟動時當參數傳（D2）；順序都是 [layer][dim]（D6）
//
// 第 1 部分：正確性（5 個邊界 token），每段都讀回來比：
//   (a) 前段 acc  vs bdry/proj_acc_int32.bin（golden）                   必須逐值相同
//   (b) G1 y      vs chain_data/csim_y_g1_f32.bin（串接 C-sim 的 G1 輸出）  記錄逐 bit 相同數
//   (c) 最終 INT16 vs chain_data/out_golden_i16.bin（golden）             必須 |差| ≤ 1 LSB
//                 vs chain_data/csim_out_i16.bin（串接 C-sim）            記錄逐值相同數
//   通過條件 = (a) 全同 且 (c) ≤ 1 LSB。sw_emu 跑的是同一份 C 程式碼，(b)、(c) 對 C-sim 預期也全同；
//   若不全同（不同編譯器的浮點細節），只印警告，請把輸出貼回來判斷。
// 第 2 部分（只有上板）：XRT 開銷實測
//   (a) 單次 start()→wait() 的牆鐘時間，重複 R 次取中位數 / p99
//   (b) 背靠背：同一個 kernel 一次送 B 個 run 再一起等，總時間 / B ≈ kernel 本身執行時間
//   XRT 開銷 ≈ (a) − (b)；另量寫入、讀回、一個 token 合計
// =====================================================================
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

#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>

#ifndef PROJ_NPC
#define PROJ_NPC 32
#endif
static const int K = 1536, N = 8960, DIM = 256, LAYERS = 35;
static const int NPC = PROJ_NPC, CPP = DIM / PROJ_NPC;
static const size_t PC_BYTES = (size_t)LAYERS * CPP * K;   // 每 PC：35 × CPP 列 × 1536 bytes
static const int S = 5;                                    // 邊界 token 數
static const char *HW_DEVICE_NAME = "xilinx_u280_gen3x16_xdma_base_1";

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

static xrt::device open_device()
{
    const char *d = getenv("PLE_DEVICE");
    std::string sel = d ? d : "0";
    bool is_index = !sel.empty() && sel.find_first_not_of("0123456789") == std::string::npos;
    printf("開裝置：%s %s\n", is_index ? "編號" : "BDF", sel.c_str());
    return is_index ? xrt::device((unsigned int)std::stoul(sel)) : xrt::device(sel);
}

int main(int argc, char **argv)
{
    if (argc < 3) { printf("用法：%s <ple.xclbin> <ple_fusion 資料夾> [R] [B]\n", argv[0]); return 1; }
    const std::string xclbin = argv[1], dir = argv[2];
    const char *emu_env = getenv("XCL_EMULATION_MODE");
    const std::string emu = emu_env ? emu_env : "";
    const bool is_emu = !emu.empty();
    const int R = argc > 3 ? atoi(argv[3]) : (is_emu ? 0 : 1000);
    const int B = argc > 4 ? atoi(argv[4]) : (is_emu ? 0 : 100);
    printf("=== PLE host：模式 %s、NPC=%d、CPP=%d、每 PC %zu bytes ===\n",
           is_emu ? emu.c_str() : "hw（上板）", NPC, CPP, PC_BYTES);

    // ---- 裝置與 kernel ----
    xrt::device dev = open_device();
    std::string dev_name = dev.get_info<xrt::info::device::name>();
    printf("裝置名稱：%s\n", dev_name.c_str());
    if (!is_emu && dev_name != HW_DEVICE_NAME)
        printf("[WARN] 裝置名稱不是 %s，請確認用的是 U280（可用 xbutil examine 查編號或 BDF，再設 PLE_DEVICE）\n", HW_DEVICE_NAME);
    auto uuid = dev.load_xclbin(xclbin);
    printf("xclbin 載入完成：%s\n", xclbin.c_str());
    xrt::kernel kf(dev, uuid, "ple_proj_top");
    xrt::kernel kg(dev, uuid, "per_layer_projection_norm_hls");
    xrt::kernel ka(dev, uuid, "ple_add_top");
    // 參數編號：前段 (codes, w0..w{NPC-1}, acc)；G1 (acc, tok_q, y)；後段 (norm, ple, out)
    const int F_ACC = 1 + NPC;

    // ---- HBM buffer（D2：位址在啟動時傳給 kernel）----
    xrt::bo codes_bo(dev, K, kf.group_id(0));
    std::vector<xrt::bo> w_bo;
    for (int p = 0; p < NPC; p++) w_bo.emplace_back(dev, PC_BYTES, kf.group_id(1 + p));
    xrt::bo acc_bo(dev, N * 4, kf.group_id(F_ACC));      // 前段寫、G1 讀（同一個 PC）
    xrt::bo y_bo(dev, N * 4, kg.group_id(2));            // G1 寫、後段讀（同一個 PC）
    xrt::bo ple_bo(dev, N * 4, ka.group_id(1));
    xrt::bo out_bo(dev, N * 2, ka.group_id(2));

    // ---- 權重：有打包檔就用，否則由邏輯陣列依同一規則打包（D7：NPC 改了要重新打包）----
    {
        const std::string pcdir = dir + (NPC == 32 ? "/plmp_bin_output" : "/plmp_bin_output_npc" + std::to_string(NPC));
        std::vector<int8_t> W;
        int from_file = 0;
        for (int p = 0; p < NPC; p++) {
            char name[64];
            snprintf(name, sizeof(name), "/plmp_weight_pc%02d.bin", p);
            std::vector<uint8_t> buf;
            if (file_exists(pcdir + name)) {
                buf = read_bin<uint8_t>(pcdir + name, PC_BYTES);
                from_file++;
            } else {
                if (W.empty()) {
                    printf("沒有 %s，改由邏輯陣列打包\n", (pcdir + name).c_str());
                    W = read_bin<int8_t>(dir + "/plmp_bin_output/plmp_weight_int8_logical.bin", (size_t)N * K);
                }
                buf.resize(PC_BYTES);
                for (int t = 0; t < LAYERS; t++)
                    for (int r = 0; r < CPP; r++) {
                        const size_t n = (size_t)t * DIM + p * CPP + r;
                        std::copy(&W[n * K], &W[n * K] + K, (int8_t *)&buf[((size_t)t * CPP + r) * K]);
                    }
            }
            w_bo[p].write(buf.data());
            w_bo[p].sync(XCL_BO_SYNC_BO_TO_DEVICE);
        }
        printf("權重寫入 HBM：%d 個 PC（%d 個來自打包檔）\n", NPC, from_file);
    }

    // ---- 測資 ----
    auto codes    = read_bin<int8_t>(dir + "/bdry/codes_int8.bin", (size_t)S * K);
    auto acc_gold = read_bin<int32_t>(dir + "/bdry/proj_acc_int32.bin", (size_t)S * N);
    auto tokq     = read_bin<uint32_t>(dir + "/bdry/tok_q_u32.bin", S);
    auto ids      = read_bin<int32_t>(dir + "/bdry/token_ids_i32.bin", S);
    auto ple      = read_bin<float>(dir + "/chain_data/ple_f32.bin", (size_t)S * N);
    auto out_gold = read_bin<int16_t>(dir + "/chain_data/out_golden_i16.bin", (size_t)S * N);
    auto y_csim   = read_bin<float>(dir + "/chain_data/csim_y_g1_f32.bin", (size_t)S * N);
    auto out_csim = read_bin<int16_t>(dir + "/chain_data/csim_out_i16.bin", (size_t)S * N);

    // run 物件：參數設好一次，之後每個 token 只換資料
    xrt::run rf(kf);
    rf.set_arg(0, codes_bo);
    for (int p = 0; p < NPC; p++) rf.set_arg(1 + p, w_bo[p]);
    rf.set_arg(F_ACC, acc_bo);
    xrt::run rg(kg);
    rg.set_arg(0, acc_bo);
    rg.set_arg(2, y_bo);
    xrt::run ra(ka);
    ra.set_arg(0, y_bo);
    ra.set_arg(1, ple_bo);
    ra.set_arg(2, out_bo);

    // 一個 token 的完整流程；t[] 回傳各段牆鐘時間（µs）
    std::vector<int16_t> out(N);
    auto one_token = [&](int s, double t[6]) {
        auto t0 = clk::now();
        codes_bo.write(&codes[(size_t)s * K]);  codes_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        ple_bo.write(&ple[(size_t)s * N]);      ple_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        t[0] = us_since(t0); t0 = clk::now();
        rf.start(); rf.wait();
        t[1] = us_since(t0); t0 = clk::now();
        rg.set_arg(1, tokq[s]);                 // D5：tok_q 走 AXI-Lite 純量
        rg.start(); rg.wait();
        t[2] = us_since(t0); t0 = clk::now();
        ra.start(); ra.wait();
        t[3] = us_since(t0); t0 = clk::now();
        out_bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE); out_bo.read(out.data());
        t[4] = us_since(t0);
        t[5] = t[0] + t[1] + t[2] + t[3] + t[4];
    };

    // ---- 第 1 部分：正確性 ----
    int fails = 0, warns = 0;
    long tot_gold_exact = 0, tot_csim_out = 0, tot_csim_y = 0;
    printf("\n[1] 正確性（5 個邊界 token）\n");
    printf("  %-8s | %-12s | %-16s | %-26s | %-16s | %s\n",
           "token", "(a) acc", "(b) y vs C-sim", "(c) INT16 vs golden", "INT16 vs C-sim", "結果");
    for (int s = 0; s < S; s++) {
        double t[6];
        one_token(s, t);
        std::vector<int32_t> acc(N);
        std::vector<float> y(N);
        acc_bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE); acc_bo.read(acc.data());
        y_bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);   y_bo.read(y.data());
        int bad_acc = 0, y_same = 0, g_exact = 0, maxd = 0, c_same = 0;
        bool nan = false;
        for (int n = 0; n < N; n++) {
            const size_t i = (size_t)s * N + n;
            if (acc[n] != acc_gold[i]) bad_acc++;
            if (std::isnan(y[n])) nan = true;
            if (std::memcmp(&y[n], &y_csim[i], 4) == 0) y_same++;
            int d = std::abs((int)out[n] - (int)out_gold[i]);
            if (d == 0) g_exact++;
            maxd = std::max(maxd, d);
            if (out[n] == out_csim[i]) c_same++;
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
        std::vector<double> T[6];
        for (int i = 0; i < R + 10; i++) {
            double t[6];
            one_token(i % S, t);
            if (i >= 10) for (int k = 0; k < 6; k++) T[k].push_back(t[k]);
        }
        const char *names[6] = {"寫入 碼+PLE（write+sync）", "前段 start→wait", "G1   start→wait",
                                "後段 start→wait", "讀回 INT16（sync+read）", "一個 token 合計"};
        printf("  %-28s %10s %10s %10s\n", "項目", "中位數", "p99", "最小");
        for (int k = 0; k < 6; k++) {
            Stat st = stat_of(T[k]);
            printf("  %-28s %10.1f %10.1f %10.1f\n", names[k], st.med, st.p99, st.mn);
        }
        if (B > 0) {
            // 背靠背：B 個 run 一起送再一起等 → 平均 ≈ kernel 本身執行時間
            auto back_to_back = [&](xrt::kernel &k, auto setup) {
                std::vector<xrt::run> runs;
                for (int i = 0; i < B; i++) { runs.emplace_back(k); setup(runs.back()); }
                auto t0 = clk::now();
                for (auto &r : runs) r.start();
                for (auto &r : runs) r.wait();
                return us_since(t0) / B;
            };
            codes_bo.write(&codes[0]); codes_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            ple_bo.write(&ple[0]);     ple_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            double bf = back_to_back(kf, [&](xrt::run &r) {
                r.set_arg(0, codes_bo); for (int p = 0; p < NPC; p++) r.set_arg(1 + p, w_bo[p]); r.set_arg(F_ACC, acc_bo); });
            double bg = back_to_back(kg, [&](xrt::run &r) { r.set_arg(0, acc_bo); r.set_arg(1, tokq[0]); r.set_arg(2, y_bo); });
            double ba = back_to_back(ka, [&](xrt::run &r) { r.set_arg(0, y_bo); r.set_arg(1, ple_bo); r.set_arg(2, out_bo); });
            double sf = stat_of(T[1]).med, sg = stat_of(T[2]).med, sa = stat_of(T[3]).med;
            printf("\n  %-10s %14s %18s %16s\n", "kernel", "單次(中位數)", "背靠背平均(≈執行)", "XRT 開銷/次");
            printf("  %-10s %14.1f %18.1f %16.1f\n", "前段", sf, bf, sf - bf);
            printf("  %-10s %14.1f %18.1f %16.1f\n", "G1", sg, bg, sg - bg);
            printf("  %-10s %14.1f %18.1f %16.1f\n", "後段", sa, ba, sa - ba);
            printf("  三個 kernel 的 XRT 開銷合計 ≈ %.1f µs / token；完整一個 token ≈ %.1f µs（中位數）\n",
                   (sf - bf) + (sg - bg) + (sa - ba), stat_of(T[5]).med);
        }
    }

    printf("\n=== %s ===\n", fails == 0 ? "正確性全部 PASS" : "正確性有 FAIL");
    return fails == 0 ? 0 : 1;
}
