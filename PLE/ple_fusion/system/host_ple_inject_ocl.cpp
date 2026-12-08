// =====================================================================
// host_ple_inject_ocl.cpp — 注入 kernel（RMSNorm 同學的 ple_inject_hls）併進 PLE xclbin 後的驗證 Host
// =====================================================================
// 不改 host_ple_ocl.cpp（PLE 單獨驗證用，保持能單獨跑）。kernel 原始碼是同學的，一行都不改。
//
// 用法：[INJ_MODE=dump|chain] host_ple_inject Xilinx <device 名稱> <ple.xclbin> [ple 根目錄]
//   ple 根目錄：預設 ../../..（在 ple_fusion/system/build_*_inj/ 裡執行時），底下要有
//     inj_dump/                     inject_h_int32.bin [35][124][1536]、inject_pli_int16.bin [35][124][256]、
//                                   inject_acc_p_int32.bin [35][124][1536]
//     ple_inject_bin_output_npc2/   ple_{gate_w,proj_w,gate_msh}_pc0{0,1}.bin（原檔，原樣放進 buffer）
//     （chain 模式另外要）inj_chain/  codes_int8 / tok_q_u32 / proj_acc_int32 / ple_f32 / out_golden_i16（124 個 token）
//                         ple_fusion/plmp_bin_output/plmp_weight_int8_logical.bin（前段權重，依 NPC 打包）
//   環境變數：
//     INJ_MODE=dump（預設，步驟 1）| chain（步驟 2）
//     INJ_TOKENS=N        只跑前 N 個 token（預設：hw / sw_emu 124，hw_emu 1）
//     INJ_LAYERS=a,b,c    只跑這幾層（預設：hw / sw_emu 全部 35 層，hw_emu 0,17,34）
//
// 步驟 1（INJ_MODE=dump）：h、pli 都用 dump，acc_p 和 inject_acc_p_int32.bin 逐值比對（必須 0 不一致）
//   pli：把 dump 的 [35][t][256] 組成單一 token 的 [35][256]，由 Host 寫進 out_b
// 步驟 2（INJ_MODE=chain）：PLE 融合模組真的跑 → out_b → 注入直接讀同一塊 out_b（Host 不寫 out_b）
//   每個 token：前段 → G1 → 後段（同 host_ple_ocl.cpp），再 35 層注入（h 仍用 dump）
//   Host 檢查：前段 acc vs inj_chain/proj_acc_int32.bin 逐值相同；out_b vs out_golden_i16 |差| ≤ 1 LSB
//   注入的答案要用「實際的 out_b」重算，所以 Host 把 out_b 和 acc_p 存檔，回本機用 check_inj_chain.py 比對：
//     chain_out_i16.bin     int16 [T][35][256]
//     chain_acc_p_int32.bin int32 [T][層數][1536]（層的順序見 chain_run_info.txt）
//     chain_run_info.txt    T 與層的清單
// 上板另外量：每次呼叫的 event 時間（START→END）、DDR[1] 讀取頻寬（注入每次讀 795,136 B）
// kernel 參數順序：
//   ple_inject_hls(h, pli, gate_w0, gate_w1, proj_w0, proj_w1, gate_msh0, gate_msh1, layer, acc_p)
//   ple_proj_top(codes, w0..w{NPC-1}, acc)；per_layer_projection_norm_hls(acc, tok_q, y)；ple_add_top(norm, ple, out)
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
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef PROJ_NPC
#define PROJ_NPC 2
#endif
static const int L = 35, S_ALL = 124, D = 1536, G = 256;
static const int K = 1536, N = L * G;                                // PLE：輸入 1536、輸出 8960
static const int NPC = PROJ_NPC, CPP = G / PROJ_NPC;
static const size_t PC_BYTES  = (size_t)L * CPP * K;                // 前段每個權重 port
static const size_t W_BYTES   = 6881280;   // 注入每個 gate / proj 打包檔（35 × 196,608）
static const size_t MSH_BYTES = 35840;     // 注入每個 msh 打包檔（35 × 1,024）
static const double READ_BYTES_PER_CALL = 795136.0;   // 同學 cosim m_axi trace 量到的注入每次讀取量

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

template <typename T>
static void write_bin(const std::string &path, const std::vector<T> &v)
{
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(T));
    if (!f) { fprintf(stderr, "[ERR] 寫不出 %s\n", path.c_str()); exit(2); }
}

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
    exit(2);
}

static double kernel_us(const cl::Event &e)
{
    return (e.getProfilingInfo<CL_PROFILING_COMMAND_END>() - e.getProfilingInfo<CL_PROFILING_COMMAND_START>()) / 1000.0;
}

static double median(std::vector<double> v)
{
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static std::vector<int> parse_layers(const char *s)
{
    std::vector<int> v;
    std::stringstream ss(s);
    std::string x;
    while (std::getline(ss, x, ',')) {
        int l = atoi(x.c_str());
        if (l < 0 || l >= L) { fprintf(stderr, "[ERR] INJ_LAYERS 裡的 %d 不在 0..34\n", l); exit(1); }
        v.push_back(l);
    }
    return v;
}

static int run(int argc, char **argv)
{
    if (argc < 4) {
        printf("用法：[INJ_MODE=dump|chain] %s Xilinx <device 名稱> <ple.xclbin> [ple 根目錄，預設 ../../..]\n", argv[0]);
        return 1;
    }
    const std::string vendor = argv[1], dev_name = argv[2], xclbin = argv[3];
    const std::string root = argc > 4 ? argv[4] : "../../..";
    const std::string dump = root + "/inj_dump", wdir = root + "/ple_inject_bin_output_npc2";
    const std::string chdir = root + "/inj_chain", fusion = root + "/ple_fusion";
    const char *emu_env = getenv("XCL_EMULATION_MODE");
    const std::string emu = emu_env ? emu_env : "";
    const bool is_emu = !emu.empty(), is_hwemu = (emu == "hw_emu");
    const std::string mode = getenv("INJ_MODE") ? getenv("INJ_MODE") : "dump";
    if (mode != "dump" && mode != "chain") { fprintf(stderr, "[ERR] INJ_MODE 只能是 dump 或 chain\n"); return 1; }
    const bool chain = (mode == "chain");

    const char *tok_env = getenv("INJ_TOKENS");
    const int T = std::max(1, std::min(S_ALL, tok_env ? atoi(tok_env) : (is_hwemu ? 1 : S_ALL)));
    std::vector<int> layers;
    if (getenv("INJ_LAYERS")) layers = parse_layers(getenv("INJ_LAYERS"));
    else if (is_hwemu) layers = {0, 17, 34};
    else for (int l = 0; l < L; l++) layers.push_back(l);
    const int NL = (int)layers.size();
    printf("=== 注入驗證 Host（OpenCL）：%s、模式 %s、%d 個 token × %d 層%s ===\n",
           chain ? "步驟 2 chain（PLE → out_b → 注入）" : "步驟 1 dump（pli 用 dump）",
           is_emu ? emu.c_str() : "hw（上板）", T, NL, (chain ? "（前段 NPC=" + std::to_string(NPC) + "）" : std::string()).c_str());

    cl::Device dev = find_device(vendor, dev_name);
    printf("裝置：%s\n", dev.getInfo<CL_DEVICE_NAME>().c_str());
    cl::Context ctx(dev);
    cl::CommandQueue q(ctx, dev, CL_QUEUE_PROFILING_ENABLE);   // in-order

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
    cl::Kernel ki(prog, "ple_inject_hls");

    // ---- 注入的 buffer ----
    int32_t *h_h   = (int32_t *)aligned_buf((size_t)D * 4);
    int16_t *h_out = (int16_t *)aligned_buf((size_t)N * 2);   // out_b：per_layer_inputs [35][256]
    int32_t *h_accp = (int32_t *)aligned_buf((size_t)D * 4);
    const char *wname[6] = {"ple_gate_w_pc00.bin", "ple_gate_w_pc01.bin", "ple_proj_w_pc00.bin",
                            "ple_proj_w_pc01.bin", "ple_gate_msh_pc00.bin", "ple_gate_msh_pc01.bin"};
    const size_t wsize[6] = {W_BYTES, W_BYTES, W_BYTES, W_BYTES, MSH_BYTES, MSH_BYTES};
    std::vector<uint8_t *> h_iw(6);
    for (int i = 0; i < 6; i++) h_iw[i] = (uint8_t *)aligned_buf(wsize[i]);
    cl::Buffer h_b   (ctx, CL_MEM_USE_HOST_PTR | CL_MEM_READ_ONLY,  (size_t)D * 4, h_h);
    cl::Buffer out_b (ctx, CL_MEM_USE_HOST_PTR | CL_MEM_READ_WRITE, (size_t)N * 2, h_out);
    cl::Buffer accp_b(ctx, CL_MEM_USE_HOST_PTR | CL_MEM_WRITE_ONLY, (size_t)D * 4, h_accp);
    std::vector<cl::Buffer> iw_b;
    for (int i = 0; i < 6; i++) iw_b.emplace_back(ctx, CL_MEM_USE_HOST_PTR | CL_MEM_READ_ONLY, wsize[i], h_iw[i]);

    // ---- PLE 的 buffer（chain 模式才用，但一律建立；不執行就不影響）----
    int8_t  *h_codes = (int8_t *)aligned_buf(K);
    int32_t *h_acc   = (int32_t *)aligned_buf((size_t)N * 4);
    float   *h_y     = (float *)aligned_buf((size_t)N * 4);
    float   *h_ple   = (float *)aligned_buf((size_t)N * 4);
    std::vector<uint8_t *> h_fw(NPC);
    for (int p = 0; p < NPC; p++) h_fw[p] = (uint8_t *)aligned_buf(PC_BYTES);
    cl::Buffer codes_b(ctx, CL_MEM_USE_HOST_PTR | CL_MEM_READ_ONLY,  (size_t)K, h_codes);
    cl::Buffer acc_b  (ctx, CL_MEM_USE_HOST_PTR | CL_MEM_READ_WRITE, (size_t)N * 4, h_acc);
    cl::Buffer y_b    (ctx, CL_MEM_USE_HOST_PTR | CL_MEM_READ_WRITE, (size_t)N * 4, h_y);
    cl::Buffer ple_b  (ctx, CL_MEM_USE_HOST_PTR | CL_MEM_READ_ONLY,  (size_t)N * 4, h_ple);
    std::vector<cl::Buffer> fw_b;
    for (int p = 0; p < NPC; p++) fw_b.emplace_back(ctx, CL_MEM_USE_HOST_PTR | CL_MEM_READ_ONLY, PC_BYTES, h_fw[p]);

    // 先 setArg（XRT 依 sp= 決定 buffer 放哪個 bank），再搬資料。
    // out_b 同時給 ple_add_top（寫）和注入 kernel（讀）：兩邊 port 都接 DDR[1]，這一步不報錯就代表共用可行
    kf.setArg(0, codes_b);
    for (int p = 0; p < NPC; p++) kf.setArg(1 + p, fw_b[p]);
    kf.setArg(1 + NPC, acc_b);
    kg.setArg(0, acc_b);
    kg.setArg(1, (cl_uint)0);
    kg.setArg(2, y_b);
    ka.setArg(0, y_b);
    ka.setArg(1, ple_b);
    ka.setArg(2, out_b);
    ki.setArg(0, h_b);
    ki.setArg(1, out_b);
    for (int i = 0; i < 6; i++) ki.setArg(2 + i, iw_b[i]);   // gate_w0, gate_w1, proj_w0, proj_w1, gate_msh0, gate_msh1
    ki.setArg(8, (cl_int)0);
    ki.setArg(9, accp_b);
    printf("setArg 完成：out_b 同時接 ple_add_top_1.out 與 ple_inject_hls_1.pli\n");

    // ---- 注入權重：6 個原檔原樣寫入（約 27.6 MB，只載一次）----
    {
        size_t tot = 0;
        for (int i = 0; i < 6; i++) {
            auto v = read_bin<uint8_t>(wdir + "/" + wname[i], wsize[i]);
            memcpy(h_iw[i], v.data(), wsize[i]);
            tot += wsize[i];
        }
        std::vector<cl::Memory> wm(iw_b.begin(), iw_b.end());
        auto t0 = clk::now();
        q.enqueueMigrateMemObjects(wm, 0);
        q.finish();
        printf("注入權重寫入 DDR[1]：6 個檔，共 %zu bytes（%.1f ms）\n", tot, us_since(t0) / 1000.0);
    }

    // ---- 前段權重（chain 模式）：由邏輯陣列依 NPC 打包，規則同 host_ple_ocl.cpp ----
    if (chain) {
        auto W = read_bin<int8_t>(fusion + "/plmp_bin_output/plmp_weight_int8_logical.bin", (size_t)N * K);
        for (int p = 0; p < NPC; p++)
            for (int t = 0; t < L; t++)
                for (int r = 0; r < CPP; r++) {
                    const size_t n = (size_t)t * G + p * CPP + r;
                    memcpy(&h_fw[p][((size_t)t * CPP + r) * K], &W[n * K], K);
                }
        std::vector<cl::Memory> wm(fw_b.begin(), fw_b.end());
        q.enqueueMigrateMemObjects(wm, 0);
        q.finish();
        printf("PLE 前段權重寫入 DDR[1]：%d 個 port，各 %zu bytes\n", NPC, PC_BYTES);
    }

    // ---- 測資 ----
    auto h_all = read_bin<int32_t>(dump + "/inject_h_int32.bin", (size_t)L * S_ALL * D);
    std::vector<int16_t> pli_all;
    std::vector<int32_t> accp_gold, cacc_gold;
    std::vector<int8_t> c_codes;
    std::vector<uint32_t> c_tokq;
    std::vector<float> c_ple;
    std::vector<int16_t> c_outg;
    if (chain) {
        c_codes   = read_bin<int8_t>(chdir + "/codes_int8.bin", (size_t)S_ALL * K);
        c_tokq    = read_bin<uint32_t>(chdir + "/tok_q_u32.bin", S_ALL);
        cacc_gold = read_bin<int32_t>(chdir + "/proj_acc_int32.bin", (size_t)S_ALL * N);
        c_ple     = read_bin<float>(chdir + "/ple_f32.bin", (size_t)S_ALL * N);
        c_outg    = read_bin<int16_t>(chdir + "/out_golden_i16.bin", (size_t)S_ALL * N);
    } else {
        pli_all   = read_bin<int16_t>(dump + "/inject_pli_int16.bin", (size_t)L * S_ALL * G);
        accp_gold = read_bin<int32_t>(dump + "/inject_acc_p_int32.bin", (size_t)L * S_ALL * D);
    }

    // ---- 執行與檢查 ----
    long calls = 0, bad_calls = 0, bad_vals = 0;
    long front_bad = 0, out_exact = 0, out_gt1 = 0;
    int shown = 0;
    std::vector<double> ev_inj, ev_f, ev_g, ev_a;
    std::vector<long> bad_per_layer(L, 0);
    std::vector<int16_t> sav_out;
    std::vector<int32_t> sav_accp;
    if (chain) { sav_out.resize((size_t)T * N); sav_accp.resize((size_t)T * NL * D); }

    for (int t = 0; t < T; t++) {
        if (chain) {
            // PLE 融合模組：前段 → G1 → 後段，後段把 INT16 寫進 out_b（Host 不碰 out_b 的裝置端內容）
            memcpy(h_codes, &c_codes[(size_t)t * K], K);
            memcpy(h_ple, &c_ple[(size_t)t * N], (size_t)N * 4);
            q.enqueueMigrateMemObjects({codes_b, ple_b}, 0);
            kg.setArg(1, (cl_uint)c_tokq[t]);
            cl::Event e3[3];
            q.enqueueTask(kf, nullptr, &e3[0]);
            q.enqueueTask(kg, nullptr, &e3[1]);
            q.enqueueTask(ka, nullptr, &e3[2]);
            q.enqueueMigrateMemObjects({acc_b, out_b}, CL_MIGRATE_MEM_OBJECT_HOST);   // 只讀回檢查（裝置→Host）
            q.finish();
            ev_f.push_back(kernel_us(e3[0])); ev_g.push_back(kernel_us(e3[1])); ev_a.push_back(kernel_us(e3[2]));
            for (int i = 0; i < N; i++)
                if (h_acc[i] != cacc_gold[(size_t)t * N + i]) {
                    if (front_bad < 5) printf("  [前段不一致] token %d index %d：硬體 %d，答案 %d\n", t, i, h_acc[i], cacc_gold[(size_t)t * N + i]);
                    front_bad++;
                }
            for (int i = 0; i < N; i++) {
                const int d = abs((int)h_out[i] - (int)c_outg[(size_t)t * N + i]);
                if (d == 0) out_exact++;
                if (d > 1) {
                    if (out_gt1 < 5) printf("  [out 差 >1] token %d index %d：硬體 %d，答案 %d\n", t, i, h_out[i], c_outg[(size_t)t * N + i]);
                    out_gt1++;
                }
            }
            memcpy(&sav_out[(size_t)t * N], h_out, (size_t)N * 2);
        } else {
            for (int l = 0; l < L; l++) memcpy(&h_out[l * G], &pli_all[((size_t)l * S_ALL + t) * G], G * 2);
            q.enqueueMigrateMemObjects({out_b}, 0);
            q.finish();
        }
        for (int li = 0; li < NL; li++) {
            const int l = layers[li];
            memcpy(h_h, &h_all[((size_t)l * S_ALL + t) * D], (size_t)D * 4);
            q.enqueueMigrateMemObjects({h_b}, 0);
            ki.setArg(8, (cl_int)l);
            cl::Event ev;
            q.enqueueTask(ki, nullptr, &ev);
            q.enqueueMigrateMemObjects({accp_b}, CL_MIGRATE_MEM_OBJECT_HOST);
            q.finish();
            ev_inj.push_back(kernel_us(ev));
            calls++;
            if (chain) {
                memcpy(&sav_accp[((size_t)t * NL + li) * D], h_accp, (size_t)D * 4);
                continue;
            }
            const int32_t *gold = &accp_gold[((size_t)l * S_ALL + t) * D];
            int nb = 0;
            for (int n = 0; n < D; n++)
                if (h_accp[n] != gold[n]) {
                    if (shown < 10) { printf("  [不一致] 層 %d token %d index %d：硬體 %d，答案 %d\n", l, t, n, h_accp[n], gold[n]); shown++; }
                    nb++;
                }
            if (nb) { bad_calls++; bad_vals += nb; bad_per_layer[l]++; }
        }
        if (is_emu) printf("  token %d 完成（%d 層）\n", t, NL);
    }

    bool pass;
    if (chain) {
        write_bin("chain_out_i16.bin", sav_out);
        write_bin("chain_acc_p_int32.bin", sav_accp);
        {
            std::ofstream f("chain_run_info.txt");
            f << "T " << T << "\nlayers";
            for (int l : layers) f << " " << l;
            f << "\n";
        }
        printf("\n[正確性 PLE 端] 前段 acc 不一致 %ld 個（%d token × 8960）→ %s\n", front_bad, T, front_bad == 0 ? "PASS（逐值相同）" : "FAIL");
        printf("[正確性 PLE 端] out_b vs out_golden：逐值相同 %ld / %ld，|差| > 1 的 %ld 個 → %s\n",
               out_exact, (long)T * N, out_gt1, out_gt1 == 0 ? "PASS（≤ 1 LSB）" : "FAIL");
        printf("[注入] %ld 次呼叫完成；acc_p 的答案要用實際 out_b 重算，請把下面 3 個檔下載回本機跑 check_inj_chain.py：\n", calls);
        printf("  chain_out_i16.bin、chain_acc_p_int32.bin、chain_run_info.txt\n");
        pass = (front_bad == 0 && out_gt1 == 0);
    } else {
        printf("\n[正確性] %ld 次呼叫（%d token × %d 層），acc_p 不一致：%ld 次呼叫、%ld 個值 → %s\n",
               calls, T, NL, bad_calls, bad_vals, bad_vals == 0 ? "PASS（逐值相同）" : "FAIL");
        if (bad_vals) {
            printf("  不一致的層（次數）：");
            for (int l = 0; l < L; l++) if (bad_per_layer[l]) printf("%d(%ld) ", l, bad_per_layer[l]);
            printf("\n  請把上面的輸出整段貼回來\n");
        }
        pass = (bad_vals == 0);
    }

    // ---- 時間（只有上板才有意義）----
    if (!is_emu && !ev_inj.empty()) {
        std::vector<double> s = ev_inj;
        std::sort(s.begin(), s.end());
        const double med = s[s.size() / 2];
        printf("\n[時間] 注入每次呼叫 event START→END（%zu 次）：中位數 %.1f µs、最小 %.1f、最大 %.1f\n", s.size(), med, s.front(), s.back());
        printf("  DDR[1] 有效讀取頻寬（795,136 B ÷ 中位數）≈ %.2f GB/s\n", READ_BYTES_PER_CALL / med / 1000.0);
        printf("  注入 35 層 / token（中位數 × 35）≈ %.1f µs\n", med * 35);
        if (chain) {
            const double f = median(ev_f), g = median(ev_g), a = median(ev_a);
            printf("  PLE 融合 event 中位數：前段 %.1f、G1 %.1f、後段 %.1f µs，合計 %.1f µs\n", f, g, a, f + g + a);
            printf("  PLE + 注入 35 層 ≈ %.1f µs / token（只算 kernel 時間，不含 XRT 開銷）\n", f + g + a + med * 35);
        }
        const int REP = 20;
        std::vector<double> b2b;
        for (int r = 0; r < REP; r++) {
            auto t0 = clk::now();
            for (int l = 0; l < L; l++) { ki.setArg(8, (cl_int)l); q.enqueueTask(ki); }
            q.finish();
            b2b.push_back(us_since(t0));
        }
        const double bm = median(b2b);
        printf("  注入 35 層背靠背（排進 queue 再一次 finish，%d 次）：中位數 %.1f µs / token（每層平均 %.1f µs，含 XRT 開銷）\n", REP, bm, bm / 35);
    }

    printf("\n=== %s ===\n", pass ? (chain ? "chain PLE 端 PASS（注入請跑 check_inj_chain.py）" : "注入驗證 PASS")
                                   : (chain ? "chain FAIL" : "注入驗證 FAIL"));
    return pass ? 0 : 1;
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
