// =====================================================================
// host_ple_branch_ocl.cpp — 第二包（residual_addA / post_per_layer_input_norm_hls(#8) / residual_addB）
//                           併進 PLE + 注入 xclbin 後的驗證 Host
// =====================================================================
// 不改 host_ple_ocl.cpp / host_ple_inject_ocl.cpp。kernel 原始碼是同學的，一行都不改。
//
// 用法：[BR_MODE=vec|inj|chain] host_ple_branch Xilinx <device 名稱> <ple.xclbin> [ple 根目錄，預設 ../../..]
//   ple 根目錄底下要有：
//     handoff_tingci/stage2_ple_branch/data/ple_branch_vectors.bin      （同學的測資，140 筆 = 35 層 × token 0、1、62、123）
//     handoff_tingci/stage2_ple_branch/data/addA_hasmlp_vectors_subset.bin（同學的測資，455 筆）
//     （inj 模式另外要）inj_dump/、ple_inject_bin_output_npc2/（同 host_ple_inject）
//   環境變數：
//     BR_MODE=vec（預設）| inj | chain
//     BR_CASES=N   每組測資只跑 N 筆（平均抽樣；預設 hw / sw_emu 全部，hw_emu 6）
//
// BR_MODE=vec：只測第二包三個 kernel，答案是同學給的測資（和他的 C-sim tb 同一份、同一種比法）
//   [A] ple_branch_vectors：acc_p → #8 → ple，再 addB(acc2, #8 的實際輸出) → r_out；ple、r_out 都要逐值相同
//   [B] addA_hasmlp_vectors：addA(has_mlp=0) → acc1、addA(has_mlp=1) → acc2、addB(acc2, ple 或全 0) → r_out；三者逐值相同
// BR_MODE=inj：注入 → #8 → addB 真的串在一起（buffer 共用，Host 中間不碰）
//   acc2_b = 注入的 h = addB 的 acc2（同一個 cl::Buffer）；accp_b = 注入的 acc_p = #8 的輸入；ple_b = #8 的輸出 = addB 的 ple
//   h 用 dump（= 測資的 acc2）、pli 用 dump；acc_p 對 dump、ple / r_out 對 ple_branch_vectors，全部逐值相同
//   （acc2 不經過 addA：沒有同一批 token 的 r_in / attn / mlp，見同學 README）
// BR_MODE=chain：addA → 注入 → #8 → addB 四個全部串在一起（2026-11-29，測 addA.tap_out 直接當注入的 h）
//   測資沒有同一批 token 的 r_in / attn / mlp，所以把測資的 acc2 拆成 r_in（INT16 範圍）+ attn + mlp（各 24 bit 範圍），
//   addA(has_mlp=1) 是單純相加（r + attn + mlp，不飽和），加回來剛好等於 acc2；下游（注入 / #8 / addB）是真的資料。
//   acc2_b 先填垃圾值再跑，確保注入讀到的 h 是 addA 這次寫的；tap_out 要「32-bit 原值」= 測資 acc2（不做符號擴展再比）。
// 另外檢查：kernel 寫出的 ap_int<24>（ple）/ ap_int<26>（tap_out）在 32-bit 欄位裡「上面的 bit 有沒有符號擴展」。
//   注入 kernel 把 h 當 int32_t 讀，所以之後 addA → 注入直接串時，tap_out 必須是符號擴展過的 int32。
// 和 MLP 合併的 xclbin（2026-12-11）：addA 有兩個 CU，接不同記憶體 →
//   residual_addA_1（has_mlp=0）：tap_out = acc1 → PLRAM[0]；residual_addA_2（has_mlp=1）：tap_out = acc2 → PLRAM[5]
//   程式先試著開 "residual_addA:{residual_addA_2}"：開得到 = 合併版，has_mlp=0 用 addA_1（寫 acc1_b）、has_mlp=1 用 addA_2（寫 acc2_b）；
//   開不到 = 舊的 PLE xclbin（只有一個 CU），兩種都用同一個 CU（行為和以前相同，只是 acc1 改寫到另一塊 buffer）。
//   其他 buffer 放哪個 bank 由 XRT 依 sp= 決定（setArg 時），Host 不用寫死。
// kernel 參數順序（取自原始碼）：
//   residual_addA(r_in, attn, mlp, has_mlp, tap_out)
//   residual_addB(acc2, ple, layer_idx, r_out)
//   post_per_layer_input_norm_hls(per_layer_proj_mac_out, layer_idx, y_out)
//   ple_inject_hls(h, pli, gate_w0, gate_w1, proj_w0, proj_w1, gate_msh0, gate_msh1, layer, acc_p)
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
#include <string>
#include <vector>

static const int L = 35, S_ALL = 124, D = 1536, G = 256, N = L * G;
static const size_t W_BYTES = 6881280, MSH_BYTES = 35840;   // 注入權重打包檔（同 host_ple_inject）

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

// 時間明細：次數、第 1 次、第 2~6 次、最小、最大（回答「第一次和後面一樣嗎」）
static void time_detail(const char *name, const std::vector<double> &v)
{
    if (v.empty()) return;
    const auto mm = std::minmax_element(v.begin(), v.end());
    printf("    %-6s %3zu 次：第 1 次 %.1f µs；第 2~6 次", name, v.size(), v[0]);
    for (size_t i = 1; i < v.size() && i < 6; i++) printf(" %.1f", v[i]);
    printf("；最小 %.1f、最大 %.1f µs\n", *mm.first, *mm.second);
}

// 32-bit 欄位裡的 bits 位元有號數 → 符號擴展後的值
static int32_t sext(uint32_t raw, int bits)
{
    const uint32_t m = 1u << (bits - 1);
    raw &= (bits == 32) ? 0xFFFFFFFFu : ((1u << bits) - 1);
    return (int32_t)((raw ^ m) - m);
}

// 從 n 筆裡平均抽 k 筆（k >= n 就全部）
static std::vector<int> pick(int n, int k)
{
    std::vector<int> v;
    if (k >= n) { for (int i = 0; i < n; i++) v.push_back(i); return v; }
    for (int i = 0; i < k; i++) v.push_back(k == 1 ? 0 : (int)((long)i * (n - 1) / (k - 1)));
    return v;
}

// ---- 同學的測資 ----
struct BrCase { int32_t layer, token; std::vector<int32_t> acc2, accp, ple; std::vector<int16_t> rout; };
struct AaCase { int32_t cat, layer, has_ple; std::vector<int16_t> r; std::vector<int32_t> a, m, p, e1, e2; std::vector<int16_t> y; };

static std::vector<BrCase> load_br(const std::string &path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "[ERR] 打不開 %s\n", path.c_str()); exit(2); }
    char magic[8]; int32_t n = 0;
    f.read(magic, 8); f.read((char *)&n, 4);
    if (!f || memcmp(magic, "PLEBR001", 8) != 0 || n <= 0) { fprintf(stderr, "[ERR] %s 格式錯誤\n", path.c_str()); exit(2); }
    std::vector<BrCase> v(n);
    for (auto &c : v) {
        c.acc2.resize(D); c.accp.resize(D); c.ple.resize(D); c.rout.resize(D);
        f.read((char *)&c.layer, 4); f.read((char *)&c.token, 4);
        f.read((char *)c.acc2.data(), 4 * D); f.read((char *)c.accp.data(), 4 * D);
        f.read((char *)c.ple.data(), 4 * D);  f.read((char *)c.rout.data(), 2 * D);
        if (!f || c.layer < 0 || c.layer >= L || c.token < 0 || c.token >= S_ALL) { fprintf(stderr, "[ERR] %s 讀取失敗\n", path.c_str()); exit(2); }
    }
    return v;
}

static std::vector<AaCase> load_aa(const std::string &path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "[ERR] 打不開 %s\n", path.c_str()); exit(2); }
    char magic[8]; int32_t n = 0;
    f.read(magic, 8); f.read((char *)&n, 4);
    if (!f || memcmp(magic, "ADDAHM01", 8) != 0 || n <= 0) { fprintf(stderr, "[ERR] %s 格式錯誤\n", path.c_str()); exit(2); }
    std::vector<AaCase> v(n);
    for (auto &c : v) {
        c.r.resize(D); c.a.resize(D); c.m.resize(D); c.p.resize(D); c.e1.resize(D); c.e2.resize(D); c.y.resize(D);
        int32_t h[3];
        f.read((char *)h, 12);
        c.cat = h[0]; c.layer = h[1]; c.has_ple = h[2];
        f.read((char *)c.r.data(), 2 * D);
        f.read((char *)c.a.data(), 4 * D); f.read((char *)c.m.data(), 4 * D); f.read((char *)c.p.data(), 4 * D);
        f.read((char *)c.e1.data(), 4 * D); f.read((char *)c.e2.data(), 4 * D);
        f.read((char *)c.y.data(), 2 * D);
        if (!f) { fprintf(stderr, "[ERR] %s 讀取失敗\n", path.c_str()); exit(2); }
    }
    return v;
}

static int run(int argc, char **argv)
{
    if (argc < 4) {
        printf("用法：[BR_MODE=vec|inj|chain] %s Xilinx <device 名稱> <ple.xclbin> [ple 根目錄，預設 ../../..]\n", argv[0]);
        return 1;
    }
    const std::string vendor = argv[1], dev_name = argv[2], xclbin = argv[3];
    const std::string root = argc > 4 ? argv[4] : "../../..";
    const std::string vdir = root + "/handoff_tingci/stage2_ple_branch/data";
    const std::string dump = root + "/inj_dump", wdir = root + "/ple_inject_bin_output_npc2";
    const char *emu_env = getenv("XCL_EMULATION_MODE");
    const std::string emu = emu_env ? emu_env : "";
    const bool is_emu = !emu.empty(), is_hwemu = (emu == "hw_emu");
    const std::string mode = getenv("BR_MODE") ? getenv("BR_MODE") : "vec";
    if (mode != "vec" && mode != "inj" && mode != "chain") { fprintf(stderr, "[ERR] BR_MODE 只能是 vec、inj 或 chain\n"); return 1; }
    const bool chain = (mode == "chain");
    const bool inj = (mode == "inj") || chain;   // chain 也要注入權重、dump 核對
    const int KC = getenv("BR_CASES") ? std::max(1, atoi(getenv("BR_CASES"))) : (is_hwemu ? 6 : 1 << 30);

    auto br = load_br(vdir + "/ple_branch_vectors.bin");
    std::vector<AaCase> aa;
    if (!inj) aa = load_aa(vdir + "/addA_hasmlp_vectors_subset.bin");
    const auto sel_br = pick((int)br.size(), KC);
    const auto sel_aa = pick((int)aa.size(), KC);
    printf("=== 第二包驗證 Host（OpenCL）：%s、模式 %s ===\n",
           chain ? "chain（addA → 注入 → #8 → addB 串接）" : inj ? "inj（注入 → #8 → addB 串接）" : "vec（addA / #8 / addB，同學的測資）",
           is_emu ? emu.c_str() : "hw（上板）");
    if (inj) printf("測資：ple_branch_vectors %zu / %zu 筆\n", sel_br.size(), br.size());
    else     printf("測資：ple_branch_vectors %zu / %zu 筆、addA_hasmlp %zu / %zu 筆\n", sel_br.size(), br.size(), sel_aa.size(), aa.size());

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
    // addA：合併版有兩個 CU（has_mlp=0 → addA_1、has_mlp=1 → addA_2），舊版只有一個
    cl::Kernel kA0, kA1;   // kA0：has_mlp=0；kA1：has_mlp=1
    bool two_adda = true;
    try {
        kA1 = cl::Kernel(prog, "residual_addA:{residual_addA_2}");
        kA0 = cl::Kernel(prog, "residual_addA:{residual_addA_1}");
    } catch (const cl::Error &) {
        two_adda = false;
        kA0 = cl::Kernel(prog, "residual_addA");
        kA1 = cl::Kernel(prog, "residual_addA");
    }
    printf("addA：%s\n", two_adda ? "兩個 CU（合併版）：has_mlp=0 → residual_addA_1、has_mlp=1 → residual_addA_2"
                                  : "一個 CU（舊的 PLE xclbin），has_mlp=0 / 1 都用它");
    cl::Kernel kB(prog, "residual_addB");
    cl::Kernel k8(prog, "post_per_layer_input_norm_hls");
    cl::Kernel ki(prog, "ple_inject_hls");

    // ---- buffer ----
    int16_t  *h_rin  = (int16_t *)aligned_buf((size_t)D * 2);
    int32_t  *h_attn = (int32_t *)aligned_buf((size_t)D * 4);
    int32_t  *h_mlp  = (int32_t *)aligned_buf((size_t)D * 4);
    uint32_t *h_acc1 = (uint32_t *)aligned_buf((size_t)D * 4);   // addA(has_mlp=0).tap_out = acc1
    uint32_t *h_acc2 = (uint32_t *)aligned_buf((size_t)D * 4);   // addA(has_mlp=1).tap_out = 注入.h = addB.acc2
    int32_t  *h_accp = (int32_t *)aligned_buf((size_t)D * 4);    // 注入.acc_p = #8 輸入
    uint32_t *h_ple  = (uint32_t *)aligned_buf((size_t)D * 4);   // #8.y_out = addB.ple
    int16_t  *h_rout = (int16_t *)aligned_buf((size_t)D * 2);
    int16_t  *h_out  = (int16_t *)aligned_buf((size_t)N * 2);    // 注入.pli
    const auto RW = CL_MEM_USE_HOST_PTR | CL_MEM_READ_WRITE;
    cl::Buffer rin_b (ctx, RW, (size_t)D * 2, h_rin);
    cl::Buffer attn_b(ctx, RW, (size_t)D * 4, h_attn);
    cl::Buffer mlp_b (ctx, RW, (size_t)D * 4, h_mlp);
    cl::Buffer acc1_b(ctx, RW, (size_t)D * 4, h_acc1);
    cl::Buffer acc2_b(ctx, RW, (size_t)D * 4, h_acc2);
    cl::Buffer accp_b(ctx, RW, (size_t)D * 4, h_accp);
    cl::Buffer ple_b (ctx, RW, (size_t)D * 4, h_ple);
    cl::Buffer rout_b(ctx, RW, (size_t)D * 2, h_rout);
    cl::Buffer out_b (ctx, RW, (size_t)N * 2, h_out);

    // 先 setArg（XRT 依 sp= 決定 bank），再搬資料。同一塊 buffer 接多個 kernel 時，兩邊的 port 要接同一個 bank
    // （合併版：r_in / attn → PLRAM[3]、mlp → PLRAM[1]，兩個 addA CU 相同；acc1 → PLRAM[0]；acc2 → PLRAM[5]）
    kA0.setArg(0, rin_b); kA0.setArg(1, attn_b); kA0.setArg(2, mlp_b); kA0.setArg(3, (cl_int)0); kA0.setArg(4, acc1_b);
    kA1.setArg(0, rin_b); kA1.setArg(1, attn_b); kA1.setArg(2, mlp_b); kA1.setArg(3, (cl_int)1); kA1.setArg(4, acc2_b);
    k8.setArg(0, accp_b); k8.setArg(1, (cl_int)0); k8.setArg(2, ple_b);
    kB.setArg(0, acc2_b); kB.setArg(1, ple_b); kB.setArg(2, (cl_int)0); kB.setArg(3, rout_b);
    std::vector<cl::Buffer> iw_b;
    if (inj) {
        const char *wname[6] = {"ple_gate_w_pc00.bin", "ple_gate_w_pc01.bin", "ple_proj_w_pc00.bin",
                                "ple_proj_w_pc01.bin", "ple_gate_msh_pc00.bin", "ple_gate_msh_pc01.bin"};
        const size_t wsize[6] = {W_BYTES, W_BYTES, W_BYTES, W_BYTES, MSH_BYTES, MSH_BYTES};
        for (int i = 0; i < 6; i++) {
            uint8_t *p = (uint8_t *)aligned_buf(wsize[i]);
            auto v = read_bin<uint8_t>(wdir + "/" + wname[i], wsize[i]);
            memcpy(p, v.data(), wsize[i]);
            iw_b.emplace_back(ctx, CL_MEM_USE_HOST_PTR | CL_MEM_READ_ONLY, wsize[i], p);
        }
        ki.setArg(0, acc2_b);
        ki.setArg(1, out_b);
        for (int i = 0; i < 6; i++) ki.setArg(2 + i, iw_b[i]);
        ki.setArg(8, (cl_int)0);
        ki.setArg(9, accp_b);
        std::vector<cl::Memory> wm(iw_b.begin(), iw_b.end());
        q.enqueueMigrateMemObjects(wm, 0);
        q.finish();
        printf("setArg 完成：acc2_b = %s注入.h = addB.acc2；accp_b = 注入.acc_p = #8 輸入；ple_b = #8 輸出 = addB.ple（注入權重已寫入）\n",
               chain ? "addA.tap_out = " : "");
    } else {
        printf("setArg 完成：acc2_b = addA.tap_out = addB.acc2；ple_b = #8 輸出 = addB.ple\n");
    }

    long bad_ple = 0, bad_rout = 0, bad_acc1 = 0, bad_acc2 = 0, bad_accp = 0, bad_y = 0, bad_combo = 0;
    long noext_ple = 0, noext_tap = 0;          // 上面的 bit 沒有符號擴展的個數
    long ok_cases_A = 0, ok_cases_B = 0;
    long bad_tap = 0, skip_chain = 0;           // chain：tap_out 32-bit 原值 ≠ acc2 的個數；acc2 拆不成 r+attn+mlp 的筆數
    int shown = 0;
    std::vector<double> evA, ev8, evB, evI;
    auto show = [&](const char *fmt, auto... a) { if (shown < 10) { printf(fmt, a...); shown++; } };

    if (!inj) {
        // ---- [A] #8 → addB ----
        for (int ci : sel_br) {
            const BrCase &c = br[ci];
            memcpy(h_accp, c.accp.data(), (size_t)D * 4);
            memcpy(h_acc2, c.acc2.data(), (size_t)D * 4);
            q.enqueueMigrateMemObjects({accp_b, acc2_b}, 0);
            k8.setArg(1, (cl_int)c.layer);
            kB.setArg(2, (cl_int)c.layer);
            cl::Event e8, eB;
            q.enqueueTask(k8, nullptr, &e8);
            q.enqueueTask(kB, nullptr, &eB);
            q.enqueueMigrateMemObjects({ple_b, rout_b}, CL_MIGRATE_MEM_OBJECT_HOST);
            q.finish();
            ev8.push_back(kernel_us(e8)); evB.push_back(kernel_us(eB));
            int n1 = 0, n2 = 0;
            for (int i = 0; i < D; i++) {
                const int32_t v = sext(h_ple[i], 24);
                if ((int32_t)h_ple[i] != v) noext_ple++;
                if (v != c.ple[i]) { n1++; show("  [A 不一致] 層 %d token %d i=%d：ple 硬體 %d 答案 %d\n", c.layer, c.token, i, v, c.ple[i]); }
                if (h_rout[i] != c.rout[i]) { n2++; show("  [A 不一致] 層 %d token %d i=%d：r_out 硬體 %d 答案 %d\n", c.layer, c.token, i, h_rout[i], c.rout[i]); }
            }
            bad_ple += n1; bad_rout += n2;
            ok_cases_A += (n1 == 0 && n2 == 0);
        }
        // ---- [B] addA ×2 → addB ----
        for (int ci : sel_aa) {
            const AaCase &c = aa[ci];
            memcpy(h_rin, c.r.data(), (size_t)D * 2);
            memcpy(h_attn, c.a.data(), (size_t)D * 4);
            memcpy(h_mlp, c.m.data(), (size_t)D * 4);
            q.enqueueMigrateMemObjects({rin_b, attn_b, mlp_b}, 0);
            // 第一次：has_mlp=0 → acc1（合併版用 addA_1，寫 acc1_b）
            cl::Event eA0;
            q.enqueueTask(kA0, nullptr, &eA0);
            q.enqueueMigrateMemObjects({acc1_b}, CL_MIGRATE_MEM_OBJECT_HOST);
            q.finish();
            evA.push_back(kernel_us(eA0));
            int n0 = 0;
            std::vector<int32_t> acc1(D);
            for (int i = 0; i < D; i++) {
                acc1[i] = sext(h_acc1[i], 26);
                if ((int32_t)h_acc1[i] != acc1[i]) noext_tap++;
                if (acc1[i] != c.e1[i]) { n0++; show("  [B 不一致] case %d i=%d：acc1 硬體 %d 答案 %d\n", ci, i, acc1[i], c.e1[i]); }
            }
            // 第二次：has_mlp=1 → acc2（合併版用 addA_2，寫 acc2_b）；接著 addB
            for (int i = 0; i < D; i++) h_ple[i] = (uint32_t)(c.has_ple ? c.p[i] : 0);
            q.enqueueMigrateMemObjects({ple_b}, 0);
            kB.setArg(2, (cl_int)c.layer);
            cl::Event eA1, eB;
            q.enqueueTask(kA1, nullptr, &eA1);
            q.enqueueTask(kB, nullptr, &eB);
            q.enqueueMigrateMemObjects({acc2_b, rout_b}, CL_MIGRATE_MEM_OBJECT_HOST);
            q.finish();
            evA.push_back(kernel_us(eA1)); evB.push_back(kernel_us(eB));
            int n1 = 0, nc = 0, nb = 0;
            for (int i = 0; i < D; i++) {
                const int32_t v = sext(h_acc2[i], 26);
                if ((int32_t)h_acc2[i] != v) noext_tap++;
                if (v != c.e2[i]) { n1++; show("  [B 不一致] case %d i=%d：acc2 硬體 %d 答案 %d\n", ci, i, v, c.e2[i]); }
                if ((long long)v != (long long)acc1[i] + c.m[i]) nc++;
                if (h_rout[i] != c.y[i]) { nb++; show("  [B 不一致] case %d i=%d：r_out 硬體 %d 答案 %d\n", ci, i, h_rout[i], c.y[i]); }
            }
            bad_acc1 += n0; bad_acc2 += n1; bad_combo += nc; bad_y += nb;
            ok_cases_B += (n0 == 0 && n1 == 0 && nc == 0 && nb == 0);
        }
    } else {
        // ---- 注入 → #8 → addB ----
        auto h_all  = read_bin<int32_t>(dump + "/inject_h_int32.bin", (size_t)L * S_ALL * D);
        auto pli    = read_bin<int16_t>(dump + "/inject_pli_int16.bin", (size_t)L * S_ALL * G);
        auto accp_g = read_bin<int32_t>(dump + "/inject_acc_p_int32.bin", (size_t)L * S_ALL * D);
        // 先確認同學的測資和 dump 是同一批（acc2 = h、acc_p = 注入答案），不然比對沒有意義
        long mism = 0;
        for (int ci : sel_br) {
            const BrCase &c = br[ci];
            const size_t off = ((size_t)c.layer * S_ALL + c.token) * D;
            for (int i = 0; i < D; i++) mism += (c.acc2[i] != h_all[off + i]) + (c.accp[i] != accp_g[off + i]);
        }
        printf("測資核對：ple_branch_vectors 的 acc2 / acc_p 與 inj_dump 不同 %ld 個（必須 0）\n", mism);
        if (mism) { printf("=== 測資和 dump 不是同一批，停止 ===\n"); return 1; }
        int cur_tok = -1;
        for (int ci : sel_br) {
            const BrCase &c = br[ci];
            if (c.token != cur_tok) {   // 換 token 才重寫 pli（[35][256]）
                for (int l = 0; l < L; l++) memcpy(&h_out[l * G], &pli[((size_t)l * S_ALL + c.token) * G], G * 2);
                q.enqueueMigrateMemObjects({out_b}, 0);
                cur_tok = c.token;
            }
            if (chain) {
                // acc2 = r + attn + mlp：r 取 INT16 範圍，剩下的先給 attn（24 bit），再給 mlp（24 bit）
                const int32_t D24MAX = (1 << 23) - 1, D24MIN = -(1 << 23);
                bool fit = true;
                for (int i = 0; i < D; i++) {
                    const int32_t v = c.acc2[i];
                    const int32_t r = std::min(32767, std::max(-32768, v));
                    const int32_t rem = v - r;
                    const int32_t a = std::min(D24MAX, std::max(D24MIN, rem));
                    const int32_t m = rem - a;
                    if (m > D24MAX || m < D24MIN) fit = false;
                    h_rin[i] = (int16_t)r; h_attn[i] = a; h_mlp[i] = m;
                    h_acc2[i] = 0xA5A5A5A5u;   // 垃圾值：注入讀到的 h 一定要是 addA 這次寫的
                }
                if (!fit) { skip_chain++; continue; }
                q.enqueueMigrateMemObjects({rin_b, attn_b, mlp_b, acc2_b}, 0);
            } else {
                memcpy(h_acc2, c.acc2.data(), (size_t)D * 4);
                q.enqueueMigrateMemObjects({acc2_b}, 0);
            }
            ki.setArg(8, (cl_int)c.layer);
            k8.setArg(1, (cl_int)c.layer);
            kB.setArg(2, (cl_int)c.layer);
            cl::Event eA, eI, e8, eB;
            if (chain) q.enqueueTask(kA1, nullptr, &eA);
            q.enqueueTask(ki, nullptr, &eI);
            q.enqueueTask(k8, nullptr, &e8);
            q.enqueueTask(kB, nullptr, &eB);
            if (chain) q.enqueueMigrateMemObjects({acc2_b, accp_b, ple_b, rout_b}, CL_MIGRATE_MEM_OBJECT_HOST);
            else       q.enqueueMigrateMemObjects({accp_b, ple_b, rout_b}, CL_MIGRATE_MEM_OBJECT_HOST);
            q.finish();
            if (chain) evA.push_back(kernel_us(eA));
            evI.push_back(kernel_us(eI)); ev8.push_back(kernel_us(e8)); evB.push_back(kernel_us(eB));
            int na = 0, n1 = 0, n2 = 0, nt = 0;
            if (chain) {
                for (int i = 0; i < D; i++) {
                    if ((int32_t)h_acc2[i] != sext(h_acc2[i], 26)) noext_tap++;
                    // 注入把 h 當 int32 讀，所以比 32-bit 原值，不先符號擴展
                    if ((int32_t)h_acc2[i] != c.acc2[i]) { nt++; show("  [不一致] 層 %d token %d i=%d：tap_out 32-bit 原值 %d（0x%08X）答案 %d\n", c.layer, c.token, i, (int32_t)h_acc2[i], h_acc2[i], c.acc2[i]); }
                }
                bad_tap += nt;
            }
            for (int i = 0; i < D; i++) {
                const int32_t v = sext(h_ple[i], 24);
                if ((int32_t)h_ple[i] != v) noext_ple++;
                if (h_accp[i] != c.accp[i]) { na++; show("  [不一致] 層 %d token %d i=%d：acc_p 硬體 %d 答案 %d\n", c.layer, c.token, i, h_accp[i], c.accp[i]); }
                if (v != c.ple[i]) { n1++; show("  [不一致] 層 %d token %d i=%d：ple 硬體 %d 答案 %d\n", c.layer, c.token, i, v, c.ple[i]); }
                if (h_rout[i] != c.rout[i]) { n2++; show("  [不一致] 層 %d token %d i=%d：r_out 硬體 %d 答案 %d\n", c.layer, c.token, i, h_rout[i], c.rout[i]); }
            }
            bad_accp += na; bad_ple += n1; bad_rout += n2;
            ok_cases_A += (na == 0 && n1 == 0 && n2 == 0 && nt == 0);
            if (is_emu) printf("  層 %d token %d 完成\n", c.layer, c.token);
        }
    }

    // ---- 結果 ----
    bool pass;
    printf("\n");
    if (!inj) {
        printf("[正確性 A] #8 → addB：%ld / %zu 筆全對；ple 不一致 %ld 個、r_out 不一致 %ld 個 → %s\n",
               ok_cases_A, sel_br.size(), bad_ple, bad_rout, (bad_ple == 0 && bad_rout == 0) ? "PASS（逐值相同）" : "FAIL");
        printf("[正確性 B] addA ×2 → addB：%ld / %zu 筆全對；acc1 不一致 %ld、acc2 不一致 %ld、acc2≠acc1+mlp %ld、r_out 不一致 %ld → %s\n",
               ok_cases_B, sel_aa.size(), bad_acc1, bad_acc2, bad_combo, bad_y,
               (bad_acc1 == 0 && bad_acc2 == 0 && bad_combo == 0 && bad_y == 0) ? "PASS（逐值相同）" : "FAIL");
        pass = bad_ple == 0 && bad_rout == 0 && bad_acc1 == 0 && bad_acc2 == 0 && bad_combo == 0 && bad_y == 0;
    } else if (chain) {
        const long tested = (long)sel_br.size() - skip_chain;
        printf("[正確性] addA → 注入 → #8 → addB：%ld / %ld 筆全對（另有 %ld 筆 acc2 拆不成 r+attn+mlp，沒測）；"
               "tap_out 32-bit 原值不一致 %ld、acc_p 不一致 %ld、ple 不一致 %ld、r_out 不一致 %ld → %s\n",
               ok_cases_A, tested, skip_chain, bad_tap, bad_accp, bad_ple, bad_rout,
               (tested > 0 && bad_tap == 0 && bad_accp == 0 && bad_ple == 0 && bad_rout == 0) ? "PASS（逐值相同）" : "FAIL");
        printf("        （r_in / attn / mlp 是把測資 acc2 拆開造的，加起來等於 acc2；注入 / #8 / addB 的資料是真的）\n");
        pass = tested > 0 && bad_tap == 0 && bad_accp == 0 && bad_ple == 0 && bad_rout == 0;
    } else {
        printf("[正確性] 注入 → #8 → addB：%ld / %zu 筆全對；acc_p 不一致 %ld、ple 不一致 %ld、r_out 不一致 %ld → %s\n",
               ok_cases_A, sel_br.size(), bad_accp, bad_ple, bad_rout,
               (bad_accp == 0 && bad_ple == 0 && bad_rout == 0) ? "PASS（逐值相同）" : "FAIL");
        pass = bad_accp == 0 && bad_ple == 0 && bad_rout == 0;
    }
    printf("[格式] #8 的 ple（24 bit）在 32-bit 欄位上面的 bit 沒有符號擴展：%ld 個", noext_ple);
    if (!inj || chain) printf("；addA 的 tap_out（26 bit）：%ld 個", noext_tap);
    printf("\n       （0 = 已符號擴展。tap_out 若不是 0，之後 addA → 注入直接串時注入會讀錯負數，要先告訴同學）\n");

    // ---- 時間（上板才有意義）----
    if (!is_emu) {
        printf("\n[時間] event START→END 中位數：");
        if (!evA.empty()) printf("addA %.1f µs、", median(evA));
        if (!evI.empty()) printf("注入 %.1f µs、", median(evI));
        printf("#8 %.1f µs、addB %.1f µs\n", median(ev8), median(evB));
        printf("  （每次呼叫的 cl::Event，CL_PROFILING_COMMAND_START→END；buffer migrate 是另外的 command，不算在內）\n");
        time_detail("addA", evA);
        time_detail("注入", evI);
        time_detail("#8", ev8);
        time_detail("addB", evB);
        {   // #8 單獨連跑：同一層、queue 裡只有 #8，每次 finish 後再下一次
            std::vector<double> solo;
            for (int r = 0; r < 20; r++) {
                k8.setArg(1, (cl_int)0);
                cl::Event e;
                q.enqueueTask(k8, nullptr, &e);
                q.finish();
                solo.push_back(kernel_us(e));
            }
            printf("  #8 單獨連跑（層 0，每次 enqueueTask 後 finish）：\n");
            time_detail("#8", solo);
            printf("      中位數 %.1f µs\n", median(solo));
        }
        if (inj) {
            const char *chain_name = chain ? "addA → 注入 → #8 → addB" : "注入 → #8 → addB";
            const double one = (chain ? median(evA) : 0.0) + median(evI) + median(ev8) + median(evB);
            printf("  %s 每層 ≈ %.1f µs，35 層 ≈ %.1f µs / token（只算 kernel）\n", chain_name, one, one * 35);
            const int REP = 20;
            std::vector<double> b2b;
            for (int r = 0; r < REP; r++) {
                auto t0 = clk::now();
                for (int l = 0; l < L; l++) {
                    ki.setArg(8, (cl_int)l); k8.setArg(1, (cl_int)l); kB.setArg(2, (cl_int)l);
                    if (chain) q.enqueueTask(kA1);
                    q.enqueueTask(ki); q.enqueueTask(k8); q.enqueueTask(kB);
                }
                q.finish();
                b2b.push_back(us_since(t0));
            }
            const double bm = median(b2b);
            printf("  35 層背靠背（%s 排進 queue 再一次 finish，%d 次）：中位數 %.1f µs / token（每層 %.1f µs，含 XRT 開銷）\n", chain_name, REP, bm, bm / 35);
        }
    }

    printf("\n=== %s ===\n", pass ? (chain ? "第二包 chain（addA → 注入 → #8 → addB）PASS"
                                           : inj ? "第二包 inj（注入 → #8 → addB）PASS" : "第二包 vec（addA / #8 / addB）PASS")
                                   : (chain ? "第二包 chain FAIL" : inj ? "第二包 inj FAIL" : "第二包 vec FAIL"));
    if (!pass) printf("請把上面的輸出整段貼回來\n");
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
