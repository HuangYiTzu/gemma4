// 2026-11-28 符號擴展修正：addA tap_out / #8 y_out 的 port 改為 ap_int<32>（符號擴展的 int32）。
// 注意：記憶體高位符號擴展只能在 hw_emu（或上板）以 Host 讀回 int32 檢查；C-sim / sw_emu 的 ap_int 陣列
//       不經過 m_axi，看不到 RTL 寫出的高位，本 tb 無法偵測此問題。
// tb_ple_branch.cpp — stage2 串接 C-sim:注入輸出 acc_p → post_per_layer_input_norm_hls(#8)→ residual_addB
// 測資 data/ple_branch_vectors.bin(gen_ple_branch_vectors.py 產生,格式見該檔):
//   35 層 × 4 token(0、1、62、123)的真實 acc2(= 注入的 h)、acc_p(庭慈 inject_acc_p_int32.bin)、
//   期望 ple(#8 的 delta24)、期望 r_out。
// 檢查:
//   P8 :#8(acc_p, layer) == 期望 ple(逐值)
//   PB :addB(acc2, #8 實際輸出, layer) == 期望 r_out(逐值;串接)
// 用法:tb_ple_branch [data/ple_branch_vectors.bin]
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>

#include "rmsnorm_kernel.h"
#include "residual_kernel.h"

extern "C" {
void post_per_layer_input_norm_hls(const acc32_t per_layer_proj_mac_out[1536], int layer_idx, delta24_sx32_t y_out[1536]);
void residual_addB(const acc2_t acc2[1536], const delta24_t ple[1536], int layer_idx, hid16_t r_out[1536]);
}

static const int D = 1536;

int main(int argc, char** argv)
{
    const char* path = argc > 1 ? argv[1] : "data/ple_branch_vectors.bin";
    FILE* f = fopen(path, "rb");
    if (!f) { printf("無法開啟 %s\n", path); return 2; }
    char magic[8];
    int32_t n;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "PLEBR001", 8) != 0 || fread(&n, 4, 1, f) != 1) {
        printf("格式錯誤\n"); return 2;
    }
    std::vector<int32_t> a2(D), ap(D), pe(D);
    std::vector<int16_t> re(D);
    static acc32_t acc_p[D];
    static acc2_t acc2[D];
    static delta24_sx32_t ple[D];   // #8 y_out port = ap_int<32>（符號擴展）
    static delta24_t ple24[D];      // addB 的 ple port（delta24_t，讀低 24 bit）
    static hid16_t r_out[D];
    long ok8 = 0, okb = 0, e8 = 0, eb = 0;
    int shown = 0;
    for (int c = 0; c < n; ++c) {
        int32_t hd[2];
        if (fread(hd, 4, 2, f) != 2 || fread(a2.data(), 4, D, f) != (size_t)D || fread(ap.data(), 4, D, f) != (size_t)D ||
            fread(pe.data(), 4, D, f) != (size_t)D || fread(re.data(), 2, D, f) != (size_t)D) {
            printf("讀取 case %d 失敗\n", c); return 2;
        }
        int L = hd[0], t = hd[1];
        for (int i = 0; i < D; ++i) { acc_p[i] = ap[i]; acc2[i] = a2[i]; }
        post_per_layer_input_norm_hls(acc_p, L, ple);   // #8
        for (int i = 0; i < D; ++i) ple24[i] = (delta24_t)ple[i];
        residual_addB(acc2, ple24, L, r_out);             // 用 #8 的實際輸出串接
        int n8 = 0, nb = 0;
        for (int i = 0; i < D; ++i) {
            bool b8 = ple[i].to_int() != pe[i], bb = r_out[i].to_int() != re[i];
            n8 += b8; nb += bb;
            if ((b8 || bb) && shown < 10) {
                printf("  FAIL layer=%d token=%d i=%d: ple exp=%d got=%d, r_out exp=%d got=%d\n",
                       L, t, i, pe[i], ple[i].to_int(), re[i], r_out[i].to_int());
                ++shown;
            }
        }
        ok8 += n8 == 0; okb += nb == 0; e8 += n8; eb += nb;
    }
    fclose(f);
    printf("P8 #8 delta24 == golden          : %ld/%d case(不一致元素 %ld)\n", ok8, n, e8);
    printf("PB addB(acc2, #8 輸出) == r_out  : %ld/%d case(不一致元素 %ld)\n", okb, n, eb);
    bool ok = ok8 == n && okb == n && n > 0;
    printf("-> %s\n", ok ? "ALL PASS (bit-exact)" : "FAIL");
    return ok ? 0 : 1;
}
