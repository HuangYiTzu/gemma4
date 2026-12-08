// =====================================================================
// proj_tb_weights.h — testbench 共用：載入權重並打包成 NPC 個 PC（任何 NPC 都可用）
// =====================================================================
// 規則與 plmp_quantize_and_repack.py 相同（tile t = 第 t 層，CPP = 256/NPC）：
//   PC p 的第 (t*CPP + r)*24 + j 個字 = 邏輯列 n = t*256 + p*CPP + r 的第 j*64 ~ j*64+63 個權重
// NPC=32 時另外和 plmp_bin_output/plmp_weight_pcXX.bin 逐 byte 比對（確認 Python 打包與這裡一致）。
// 只給 testbench（C-sim / cosim / 串接）用，不進硬體。
// =====================================================================
#ifndef PROJ_TB_WEIGHTS_H
#define PROJ_TB_WEIGHTS_H

#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>
#include "ple_proj.h"

// 讀整個檔，大小必須剛好 bytes
static bool proj_tb_read_exact(const std::string &path, void *buf, size_t bytes)
{
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) { printf("[ERR] 打不開 %s\n", path.c_str()); return false; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if ((size_t)sz != bytes) {
        printf("[ERR] %s 大小 %ld，預期 %zu\n", path.c_str(), sz, bytes);
        fclose(f);
        return false;
    }
    size_t n = fread(buf, 1, bytes, f);
    fclose(f);
    return n == bytes;
}

// 邏輯陣列 W[8960][1536] → pc[NPC][WORDS_PC]
static void proj_tb_repack(const std::vector<int8_t> &W, std::vector<std::vector<proj_wword_t>> &pc)
{
    pc.assign(PROJ_NPC, std::vector<proj_wword_t>(PROJ_WORDS_PC));
    for (int p = 0; p < PROJ_NPC; p++)
        for (int t = 0; t < PROJ_NUM_LAYERS; t++)
            for (int r = 0; r < PROJ_CPP; r++) {
                const int n = t * PROJ_DIM + p * PROJ_CPP + r;
                for (int j = 0; j < PROJ_WPR; j++) {
                    proj_wword_t w = 0;
                    for (int b = 0; b < PROJ_LANES; b++)
                        w.range(8 * b + 7, 8 * b) = (uint8_t)W[(size_t)n * PROJ_K + j * PROJ_LANES + b];
                    pc[p][(t * PROJ_CPP + r) * PROJ_WPR + j] = w;
                }
            }
}

// NPC=32：和 Python 打包好的 32 個 PC 檔比對。回傳不同的 byte 數（-1 = 讀檔失敗）
static long proj_tb_compare_pc_files(const std::string &dir, const std::vector<std::vector<proj_wword_t>> &pc)
{
    std::vector<uint8_t> raw((size_t)PROJ_WORDS_PC * 64);
    long bad = 0;
    for (int p = 0; p < PROJ_NPC; p++) {
        char name[96];
        snprintf(name, sizeof(name), "/plmp_bin_output/plmp_weight_pc%02d.bin", p);
        if (!proj_tb_read_exact(dir + name, raw.data(), raw.size())) return -1;
        for (int i = 0; i < PROJ_WORDS_PC; i++)
            for (int b = 0; b < 64; b++)
                if ((uint8_t)pc[p][i].range(8 * b + 7, 8 * b) != raw[(size_t)i * 64 + b]) bad++;
    }
    return bad;
}

#endif // PROJ_TB_WEIGHTS_H
