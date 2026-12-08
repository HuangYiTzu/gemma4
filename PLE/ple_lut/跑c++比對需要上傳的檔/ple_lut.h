// ple_lut.h -- PLE LUT(Host 端):embed_tokens_per_layer 的查表模組
//
// 對應 Python golden:ple_lut_golden.py(float32 版,與真實模型輸出誤差為 0 等級)
// 流程(對應投影片圖):
//   token_id -> 查表(INT4, 4480 bytes) -> offset-binary decode -> 乘 embedding_scale[token][layer]
//            -> x sqrt(256)=16 -> reshape 35x256 -> 輸出 float32(不做 requantize)
//
// 為什麼輸出 float32:RMSNorm 同學的輸出是 FP32,加法在 Kernel 以 FP32 進行,
// 所以 PLE 不需要自己校準 scale,直接以 float32 傳給 Kernel(每個 token 8960*4 = 35,840 bytes)。
//
// 這支程式跑在 host CPU,不是 HLS kernel,不需要任何 pragma。
#ifndef PLE_LUT_H
#define PLE_LUT_H

#include <cstdint>
#include <cstddef>

#define PLE_NUM_LAYERS   35
#define PLE_DIM          256
#define PLE_ROW_ELEMS    (PLE_NUM_LAYERS * PLE_DIM)      // 8960
#define PLE_NUM_BITS     4                                // embedding_quantized 是 INT4
#define PLE_BPC          (PLE_ROW_ELEMS / (8 / PLE_NUM_BITS))  // 4480 bytes / token
#define PLE_SQRT_DIM     16.0f                            // sqrt(256),2 的冪次,乘法在 float32 下精確

struct PleTable {
    uint8_t *quantized;   // [vocab_size * PLE_BPC],INT4 打包(offset-binary,低 nibble 在前)
    float   *scale;       // [vocab_size * PLE_NUM_LAYERS],每個 (token, layer) 一個 scale
    size_t   vocab_size;  // 由檔案大小推得(真實模型為 262144)
};

// 從 bin 檔載入。vocab_size 由 quantized 檔大小自動推得,並與 scale 檔交叉檢查。
// 成功回傳 0,失敗回傳負值。
int ple_table_load(PleTable *table, const char *quantized_path, const char *scale_path);
void ple_table_free(PleTable *table);

// 查一個 token 的 PLE:輸出 out[PLE_ROW_ELEMS] (float32),排列為 [layer][dim],
// 即 out[layer * 256 + d]。出錯(token 超出範圍)回傳 -1。
int ple_lookup_float(const PleTable *table, int token_id, float *out);

#endif // PLE_LUT_H
