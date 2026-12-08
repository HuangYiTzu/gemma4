// test_ple_real.cpp -- 用真實 ple_quantized.bin / ple_scale.bin 測試 ple_lookup_float()
// 把每個 token 的 8960 個 float32 依序寫到 ple_cpp_out.bin,
// 再用 ple_lut_golden.py 的 compare_cpp() 與 Python golden 比對(應為逐位元相同)。
//
// 編譯:g++ -O2 -std=c++11 test_ple_real.cpp ple_lut.cpp -o test_ple_real
//       (不要加 -ffast-math)
// 執行:./test_ple_real [token_id ...]     (不給參數則用 1 2 100 1000)
#include "ple_lut.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char **argv) {
    PleTable t;
    int rc = ple_table_load(&t, "ple_quantized.bin", "ple_scale.bin");
    if (rc != 0) { printf("ple_table_load 失敗 rc=%d,先確認 bin 檔(用 export_ple_bins.py 產生)\n", rc); return 1; }
    printf("載入完成:vocab_size=%zu\n", t.vocab_size);

    std::vector<int> ids;
    for (int i = 1; i < argc; i++) ids.push_back(atoi(argv[i]));
    if (ids.empty()) { ids = {1, 2, 100, 1000}; }

    FILE *fo = fopen("ple_cpp_out.bin", "wb");
    std::vector<float> out(PLE_ROW_ELEMS);
    for (int id : ids) {
        if (ple_lookup_float(&t, id, out.data()) != 0) { printf("token %d 超出範圍\n", id); return 2; }
        printf("token_id=%-6d  前3個 = [%.8g, %.8g, %.8g]\n", id, out[0], out[1], out[2]);
        fwrite(out.data(), sizeof(float), PLE_ROW_ELEMS, fo);
    }
    fclose(fo);
    printf("已寫出 ple_cpp_out.bin(%zu 個 token,每個 %d 個 float32)\n", ids.size(), PLE_ROW_ELEMS);
    ple_table_free(&t);
    return 0;
}
