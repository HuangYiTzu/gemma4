// =====================================================================
// ple_proj.h — PLE 融合模組「前段」：raw INT2 碼 × INT8 權重（MUX）→ INT32 acc [35][256]
// =====================================================================
// golden：ple_proj_golden.py（ple_projection / mux_product）。整數運算，必須逐值相同。
//
//   acc[n] = Σ_k mux(code[k], W[n][k])，mux：{-2,-1,0,1} → {-2W, -W, 0, W}（不用乘法器）
//   n = layer*256 + dim（輸出順序 [layer][dim]，與 G1 的 acc port 相同）
//
// 架構（2026-11-04 定案 D1：前段是獨立 kernel，輸入/輸出都是 HBM buffer，位址由 Host 啟動時傳入）：
//   load_codes ──(碼廣播 ×NPC)──► proj_engine × NPC（每個 PC 一個）──► collect ──► acc_out[8960]
//   每個 engine：一個 512-bit 字 = 64 個 INT8 權重，每拍 64 個 MUX + 加法樹，
//   1536/64 = 24 拍算完一列；每 PC 每 tile CPP 列 × 35 tile。
//
// NPC 可調（D7）：編譯時 -DPROJ_NPC=N，N ∈ {1,2,4,8,16,32}，預設 32。CPP = 256/NPC（每個 tile 剛好一層）。
//   改 NPC 時權重要重新打包：plmp_quantize_and_repack.py --npc N（或 testbench 直接由邏輯陣列打包）。
//   NPC=32 → 每 token ≈ 6720 拍；NPC=16 → ≈ 13440 拍；依此類推（權重讀取時間和 NPC 成反比）。
//
// 碼輸入（D4）：ap_int<8>[1536]，每元素一個碼 ∈ {-2,-1,0,1}，與 bdry/codes_int8.bin 相同。不做 packed。
// // =====================================================================
#ifndef PLE_PROJ_H
#define PLE_PROJ_H

#include <ap_int.h>
#include <hls_stream.h>

#define PROJ_K          1536                    // 輸入維度（embedding 碼數）
#define PROJ_NUM_LAYERS 35
#define PROJ_DIM        256
#define PROJ_N          (PROJ_NUM_LAYERS * PROJ_DIM)   // 8960

// ---- NPC（可調，D7）----
#ifndef PROJ_NPC
#define PROJ_NPC 32                             // HBM pseudo-channel 數
#endif
#define PROJ_LANES      64                      // 一個 512-bit 字裡的 INT8 權重數
#define PROJ_WPR        (PROJ_K / PROJ_LANES)   // 每列 24 個字

// 用在 HLS pragma 的數值必須是純數字，所以每種 NPC 直接列出（下面有 static_assert 對照公式）
//   PROJ_CPP      每 PC 每 tile 的列數 = 256/NPC
//   PROJ_WORDS_PC 每 PC 的字數 = 35 × CPP × 24
//   PROJ_OS_DEPTH engine→collect 的 FIFO 深度（collect 依 PC 順序讀，最後一個 PC 最多積壓約一個 tile 的 CPP 列）
#if   PROJ_NPC == 32
#define PROJ_CPP 8
#define PROJ_WORDS_PC 6720
#define PROJ_OS_DEPTH 16
#elif PROJ_NPC == 16
#define PROJ_CPP 16
#define PROJ_WORDS_PC 13440
#define PROJ_OS_DEPTH 32
#elif PROJ_NPC == 8
#define PROJ_CPP 32
#define PROJ_WORDS_PC 26880
#define PROJ_OS_DEPTH 64
#elif PROJ_NPC == 4
#define PROJ_CPP 64
#define PROJ_WORDS_PC 53760
#define PROJ_OS_DEPTH 128
#elif PROJ_NPC == 2
#define PROJ_CPP 128
#define PROJ_WORDS_PC 107520
#define PROJ_OS_DEPTH 256
#elif PROJ_NPC == 1
#define PROJ_CPP 256
#define PROJ_WORDS_PC 215040
#define PROJ_OS_DEPTH 512
#else
#error "PROJ_NPC 只支援 1、2、4、8、16、32（要整除 256，且 U280 只有 32 個 PC）"
#endif
#define PROJ_ROWS_PC    (PROJ_NUM_LAYERS * PROJ_CPP)   // 每 PC 的列數
static_assert(PROJ_NPC * PROJ_CPP == PROJ_DIM, "NPC x CPP 必須 = 256（每個 tile 剛好一層）");
static_assert(PROJ_WORDS_PC == PROJ_ROWS_PC * PROJ_WPR, "PROJ_WORDS_PC 與公式不符");

#define PROJ_ACC_BITS   20   // 理論最壞 1536×2×127 = 390,144 < 2^19 → 有號 20 bit

typedef ap_uint<512>            proj_wword_t;   // 64 個 INT8 權重，第 i 個在 bits [8i+7:8i]
typedef ap_uint<2 * PROJ_LANES> proj_cword_t;   // 64 個內部碼（2-bit 二補數），第 i 個在 bits [2i+1:2i]
typedef ap_int<PROJ_ACC_BITS>   proj_acc_t;     // 內部累加器
typedef ap_int<16>              proj_psum_t;    // 一個字的部分和：|64×254| = 16,256 < 2^15
typedef ap_int<32>              proj_out_t;     // 給 G1 的 acc（符號擴展）

typedef ap_int<8> proj_code_in_t;               // 一個碼一個 byte（D4）
#define PROJ_CODES_IN_LEN PROJ_K                // 1536 個

// NPC 個權重 port 的參數展開用：PROJ_FOR_EACH_PC(M) → M(0) M(1) … M(NPC-1)
#define PROJ_FE_1(M)  M(0)
#define PROJ_FE_2(M)  PROJ_FE_1(M)  M(1)
#define PROJ_FE_4(M)  PROJ_FE_2(M)  M(2)  M(3)
#define PROJ_FE_8(M)  PROJ_FE_4(M)  M(4)  M(5)  M(6)  M(7)
#define PROJ_FE_16(M) PROJ_FE_8(M)  M(8)  M(9)  M(10) M(11) M(12) M(13) M(14) M(15)
#define PROJ_FE_32(M) PROJ_FE_16(M) M(16) M(17) M(18) M(19) M(20) M(21) M(22) M(23)                                     M(24) M(25) M(26) M(27) M(28) M(29) M(30) M(31)
#define PROJ_FE_CAT2(a, b) a##b
#define PROJ_FE_CAT(a, b)  PROJ_FE_CAT2(a, b)
#define PROJ_FOR_EACH_PC(M) PROJ_FE_CAT(PROJ_FE_, PROJ_NPC)(M)

#define PROJ_W_PARAM(i) const proj_wword_t *w##i,

extern "C" {
// 一次一個 token（D5）。w0..w{NPC-1}：各 PC 的權重（plmp_weight_pcXX.bin 原樣），acc_out：[layer][dim]
// 所有指標都是 HBM buffer，位址由 Host 啟動 kernel 時以參數傳入（D2）
void ple_proj_top(
    const proj_code_in_t codes_in[PROJ_CODES_IN_LEN],
    PROJ_FOR_EACH_PC(PROJ_W_PARAM)
    proj_out_t acc_out[PROJ_N]);
}

#endif // PLE_PROJ_H
