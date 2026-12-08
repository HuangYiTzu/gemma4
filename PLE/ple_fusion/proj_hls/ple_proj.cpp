// =====================================================================
// ple_proj.cpp — PLE 融合模組前段（說明見 ple_proj.h）
// =====================================================================
#include "ple_proj.h"

#define PROJ_STR(x)    #x
#define PROJ_PRAGMA(x) _Pragma(PROJ_STR(x))

// ---------------------------------------------------------------------
// 內部碼格式：2-bit 二補數。 1→01、-1→11、-2→10、0→00
// ---------------------------------------------------------------------

// MUX：碼 × INT8 權重 → {-2W,-W,0,W}，只用選擇/AND/XOR（不用乘法器、不用比較器）
//
// 碼的兩個 bit：c0 = bit0、c1 = bit1（= 負號）
//   01(+1)：mag = W，   正      11(-1)：mag = W，   負
//   10(-2)：mag = 2W，  負      00( 0)：mag = 0
//   mag = (c0 ? W : 2W) AND (c0|c1)；結果 = c1 ? -mag : mag
// 取負用二補數：-mag = ~mag + 1。這裡每個 lane 只做 ~mag（XOR c1），
// 64 個「+1」合併成「負號個數」最後一次加上（proj_dot64）。
// 每個輸出 bit 只依賴 W[j]、W[j-1]、c0、c1 四個信號 → 理論上 1 個 LUT6/bit。
// |mag| ≤ 254 → 10 bit 有號，~mag 也在 10 bit 內，符號擴展後恆等式仍成立。
#ifdef PLE_MUX_SWITCH
// 舊寫法（switch，HLS 會拆成 3 個比較 + 3 個選擇）：只保留來比較資源，數值與新寫法相同
static inline proj_psum_t proj_dot64(proj_cword_t cw, proj_wword_t ww)
{
#pragma HLS INLINE
    proj_psum_t s = 0;
    for (int i = 0; i < PROJ_LANES; i++) {
#pragma HLS UNROLL
        ap_uint<2> c = cw.range(2 * i + 1, 2 * i);
        ap_int<10> w10 = (ap_int<8>)ww.range(8 * i + 7, 8 * i);
        ap_int<10> r;
        switch (c.to_uint()) {
            case 1:  r = w10;          break;
            case 3:  r = -w10;         break;
            case 2:  r = -(w10 << 1);  break;
            default: r = 0;            break;
        }
        s += r;
    }
    return s;
}
#else
static inline ap_int<10> proj_mux_ones(ap_uint<1> c0, ap_uint<1> c1, ap_int<8> w)
{
#pragma HLS INLINE
    ap_int<10> w10  = w;
    ap_int<10> sel  = c0 ? w10 : (ap_int<10>)(w10 << 1);
    ap_int<10> en   = (c0 | c1) ? (ap_int<10>)-1 : (ap_int<10>)0;   // 全 1 或全 0 遮罩
    ap_int<10> sgn  = c1 ? (ap_int<10>)-1 : (ap_int<10>)0;
    return (sel & en) ^ sgn;                                          // c1=1 時為 ~mag
}

// 一個字（64 個碼 × 64 個權重）的部分和 = Σ(±mag 的一補數) + 負號個數
static inline proj_psum_t proj_dot64(proj_cword_t cw, proj_wword_t ww)
{
#pragma HLS INLINE
    proj_psum_t s = 0;
    ap_uint<7>  nneg = 0;   // 0..64
DOT64:
    for (int i = 0; i < PROJ_LANES; i++) {
#pragma HLS UNROLL
        ap_uint<1> c0 = cw[2 * i];
        ap_uint<1> c1 = cw[2 * i + 1];
        ap_int<8>  w  = ww.range(8 * i + 7, 8 * i);
        s    += proj_mux_ones(c0, c1, w);
        nneg += c1;
    }
    return s + (proj_psum_t)nneg;
}
#endif

// ---------------------------------------------------------------------
// load_codes：int8 碼 → 24 個內部碼字，廣播給 NPC 個 engine
// ---------------------------------------------------------------------
static void proj_load_codes(
    const proj_code_in_t codes_in[PROJ_CODES_IN_LEN],
    hls::stream<proj_cword_t> cs[PROJ_NPC])
{
#pragma HLS INLINE off
    proj_cword_t cw = 0;
    // 每元素一個 int8 碼 ∈{-2,-1,0,1}，取低 2 bit 即二補數（範圍外的值會被截斷，不檢查）
LOAD_INT8:
    for (int k = 0; k < PROJ_CODES_IN_LEN; k++) {
#pragma HLS PIPELINE II=1
        ap_int<8> v = codes_in[k];
        cw = cw >> 2;
        cw.range(2 * PROJ_LANES - 1, 2 * PROJ_LANES - 2) = v.range(1, 0);
        if ((k & (PROJ_LANES - 1)) == PROJ_LANES - 1) {
            for (int p = 0; p < PROJ_NPC; p++) {
#pragma HLS UNROLL
                cs[p].write(cw);
            }
        }
    }
}

// ---------------------------------------------------------------------
// proj_engine：一個 PC。依序讀 35×CPP 列 × 24 字，每列輸出一個 acc
// 輸出順序：tile 0 的 8 列、tile 1 的 8 列 …（= 該 PC 的檔案順序）
// ---------------------------------------------------------------------
static void proj_engine(
    const proj_wword_t *w,
    hls::stream<proj_cword_t> &cs,
    hls::stream<proj_acc_t>   &out)
{
#pragma HLS INLINE off
    proj_cword_t codes[PROJ_WPR];
#pragma HLS ARRAY_PARTITION variable=codes type=complete
LOAD_LOCAL:
    for (int j = 0; j < PROJ_WPR; j++) {
#pragma HLS PIPELINE II=1
        codes[j] = cs.read();
    }

    proj_acc_t acc = 0;
    int j = 0;
ENGINE:
    for (int i = 0; i < PROJ_WORDS_PC; i++) {
#pragma HLS PIPELINE II=1
        proj_psum_t ps = proj_dot64(codes[j], w[i]);
        proj_acc_t  a  = (j == 0 ? (proj_acc_t)0 : acc) + ps;
        acc = a;
        if (j == PROJ_WPR - 1) {
            out.write(a);
            j = 0;
        } else {
            j++;
        }
    }
}

// ---------------------------------------------------------------------
// collect：依 [layer][dim] 寫出（D6）。第 i 個輸出 = tile t、PC p、列 r，
// i = t*256 + p*CPP + r，所以依序讀 PC 0 的 CPP 個、PC 1 的 CPP 個 …
// ---------------------------------------------------------------------
static void proj_collect(
    hls::stream<proj_acc_t> os[PROJ_NPC],
    proj_out_t acc_out[PROJ_N])
{
#pragma HLS INLINE off
    int p = 0, r = 0;
COLLECT:
    for (int i = 0; i < PROJ_N; i++) {
#pragma HLS PIPELINE II=1
        acc_out[i] = (proj_out_t)os[p].read();   // 符號擴展 20 → 32 bit
        if (r == PROJ_CPP - 1) {
            r = 0;
            p = (p == PROJ_NPC - 1) ? 0 : p + 1;
        } else {
            r++;
        }
    }
}

// ---------------------------------------------------------------------
// top
// ---------------------------------------------------------------------
#define PROJ_W_IFACE(i) \
    PROJ_PRAGMA(HLS INTERFACE m_axi port=w##i offset=slave bundle=gmem_w##i depth=PROJ_WORDS_PC max_read_burst_length=64 num_write_outstanding=1 max_write_burst_length=2) \
    PROJ_PRAGMA(HLS INTERFACE s_axilite port=w##i)
#define PROJ_ENGINE_CALL(i) proj_engine(w##i, cs[i], os[i]);

extern "C" {

void ple_proj_top(
    const proj_code_in_t codes_in[PROJ_CODES_IN_LEN],
    PROJ_FOR_EACH_PC(PROJ_W_PARAM)
    proj_out_t acc_out[PROJ_N])
{
    // 三個 kernel 之間走 HBM buffer（D1/D2）：codes_in 與 acc_out 共用 gmem_io（D3），
    // 位址都是 s_axilite 暫存器，由 Host 啟動時傳入。
#pragma HLS INTERFACE m_axi port=codes_in offset=slave bundle=gmem_io depth=1536
#pragma HLS INTERFACE m_axi port=acc_out  offset=slave bundle=gmem_io depth=8960
#pragma HLS INTERFACE s_axilite port=codes_in
#pragma HLS INTERFACE s_axilite port=acc_out
    PROJ_FOR_EACH_PC(PROJ_W_IFACE)
#pragma HLS INTERFACE s_axilite port=return

#pragma HLS DATAFLOW
    hls::stream<proj_cword_t> cs[PROJ_NPC];
    hls::stream<proj_acc_t>   os[PROJ_NPC];
#pragma HLS STREAM variable=cs depth=24
PROJ_PRAGMA(HLS STREAM variable=os depth=PROJ_OS_DEPTH)

    proj_load_codes(codes_in, cs);
    PROJ_FOR_EACH_PC(PROJ_ENGINE_CALL)
    proj_collect(os, acc_out);
}

// 只有一個 engine 的 top：只用來快速 csynth 看單一 engine 的資源 / II（run_hls.tcl 的 PLE_TOP=engine），
// 不給 testbench、不跑 cosim、不放進 xclbin。整個設計的 engine 資源 ≈ 這裡的 proj_engine × NPC。
void ple_proj_engine_top(
    const proj_wword_t *w,
    hls::stream<proj_cword_t> &cs,
    hls::stream<proj_acc_t>   &out)
{
PROJ_PRAGMA(HLS INTERFACE m_axi port=w offset=slave bundle=gmem_w depth=PROJ_WORDS_PC)
#pragma HLS INTERFACE s_axilite port=w
#pragma HLS INTERFACE axis port=cs
#pragma HLS INTERFACE axis port=out
#pragma HLS INTERFACE s_axilite port=return
    proj_engine(w, cs, out);
}

}  // extern "C"
