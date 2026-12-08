// ple_inject_hls.cpp -- decoder 內 PLE 注入 kernel(見 ple_inject_hls.h、ple_inject_interface.md)
//
// 每次呼叫 = 1 層 × 1 token:
//   Q1   q1[k]  = rq(h[k], RES_M[l], RES_SH[l])                         k < 1536
//   MAC1 acc_g[n] = Σ Wg[n][k] q1[k]   (2 port 並行,每 port 每 cycle 1 beat = 64 MAC)
//   Q2/LUT/MUL/Q3  q3[n] = rq(LUT[l][rq(acc_g[n],Mg[n],shg[n])+128] * pli[l][n], MUL_M[l], MUL_SH[l])
//   MAC2 acc_p[n] = Σ Wp[n][k] q3[k]   (2 port 並行,每 port 每 cycle 1 beat)
// 定位:gate 第 n 列在 port n/RG 第 r=n%RG 列,word = l*GW_LAYER + r*G_BEATS + beat;proj 同理;
//       msh 第 n 筆在 port n/RG,word = l*MW_LAYER + r/8,lane r%8(bits [64j+31:64j]=M、[64j+39:64j+32]=sh)。
#include "ple_inject_hls.h"
#include "ple_inject_const.h"

#ifndef __SYNTHESIS__
ple_inj_debug_t ple_inj_dbg;
#endif

// 突變用:錯層常數(res/mul/LUT 與 msh 都取 layer+1)
#ifdef PLE_INJ_MUT_WRONG_LAYER
#define PLE_CL(l) (((l) + 1) % PLE_INJ_LAYERS)
#else
#define PLE_CL(l) (l)
#endif

static inline ap_int<8> ple_byte(const ple_w512_t &w, int j)
{
#pragma HLS INLINE
    ap_uint<8> u = w.range(8 * j + 7, 8 * j);
    return (ap_int<8>)u;
}

// 64 個 int8 權重 × 64 個 int8 activation 的內積
static inline ap_int<22> ple_dot64(const ple_w512_t &w, const ap_int<8> x[PLE_INJ_BEAT_B])
{
#pragma HLS INLINE
    ap_int<22> s = 0;
    for (int j = 0; j < PLE_INJ_BEAT_B; j++) {
#pragma HLS UNROLL
        s += ple_byte(w, j) * x[j];
    }
    return s;
}

// 計算核心。g*/p*/m* 可以是 m_axi 指標(直接模式)或片上 buffer(prefetch 模式);*base 為 word 偏移。
static inline void ple_inject_core(
    const int32_t *h, const int16_t *pli, int layer,
    const ple_w512_t *g0, const ple_w512_t *g1, int gbase,
    const ple_w512_t *p0, const ple_w512_t *p1, int pbase,
    const ple_w512_t *m0, const ple_w512_t *m1, int mbase,
    int32_t *acc_p)
{
#pragma HLS INLINE
    const int cl = PLE_CL(layer);
#pragma HLS BIND_STORAGE variable=PLE_GELU_LUT type=ROM_1P impl=BRAM

    ap_int<8> q1[PLE_INJ_D];
#pragma HLS ARRAY_PARTITION variable=q1 type=cyclic factor=64
    ap_int<8> q3[PLE_INJ_G];
#pragma HLS ARRAY_PARTITION variable=q3 type=cyclic factor=64
    ple_accg_t acc_g[PLE_INJ_G];
#pragma HLS ARRAY_PARTITION variable=acc_g type=block factor=2   // port p 的列寫入 bank p → II=1
    int32_t    Mg[PLE_INJ_G];
    ap_uint<6> shg[PLE_INJ_G];
    int16_t    pl[PLE_INJ_G];
    int32_t    accb0[PLE_INJ_RP], accb1[PLE_INJ_RP];   // port 0 / port 1 的輸出列分開存 → MAC2 II=1

    // ---- Q1 ----
    const int32_t rM = PLE_RES_M[cl];
    const int     rS = PLE_RES_SH[cl];
Q1_LOOP:
    for (int k = 0; k < PLE_INJ_D; k++) {
#pragma HLS PIPELINE II=1
        q1[k] = ple_requant8((int64_t)h[k], rM, rS);
    }

    // ---- gate msh(每 port 16 word × 8 筆)與 pli ----
MSH_LOOP:
    for (int b = 0; b < PLE_INJ_MW_LAYER; b++) {
#pragma HLS PIPELINE II=1
        ple_w512_t w0 = m0[mbase + b], w1 = m1[mbase + b];
        for (int j = 0; j < PLE_INJ_MSH_PER_WORD; j++) {
#pragma HLS UNROLL
            int r = b * PLE_INJ_MSH_PER_WORD + j;
            Mg[r]               = (int32_t)(ap_uint<32>)w0.range(64 * j + 31, 64 * j);
            shg[r]              = w0.range(64 * j + 37, 64 * j + 32);
            Mg[PLE_INJ_RG + r]  = (int32_t)(ap_uint<32>)w1.range(64 * j + 31, 64 * j);
            shg[PLE_INJ_RG + r] = w1.range(64 * j + 37, 64 * j + 32);
        }
    }
PLI_LOOP:
    for (int k = 0; k < PLE_INJ_G; k++) {
#pragma HLS PIPELINE II=1
        pl[k] = pli[layer * PLE_INJ_G + k];
    }

    // ---- MAC1:兩個 port 各算自己的 128 列 ----
    ple_accg_t a0 = 0, a1 = 0;
MAC1_LOOP:
    for (int it = 0; it < PLE_INJ_GW_LAYER; it++) {
#pragma HLS PIPELINE II=1
        const int r = it / PLE_INJ_G_BEATS, b = it % PLE_INJ_G_BEATS;
        ple_w512_t w0 = g0[gbase + it], w1 = g1[gbase + it];
        ap_int<8> x[PLE_INJ_BEAT_B];
        for (int j = 0; j < PLE_INJ_BEAT_B; j++) {
#pragma HLS UNROLL
            x[j] = q1[b * PLE_INJ_BEAT_B + j];
        }
        ple_accg_t s0 = (b == 0 ? (ple_accg_t)0 : a0) + ple_dot64(w0, x);
        ple_accg_t s1 = (b == 0 ? (ple_accg_t)0 : a1) + ple_dot64(w1, x);
        a0 = s0; a1 = s1;
        if (b == PLE_INJ_G_BEATS - 1) {
#ifdef PLE_INJ_MUT_GATE_BOUNDARY
            // 突變:port 邊界列錯位(n=127 與 n=128 對調)
            int n0 = (r == PLE_INJ_RG - 1) ? PLE_INJ_RG : r;
            int n1 = (r == 0) ? PLE_INJ_RG - 1 : PLE_INJ_RG + r;
#else
            int n0 = r, n1 = PLE_INJ_RG + r;
#endif
            acc_g[n0] = s0; acc_g[n1] = s1;
        }
    }

    // ---- Q2 → LUT → ×pli → Q3 ----
    const int32_t mM = PLE_MUL_M[cl];
    const int     mS = PLE_MUL_SH[cl];
GATE_ACT_LOOP:
    for (int n = 0; n < PLE_INJ_G; n++) {
#pragma HLS PIPELINE II=1
        int q2 = ple_requant8((int64_t)acc_g[n], Mg[n], (int)shg[n]);
#ifdef PLE_INJ_MUT_LUT_NO_OFFSET
        int idx = q2 & 0xFF;          // 突變:索引少 +128
#else
        int idx = q2 + 128;
#endif
        int64_t prod = (int64_t)PLE_GELU_LUT[cl][idx] * (int64_t)pl[n];
        int q3v = ple_requant8(prod, mM, mS);
        q3[n] = q3v;
#ifndef __SYNTHESIS__
        ple_inj_dbg.q2[n] = (int8_t)q2;
        ple_inj_dbg.q3[n] = (int8_t)q3v;
#endif
    }
#ifndef __SYNTHESIS__
    for (int k = 0; k < PLE_INJ_D; k++) ple_inj_dbg.q1[k] = (int8_t)q1[k];
#endif

    // ---- MAC2:兩個 port 各算自己的 768 列 ----
    ple_accp_t c0 = 0, c1 = 0;
MAC2_LOOP:
    for (int it = 0; it < PLE_INJ_PW_LAYER; it++) {
#pragma HLS PIPELINE II=1
        const int r = it / PLE_INJ_P_BEATS, b = it % PLE_INJ_P_BEATS;
        ple_w512_t w0 = p0[pbase + it], w1 = p1[pbase + it];
        ap_int<8> x[PLE_INJ_BEAT_B];
        for (int j = 0; j < PLE_INJ_BEAT_B; j++) {
#pragma HLS UNROLL
            x[j] = q3[b * PLE_INJ_BEAT_B + j];
        }
        ple_accp_t s0 = (b == 0 ? (ple_accp_t)0 : c0) + ple_dot64(w0, x);
        ple_accp_t s1 = (b == 0 ? (ple_accp_t)0 : c1) + ple_dot64(w1, x);
        c0 = s0; c1 = s1;
        if (b == PLE_INJ_P_BEATS - 1) {
#ifdef PLE_INJ_MUT_PROJ_BOUNDARY
            // 突變:n=767 與 n=768 對調
            if (r == PLE_INJ_RP - 1) accb1[0] = (int32_t)s0; else accb0[r] = (int32_t)s0;
            if (r == 0) accb0[PLE_INJ_RP - 1] = (int32_t)s1; else accb1[r] = (int32_t)s1;
#else
            accb0[r] = (int32_t)s0; accb1[r] = (int32_t)s1;
#endif
        }
    }

OUT_LOOP:
    for (int n = 0; n < PLE_INJ_D; n++) {
#pragma HLS PIPELINE II=1
        acc_p[n] = (n < PLE_INJ_RP) ? accb0[n] : accb1[n - PLE_INJ_RP];
    }
}

#ifdef PLE_INJ_PREFETCH
// 片上雙緩衝:[parity][word],執行時寫入(可用 URAM;不是常數表)
static ple_w512_t gbuf0[2 * PLE_INJ_GW_LAYER], gbuf1[2 * PLE_INJ_GW_LAYER];
static ple_w512_t pbuf0[2 * PLE_INJ_PW_LAYER], pbuf1[2 * PLE_INJ_PW_LAYER];
static ple_w512_t mbuf0[2 * PLE_INJ_MW_LAYER], mbuf1[2 * PLE_INJ_MW_LAYER];

static void ple_inject_fetch(int l,
    const ple_w512_t *gate_w0, const ple_w512_t *gate_w1,
    const ple_w512_t *proj_w0, const ple_w512_t *proj_w1,
    const ple_w512_t *gate_msh0, const ple_w512_t *gate_msh1)
{
#pragma HLS INLINE
    const int par = l & 1;
FETCH_G:
    for (int i = 0; i < PLE_INJ_GW_LAYER; i++) {
#pragma HLS PIPELINE II=1
        gbuf0[par * PLE_INJ_GW_LAYER + i] = gate_w0[l * PLE_INJ_GW_LAYER + i];
        gbuf1[par * PLE_INJ_GW_LAYER + i] = gate_w1[l * PLE_INJ_GW_LAYER + i];
    }
FETCH_P:
    for (int i = 0; i < PLE_INJ_PW_LAYER; i++) {
#pragma HLS PIPELINE II=1
        pbuf0[par * PLE_INJ_PW_LAYER + i] = proj_w0[l * PLE_INJ_PW_LAYER + i];
        pbuf1[par * PLE_INJ_PW_LAYER + i] = proj_w1[l * PLE_INJ_PW_LAYER + i];
    }
FETCH_M:
    for (int i = 0; i < PLE_INJ_MW_LAYER; i++) {
#pragma HLS PIPELINE II=1
        mbuf0[par * PLE_INJ_MW_LAYER + i] = gate_msh0[l * PLE_INJ_MW_LAYER + i];
        mbuf1[par * PLE_INJ_MW_LAYER + i] = gate_msh1[l * PLE_INJ_MW_LAYER + i];
    }
}
#endif

extern "C" {
void ple_inject_hls(
    const int32_t    *h,
    const int16_t    *pli,
    const ple_w512_t *gate_w0,  const ple_w512_t *gate_w1,
    const ple_w512_t *proj_w0,  const ple_w512_t *proj_w1,
    const ple_w512_t *gate_msh0, const ple_w512_t *gate_msh1,
    int               layer,
#ifdef PLE_INJ_PREFETCH
    int               mode,
    int               pf_layer,
#endif
    int32_t          *acc_p)
{
    const int WD = PLE_INJ_LAYERS * PLE_INJ_GW_LAYER;   // 每 port 的 word 數(depth 只影響 cosim)
#pragma HLS INTERFACE m_axi port=h         offset=slave bundle=gmem_h   depth=1536  max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=pli       offset=slave bundle=gmem_pli depth=8960
#pragma HLS INTERFACE m_axi port=gate_w0   offset=slave bundle=gmem_w0  depth=107520 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=proj_w0   offset=slave bundle=gmem_w0  depth=107520 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=gate_msh0 offset=slave bundle=gmem_w0  depth=560
#pragma HLS INTERFACE m_axi port=gate_w1   offset=slave bundle=gmem_w1  depth=107520 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=proj_w1   offset=slave bundle=gmem_w1  depth=107520 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=gate_msh1 offset=slave bundle=gmem_w1  depth=560
#pragma HLS INTERFACE m_axi port=acc_p     offset=slave bundle=gmem_o   depth=1536  max_write_burst_length=64
#pragma HLS INTERFACE s_axilite port=layer
#ifdef PLE_INJ_PREFETCH
#pragma HLS INTERFACE s_axilite port=mode
#pragma HLS INTERFACE s_axilite port=pf_layer
#pragma HLS BIND_STORAGE variable=gbuf0 type=ram_2p impl=uram
#pragma HLS BIND_STORAGE variable=gbuf1 type=ram_2p impl=uram
#pragma HLS BIND_STORAGE variable=pbuf0 type=ram_2p impl=uram
#pragma HLS BIND_STORAGE variable=pbuf1 type=ram_2p impl=uram
#endif
#pragma HLS INTERFACE s_axilite port=return
    (void)WD;
#ifdef PLE_INJ_PREFETCH
    // DIRECT(mode 0)= 先 fetch 本層再用 buffer 計算(只保留一份計算硬體)
    if (mode == PLE_INJ_MODE_DIRECT || (mode & PLE_INJ_MODE_FETCH)) {
        const int fl = (mode == PLE_INJ_MODE_DIRECT) ? layer : pf_layer;
        ple_inject_fetch(fl, gate_w0, gate_w1, proj_w0, proj_w1, gate_msh0, gate_msh1);
    }
    if (mode == PLE_INJ_MODE_DIRECT || (mode & PLE_INJ_MODE_COMPUTE)) {
        const int par = layer & 1;
        ple_inject_core(h, pli, layer,
                        gbuf0, gbuf1, par * PLE_INJ_GW_LAYER,
                        pbuf0, pbuf1, par * PLE_INJ_PW_LAYER,
                        mbuf0, mbuf1, par * PLE_INJ_MW_LAYER,
                        acc_p);
    }
#else
    const int ml = PLE_CL(layer);   // 突變 WRONG_LAYER 時 msh 也取錯層
    ple_inject_core(h, pli, layer,
                    gate_w0, gate_w1, layer * PLE_INJ_GW_LAYER,
                    proj_w0, proj_w1, layer * PLE_INJ_PW_LAYER,
                    gate_msh0, gate_msh1, ml * PLE_INJ_MW_LAYER,
                    acc_p);
#endif
}
}
