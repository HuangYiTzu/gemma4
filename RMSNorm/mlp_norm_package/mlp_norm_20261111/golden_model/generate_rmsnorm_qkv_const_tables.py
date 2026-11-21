#!/usr/bin/env python3
"""產生 rmsnorm_qkv_table.h（q_norm / k_norm / v_norm，方案 Q：Step0 折進 INT8 SRQ）。

Step0：q = clamp(round_half_even(mac * M >> M_FRAC), -128, 127)
       M = round(s_in * ws[c] / S_out * 2^M_FRAC)，逐表（Q / K / V）選 M_FRAC：
       取使 max|M| < 2^31 的最大 M_FRAC，並要求 min|M| >= 2^15，做不到就報錯。
Stage1：mean_sq = ssq / head_dim + eps / S_out^2，QKV_EPS_OVER_S2_* 以 ms_t 原始整數（F=24）存放。
γ 量化沿用 ref/ 草稿的 choose_gamma_frac（q / k 各一個 frac）。
任務 F（2026-11-05）：γ 在 checkpoint 中每層所有通道相同，表縮成每層一個值（q 35 筆、k 15 筆）。
  量化後逐層檢查所有通道的整數是否完全相同，任何一層不同就 assert 失敗並印出層號。

輸入：extract_qkv_ckpt_scales.py 產生的 npz（或 SYNTHETIC，只供 csynth）。
輸出：rmsnorm_qkv_table.h，以及同名 .npz（整數表，給 Python golden 用同一份數字）。

突變測試用（不可用於正式表）：--m-frac Q=16,... 強制 M_FRAC；--denom starget 分母改用 S_target。
"""
import argparse
import os
import numpy as np

HD_S, HD_F = 256, 512
NUM_Q_HEADS = 8
KV_SHARED_START = 15
EPS = 1e-6
MS_FRAC = 24                       # ms_t = ap_ufixed<56,32>
M_MIN, M_MAX = 1 << 15, 1 << 31    # min|M| >= 2^15、max|M| < 2^31
S_TARGET = {"q": 2.0 ** -10, "k": 2.0 ** -14, "v": 2.0 ** -10}
N_LAYERS = {"q": 35, "k": KV_SHARED_START, "v": KV_SHARED_START}


def head_dim(layer):
    return HD_F if layer % 5 == 4 else HD_S


def choose_gamma_frac(gammas):          # 與 ref/generate_rmsnorm_qkv_const_tables.py 相同
    peak = max(float(np.max(np.abs(g))) for g in gammas)
    f = 0
    while f < 15 and peak * (1 << (f + 1)) <= 32767:
        f += 1
    return f


def quant_gamma(g, frac):
    q = np.rint(np.asarray(g, dtype=np.float64) * (1 << frac)).astype(np.int64)
    assert q.min() >= -32768 and q.max() <= 32767
    return q


def per_layer_gamma(qs, name):
    """量化後的 γ 每層所有通道必須完全相同；回傳每層一個整數。"""
    bad = [L for L, q in enumerate(qs) if np.unique(q).size != 1]
    assert not bad, f"gamma_{name}: 第 {bad} 層的 γ 各通道不同，不能縮成每層一個常數"
    return np.array([int(q[0]) for q in qs], dtype=np.int64)


def choose_m_frac(ratio, name):
    """最大的 M_FRAC 使 max|M| < 2^31；再檢查 min|M| >= 2^15。"""
    amax, amin = float(np.max(np.abs(ratio))), float(np.min(np.abs(ratio)))
    f = 0
    while np.rint(amax * 2.0 ** (f + 1)) < M_MAX:
        f += 1
    if np.rint(amin * 2.0 ** f) < M_MIN:
        raise SystemExit(f"!! M_{name}: 無法同時滿足 min|M|>=2^15 與 max|M|<2^31 "
                         f"(ratio {amin:.3e}~{amax:.3e}, 跨 {amax / amin:.0f} 倍)，可能需要 int64 表")
    return f


def fmt(name, ctype, arr):
    body = ",".join(str(int(x)) for x in arr)
    return f"static const {ctype} {name}[{len(arr)}] = {{{body}}};\n"


def synthetic():
    r = np.random.default_rng(1)
    d = {}
    for L in range(35):
        hd = head_dim(L)
        s_in = r.uniform(0.02, 1.5)
        for p in ("q", "k", "v"):
            if p != "q" and L >= KV_SHARED_START:
                continue
            n = NUM_Q_HEADS * hd if p == "q" else hd
            d[f"{p}_sin_{L}"] = np.float64(s_in)
            d[f"{p}_sout_{L}"] = np.float64(r.uniform(0.02, 3.0))
            d[f"{p}_ws_{L}"] = r.uniform(0.002, 0.02, n)
        d[f"q_gamma_{L}"] = np.full(hd, r.uniform(0.9, 1.1))       # 與 checkpoint 相同：每層常數
        if L < KV_SHARED_START:
            d[f"k_gamma_{L}"] = np.full(hd, r.uniform(0.05, 0.15))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", help="extract_qkv_ckpt_scales.py 的輸出；填 SYNTHETIC 則用亂數資料（只能跑 csynth）")
    ap.add_argument("-o", "--out", default="rmsnorm_qkv_table.h")
    ap.add_argument("--m-frac", default="", help="突變測試用：強制 M_FRAC，例如 q=16,k=16,v=16")
    ap.add_argument("--denom", choices=("sout", "starget"), default="sout", help="突變測試用：M 的分母")
    a = ap.parse_args()
    force = {k: int(v) for k, v in (kv.split("=") for kv in a.m_frac.split(",") if kv)}
    if a.npz == "SYNTHETIC":
        d = synthetic()
        print("!! 使用亂數資料，僅供 csynth")
    else:
        d = dict(np.load(a.npz))

    m_tab, m_frac, eps_tab = {}, {}, {}
    for p in ("q", "k", "v"):
        ratios, eps = [], []
        for L in range(N_LAYERS[p]):
            hd = head_dim(L)
            ws = np.asarray(d[f"{p}_ws_{L}"], dtype=np.float64).reshape(-1)
            assert ws.size == (NUM_Q_HEADS * hd if p == "q" else hd), (p, L, ws.size)
            s_out = float(d[f"{p}_sout_{L}"])
            denom = s_out if a.denom == "sout" else S_TARGET[p]
            ratios.append(float(d[f"{p}_sin_{L}"]) * ws / denom)
            eps.append(int(np.rint(EPS / s_out ** 2 * (1 << MS_FRAC))))
        ratio = np.concatenate(ratios)
        f = force[p] if p in force else choose_m_frac(ratio, p.upper())
        m = np.rint(ratio * 2.0 ** f).astype(np.int64)
        if p not in force and a.denom == "sout":
            assert np.abs(m).max() < M_MAX and np.abs(m).min() >= M_MIN
        else:
            print(f"!! 突變：M_{p.upper()} 未檢查位寬（M_FRAC={f}, denom={a.denom}）")
            m = np.clip(m, -(M_MAX - 1), M_MAX - 1)
        m_tab[p], m_frac[p], eps_tab[p] = m, f, np.array(eps, dtype=np.int64)
        print(f"M_{p.upper()}: {m.size} 筆, M_FRAC={f}, |M| {np.abs(m).min()} ~ {np.abs(m).max()} "
              f"(2^{np.log2(np.abs(m).min()):.1f} ~ 2^{np.log2(np.abs(m).max()):.1f}); "
              f"eps/S_out^2 raw(F=24) {eps_tab[p].min()} ~ {eps_tab[p].max()}")
    assert m_tab["q"].size == 86016 and m_tab["k"].size == 4608 and m_tab["v"].size == 4608

    gq = [np.asarray(d[f"q_gamma_{L}"]).reshape(-1) for L in range(35)]
    gk = [np.asarray(d[f"k_gamma_{L}"]).reshape(-1) for L in range(KV_SHARED_START)]
    fq, fk = choose_gamma_frac(gq), choose_gamma_frac(gk)
    gqq = per_layer_gamma([quant_gamma(g, fq) for g in gq], "q")
    gkq = per_layer_gamma([quant_gamma(g, fk) for g in gk], "k")
    assert gqq.size == 35 and gkq.size == KV_SHARED_START
    print(f"gamma_q frac={fq}, gamma_k frac={fk}")

    with open(a.out, "w", encoding="utf-8") as fo:
        fo.write("// 自動產生，勿手改。由 hls/qkv/generate_rmsnorm_qkv_const_tables.py 產生（方案 Q）。\n")
        fo.write(f"// 來源：{'SYNTHETIC（亂數，只供 csynth）' if a.npz == 'SYNTHETIC' else os.path.basename(a.npz)}"
                 f"{'' if a.denom == 'sout' and not force else '  !! 突變表'}\n")
        fo.write("#ifndef RMSNORM_QKV_TABLE_H\n#define RMSNORM_QKV_TABLE_H\n#include <stdint.h>\n\n")
        for p in ("q", "k", "v"):
            fo.write(f"#define QKV_STEP0_M_FRAC_{p.upper()} {m_frac[p]}\n")
        fo.write(f"#define QKV_GAMMA_Q_FRAC {fq}\n#define QKV_GAMMA_K_FRAC {fk}\n\n")
        fo.write("// Step0 M = round(s_in * ws[c] / S_out * 2^M_FRAC)，逐層串接（q 每層 8*head_dim 筆）\n")
        for p in ("q", "k", "v"):
            fo.write(fmt(f"QKV_STEP0_M_{p.upper()}", "int32_t", m_tab[p]))
        fo.write("// γ（不加 1），每層一個常數（checkpoint 中每層所有通道相同），q 的 8 個 head 共用\n")
        fo.write(fmt("QKV_GAMMA_Q", "int16_t", gqq))
        fo.write(fmt("QKV_GAMMA_K", "int16_t", gkq))
        fo.write("// eps / S_out^2，ms_t 原始整數（F=24），每層一個\n")
        for p in ("q", "k", "v"):
            fo.write(fmt(f"QKV_EPS_OVER_S2_{p.upper()}", "uint32_t", eps_tab[p]))
        fo.write("\n#endif\n")
    np.savez(os.path.splitext(a.out)[0] + ".npz",
             m_q=m_tab["q"], m_k=m_tab["k"], m_v=m_tab["v"],
             m_frac=np.array([m_frac["q"], m_frac["k"], m_frac["v"]]),
             gamma_q=gqq, gamma_k=gkq, gamma_frac=np.array([fq, fk]),
             eps_q=eps_tab["q"], eps_k=eps_tab["k"], eps_v=eps_tab["v"])
    print("wrote", a.out)


if __name__ == "__main__":
    main()
