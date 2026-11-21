#!/usr/bin/env python3
"""q_norm / k_norm / v_norm 的整數 golden（任務 D，方案 Q：Step0 折進 INT8 SRQ）。

與 hls/qkv/rmsnorm_qkv_kernel.h 逐位元對應；常數表用 generate_rmsnorm_qkv_const_tables.py
輸出的 .npz（與 rmsnorm_qkv_table.h 同一份數字）。舊的 call_q_norm / call_k_norm / call_v_norm
（rmsnorm_golden_model.py）不動。

  Step0 : q = clamp(round_half_even(mac * M >> M_FRAC), -128, 127)
  Stage1: ssq = Σq²（24 位無號）；mean_sq = ssq / head_dim + eps/S_out²（ms_t, F=24）；下限 2^-12
  Stage2: inv_rms = fast_inv_unit<ms_t, rsq_t>(mean_sq)（bit-exact，fast_inv_unit_python）
  Stage3: y = (q * inv_raw [* γ] + 2^(s-1)) >> s，s = 20 [+ GAMMA_FRAC] - F_T；輸出飽和到 INT16（QKV_SATURATE_OUT=1，預設；mutate 含 "wrap" 時截斷，對應 =0）

mutate（突變測試用）：集合，可含 "half_up"、"no_clamp"、"no_eps"、"wrap"。
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rmsnorm_golden_model import fast_inv_unit_python  # noqa: E402

NUM_Q_HEADS = 8
HD_S, HD_F = 256, 512
KV_SHARED_START = 15
F_T = {"q": 10, "k": 14, "v": 10}
MS_FRAC, INV_FRAC = 24, 20
MS_FLOOR_RAW = 1 << (MS_FRAC - 12)        # 2^-12 @ F=24


def head_dim(layer):
    return HD_F if layer % 5 == 4 else HD_S


def prior_width(layer):
    """該層之前所有層 head_dim 的總和（= k/v/γ 表偏移；q 的 M 表偏移為 8 倍）。"""
    n_full = layer // 5
    return HD_S * (layer - n_full) + HD_F * n_full


def load_tables(npz_path):
    t = np.load(npz_path)
    return {k: t[k] for k in t.files}


def step0_srq(mac, m, m_frac, mutate=()):
    """整數 Step0：mac(int32) * M(int32) >> M_FRAC，half-even，夾位 [-128, 127]。"""
    prod = np.asarray(mac, dtype=np.int64) * np.asarray(m, dtype=np.int64)
    fl = prod >> m_frac                                   # floor
    rem = prod - (fl << m_frac)
    half = np.int64(1) << (m_frac - 1)
    if "half_up" in mutate:
        up = rem >= half
    else:
        up = (rem > half) | ((rem == half) & ((fl & 1) == 1))
    q = fl + up.astype(np.int64)
    if "no_clamp" not in mutate:
        q = np.clip(q, -128, 127)
    return q


def inv_rms_raw(mean_sq_raw):
    """fast_inv_unit<ms_t, rsq_t>，回傳 rsq_t 的 bit pattern（F=20）。"""
    y = fast_inv_unit_python(np.float64(mean_sq_raw) / (1 << MS_FRAC), mode_recip=False)
    return int(round(float(y) * (1 << INV_FRAC)))


def norm_head(q, eps_raw, gamma_int, gamma_frac, f_t, mutate=()):
    """Stage1~3（單一 head）。回傳 (y_int16, y_raw_before_wrap, inv_raw, mean_sq_raw)。"""
    hd = q.size
    ssq = int(np.sum(q.astype(np.int64) ** 2))
    if "no_clamp" not in mutate:
        assert ssq < (1 << 24)
    ssq &= (1 << 24) - 1                                  # ap_uint<24>
    mean_raw = ssq << (MS_FRAC - int(np.log2(hd)))
    if "no_eps" not in mutate:
        mean_raw += int(eps_raw)
    if mean_raw < MS_FLOOR_RAW:
        mean_raw = MS_FLOOR_RAW
    inv = inv_rms_raw(mean_raw)
    p = q.astype(np.int64) * np.int64(inv)
    if gamma_int is not None:
        p = p * gamma_int.astype(np.int64)
        s = INV_FRAC + gamma_frac - f_t
    else:
        s = INV_FRAC - f_t
    y = (p + (np.int64(1) << (s - 1))) >> s
    if "wrap" in mutate:
        y16 = ((y + 32768) & 0xFFFF) - 32768              # hid16_t 截斷（QKV_SATURATE_OUT=0）
    else:
        y16 = np.clip(y, -32768, 32767)                   # 飽和（QKV_SATURATE_OUT=1，預設）
    return y16.astype(np.int64), y, inv, mean_raw


def gamma_vec(tab, proj, layer_idx):
    """γ 整數向量（head_dim 筆）。任務 F 起表為每層一個常數（q 35、k 15 筆）；舊表（逐通道）仍可讀。"""
    g = np.asarray(tab[f"gamma_{proj}"])
    hd = head_dim(layer_idx)
    if g.size == (35 if proj == "q" else KV_SHARED_START):
        return np.full(hd, g[layer_idx], dtype=np.int64)
    prior = prior_width(layer_idx)
    return g[prior: prior + hd]


def _call(proj, mac, layer_idx, tab, mutate=(), return_detail=False):
    hd = head_dim(layer_idx)
    prior = prior_width(layer_idx)
    n_head = NUM_Q_HEADS if proj == "q" else 1
    mf = int(tab["m_frac"]["qkv".index(proj)])
    m = tab[f"m_{proj}"][n_head * prior: n_head * (prior + hd)]
    mac = np.asarray(mac, dtype=np.int64).reshape(-1)
    assert mac.size == n_head * hd, (proj, layer_idx, mac.size)
    q = step0_srq(mac, m, mf, mutate)
    if proj in ("q", "k"):
        g = gamma_vec(tab, proj, layer_idx)
        gf = int(tab["gamma_frac"][0 if proj == "q" else 1])
    else:
        g, gf = None, 0
    eps = int(tab[f"eps_{proj}"][layer_idx])
    out = np.zeros(n_head * hd, dtype=np.int64)
    raw = np.zeros(n_head * hd, dtype=np.int64)
    invs = []
    for h in range(n_head):
        sl = slice(h * hd, (h + 1) * hd)
        out[sl], raw[sl], inv, _ = norm_head(q[sl], eps, g, gf, F_T[proj], mutate)
        invs.append(inv)
    if return_detail:
        return out, dict(q=q, y_raw=raw, inv_raw=invs)
    return out


def call_q_norm_srq(q_mac, layer_idx, tab, mutate=(), return_detail=False):
    """輸入：q_proj MAC（8*head_dim，[head][head_dim]）；輸出 INT16 @ 2^-10。"""
    return _call("q", q_mac, layer_idx, tab, mutate, return_detail)


def call_k_norm_srq(k_mac, layer_idx, tab, mutate=(), return_detail=False):
    """輸入：k_proj MAC（head_dim）；輸出 INT16 @ 2^-14。layer_idx >= 15 回傳 None。"""
    if layer_idx >= KV_SHARED_START:
        return None
    return _call("k", k_mac, layer_idx, tab, mutate, return_detail)


def call_v_norm_srq(v_mac, layer_idx, tab, mutate=(), return_detail=False):
    """輸入：v_proj MAC（head_dim）；輸出 INT16 @ 2^-10，無 γ。layer_idx >= 15 回傳 None。"""
    if layer_idx >= KV_SHARED_START:
        return None
    return _call("v", v_mac, layer_idx, tab, mutate, return_detail)
