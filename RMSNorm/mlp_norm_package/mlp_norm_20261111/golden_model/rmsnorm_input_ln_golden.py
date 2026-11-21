#!/usr/bin/env python3
"""input_layernorm 整數 golden（任務 F，2026-11-05）：位元精確複製 hls/input_ln/rmsnorm_input_ln_kernel.h。

  input_ln(x_int[..., 1536], L, tab, mutate=()) → INT8 code（int64 陣列）
x_int：stored residual INT16 @ F=7。tab：hls/input_ln/rmsnorm_input_ln_table.npz（c, c_frac, eps）。
mutate（突變測試用）：half_up、no_clamp、lo127、no_eps；c_frac_minus4 / 錯層由表或呼叫端處理。
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rmsnorm_qkv_srq_golden import inv_rms_raw  # noqa: E402  fast_inv_unit<ms_t, rsq_t> 的位元精確模型

D = 1536
INV_D_RAW = 10923                  # (ms_t)(1.0/1536)，AP_RND：round(2^24 / 1536)
MS_FRAC, INV_FRAC = 24, 20
MS_FLOOR_RAW = 1 << (MS_FRAC - 12)
_INV = {}


def load_tables(path):
    return dict(np.load(path))


def _inv(mean_raw):
    out = np.empty(mean_raw.size, np.int64)
    for i, m in enumerate(mean_raw.reshape(-1).tolist()):
        v = _INV.get(m)
        if v is None:
            v = _INV[m] = inv_rms_raw(m)
        out[i] = v
    return out.reshape(mean_raw.shape)


def stage12(x, L, tab, mutate=()):
    """回傳 inv_raw（每列一個）。"""
    x = np.asarray(x, np.int64)
    assert x.shape[-1] == D and np.abs(x).max(initial=0) <= 32768
    ssq = (x * x).sum(-1)
    assert ssq.max(initial=0) < (1 << 41)
    mean_raw = ssq * INV_D_RAW                    # ssq × (ms_t)(1/1536)，F=24 精確
    if "no_eps" not in mutate:
        mean_raw = mean_raw + int(tab["eps"][L])
    mean_raw = np.maximum(mean_raw, MS_FLOOR_RAW)
    assert mean_raw.max(initial=0) < (1 << (32 + MS_FRAC))
    return _inv(mean_raw)


def input_ln(x, L, tab, mutate=(), c_layer=None):
    """c_layer：突變測試用（γ / s_in 用錯層時取第幾層的 C）。"""
    x = np.asarray(x, np.int64)
    inv = stage12(x, L, tab, mutate)
    cl = L if c_layer is None else c_layer
    c = tab["c"][cl * D:(cl + 1) * D].astype(np.int64)
    shift = INV_FRAC + int(tab["c_frac"][cl])
    t = x * inv[..., None]
    assert np.abs(t).max(initial=0) < (1 << 32)   # 實際上限 √1536 × 2^20 ≈ 2^25.3；確保 t × C 在 int64 內
    p = t * c
    return requant(p, shift, mutate)


def requant(p, shift, mutate=()):
    """全寬乘積 p 的 round-half-even 右移 shift 位 + 夾位 [-128, 127]（與 HLS 的 iln_requant 相同）。"""
    p = np.asarray(p, np.int64)
    fl = p >> shift
    rem = p - (fl << shift)
    half = np.int64(1) << (shift - 1)
    if "half_up" in mutate:
        up = rem >= half
    else:
        up = (rem > half) | ((rem == half) & ((fl & 1) == 1))
    q = fl + up
    if "no_clamp" in mutate:
        return ((q + 128) & 0xFF) - 128           # 不夾位時 HLS 的 (act8_t) 轉型會繞回
    return np.clip(q, -127 if "lo127" in mutate else -128, 127)
