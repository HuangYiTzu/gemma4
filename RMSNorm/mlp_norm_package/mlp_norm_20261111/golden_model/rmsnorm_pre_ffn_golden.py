#!/usr/bin/env python3
"""pre_feedforward_layernorm（方案 Q）整數 golden（任務 K 步驟 C，2026-11-10）：
位元精確複製 hls/pre_ffn/rmsnorm_pre_ffn_kernel.h。

  pre_ffn(x[..., 1536], L, tab, mutate=(), c_layer=None) → INT8 code（int64 陣列）
  stage12(x, L, tab, mutate=()) → (inv_raw, saturated)
x：acc1 = r_in + attn，整數 @ F=7（|x| < 2^25）。tab：hls/pre_ffn/rmsnorm_pre_ffn_table.npz（c, c_frac, eps）。
mutate（突變測試用）：half_up、no_clamp、lo127、no_eps；c_frac_minus4 / 錯層由表或 c_layer 處理。
支援範圍：mean_raw = ssq × 10923 + eps ≤ 2^56 − 1（整數 rms < 65,536）。超出時飽和到 2^56 − 1，
stage12 回傳 saturated = True（HLS 行為相同，不繞回）。
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rmsnorm_input_ln_golden import requant, _inv, INV_D_RAW, MS_FLOOR_RAW, INV_FRAC  # noqa: E402

D = 1536
X_BITS = 26
MS_RAW_MAX = (1 << 56) - 1


def load_tables(path):
    return dict(np.load(path))


def stage12(x, L, tab, mutate=()):
    x = np.asarray(x, np.int64)
    assert x.shape[-1] == D
    assert np.abs(x).max(initial=0) <= (1 << (X_BITS - 1)), "輸入超出 acc2_t（26 位）"
    ssq = (x * x).sum(-1)                              # x² ≤ 2^50，ssq ≤ 1536 × 2^50 < 2^61：int64 精確
    eps = 0 if "no_eps" in mutate else int(tab["eps"][L])
    if ssq.max(initial=0) < (1 << 49):                 # 一般情況：ssq × 10923 + eps < 2^63
        mraw = ssq * INV_D_RAW + eps
        sat = mraw > MS_RAW_MAX
        mraw = np.minimum(mraw, MS_RAW_MAX)
    else:                                              # 接近 / 超出支援範圍：Python 整數
        mo = np.vectorize(lambda v: int(v) * INV_D_RAW + eps, otypes=[object])(ssq)
        sat = np.vectorize(lambda v: v > MS_RAW_MAX, otypes=[bool])(mo)
        mraw = np.vectorize(lambda v: min(v, MS_RAW_MAX), otypes=[np.int64])(mo)
    mraw = np.maximum(mraw, MS_FLOOR_RAW)
    return _inv(np.asarray(mraw, np.int64)), sat


def pre_ffn(x, L, tab, mutate=(), c_layer=None, return_sat=False):
    x = np.asarray(x, np.int64)
    inv, sat = stage12(x, L, tab, mutate)
    cl = L if c_layer is None else c_layer
    c = tab["c"][cl * D:(cl + 1) * D].astype(np.int64)
    shift = INV_FRAC + int(tab["c_frac"][cl])
    t = x * inv[..., None]
    if np.abs(t).max(initial=0) < (1 << 31):           # 一般情況：t × C < 2^62，int64 精確
        y = requant(t * c, shift, mutate)
    else:                                              # 極端輸入（飽和或接近界限）：用 Python 整數
        y = _requant_obj(t.astype(object) * c.astype(object), shift, mutate)
    return (y, sat) if return_sat else y


def _requant_obj(p, shift, mutate):
    def one(v):
        fl = v >> shift
        rem = v - (fl << shift)
        half = 1 << (shift - 1)
        up = rem >= half if "half_up" in mutate else (rem > half or (rem == half and (fl & 1) == 1))
        q = fl + int(up)
        if "no_clamp" in mutate:
            return ((q + 128) & 0xFF) - 128
        return min(max(q, -127 if "lo127" in mutate else -128), 127)
    return np.vectorize(one, otypes=[np.int64])(p)
