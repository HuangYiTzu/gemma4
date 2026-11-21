#!/usr/bin/env python3
"""任務 C：三個 post-norm（ATTN / MLP / PLE）STEP0_MODE = 1（方案 Q）的整數 golden。

與 hls/rmsnorm/rmsnorm_kernel.h 的 STEP0_MODE == 1 分支逐位元對應；常數表用
generate_rmsnorm_srq_tables.py 輸出的 .npz（M、M_FRAC、eps，與 rmsnorm_srq_tables.h 同一份數字），
γ 用現有的 RMSNORM_GAMMA_POST / _POST_ATTN / _POST_PLE（F=8，由 tb 向量產生器從 .h 讀出後傳入）。
Step0 與 rsqrt 直接沿用任務 D 的實作（rmsnorm_qkv_srq_golden.step0_srq / inv_rms_raw）。舊函式不動。

  Step0 : q = clamp(round_half_even(acc * M >> M_FRAC), -128, 127)
  Stage1: ssq = Σq²（25 位無號，1536 * 128^2 < 2^25）
          mean_sq = (ms_t)(ssq * inv_d)，inv_d = (ms_t)(1/1536) = 10923 / 2^24（與既有 Stage1 同一個 inv_d）
          mean_sq += eps/S_out²；mean_sq < 2^-12 → 2^-12（只在 mode 1）
  Stage2: inv_rms = fast_inv_unit<ms_t, rsq_t>(mean_sq)
  Stage3: y = (q * inv_raw * γ + 2^20) >> 21，21 = RSQ_T_FRAC(20) + GAMMA_POST_FRAC(8) - F_OUT(7)；
          輸出 delta24_t（不飽和；24 位元截斷，真實資料遠小於上限）

mutate：集合，可含 "half_up"、"no_clamp"、"no_eps"、"old_floor"（mean_sq < 1 → 1）、"no_floor"。
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rmsnorm_qkv_srq_golden import step0_srq, inv_rms_raw  # noqa: E402  任務 D 的同一個實作

D = 1536
MS_FRAC = 24
INV_D_RAW = 10923                  # (ms_t)(1.0/1536)，AP_RND：round(2^24 / 1536) = 10923
MS_FLOOR_RAW = 1 << (MS_FRAC - 12)  # 2^-12
MS_ONE_RAW = 1 << MS_FRAC
GAMMA_FRAC, F_OUT, RSQ_FRAC = 8, 7, 20
STAGE3_SHIFT = RSQ_FRAC + GAMMA_FRAC - F_OUT    # 21
SITES = ("ATTN", "MLP", "PLE")


def load_tables(npz_path):
    t = np.load(npz_path)
    return {k: t[k] for k in t.files}


def stage1_mean_raw(q, eps_raw, mutate=()):
    ssq = int(np.sum(q.astype(np.int64) ** 2))
    if "no_clamp" not in mutate:
        assert ssq < (1 << 25)
    mean_raw = ssq * INV_D_RAW
    if "no_eps" not in mutate:
        mean_raw += int(eps_raw)
    if "old_floor" in mutate:
        mean_raw = max(mean_raw, MS_ONE_RAW)
    elif "no_floor" not in mutate:
        mean_raw = max(mean_raw, MS_FLOOR_RAW)
    return mean_raw


def postnorm_srq(site, acc, layer_idx, tab, gamma_row, mutate=(), return_detail=False):
    """acc：Linear 的 INT32 MAC（1536），gamma_row：該層 γ 整數（F=8）。回傳 delta24 整數（int64 陣列）。"""
    assert site in SITES
    acc = np.asarray(acc, dtype=np.int64).reshape(-1)
    assert acc.size == D
    m = tab[f"m_{site}"][layer_idx].astype(np.int64)
    mf = int(tab[f"m_frac_{site}"])
    q = step0_srq(acc, m, mf, mutate)
    mean_raw = stage1_mean_raw(q, tab[f"eps_{site}"][layer_idx], mutate)
    inv = inv_rms_raw(mean_raw) if mean_raw > 0 else 0
    p = q.astype(np.int64) * np.int64(inv) * np.asarray(gamma_row, dtype=np.int64)
    y = (p + (np.int64(1) << (STAGE3_SHIFT - 1))) >> STAGE3_SHIFT
    y24 = ((y + (1 << 23)) & 0xFFFFFF) - (1 << 23)          # delta24_t（不飽和，截斷）
    if return_detail:
        return y24, dict(q=q, mean_raw=mean_raw, inv_raw=inv, y_raw=y)
    return y24
