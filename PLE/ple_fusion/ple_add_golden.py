#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ple_add_golden.py  --  PLE 融合模組「後段」golden(你負責的部分)
=================================================================
輸入:  norm_out : RMSNorm 同學輸出的 FP32 [S,35,256]
       ple      : Host 傳來的 PLE LUT float32 [S,35,256]
流程:  sum = norm_out + ple            (float32)
       y   = sum * float32(1/sqrt(2))   (float32)
       out = clamp(rint(y / 2^-10), -32768, 32767)   -> INT16   <- 轉換在 x1/sqrt(2) 之後

為什麼轉換放在 x1/sqrt(2) 之後:
  全詞表統計 sum 的 |max| = 35.5 > 32(INT16 @ 2^-10 的範圍),但 x1/sqrt(2) 之後 |max| = 25.10 < 32,
  零溢位。若先轉 INT16 再乘 1/sqrt(2),sum 會飽和。
浮點段(加、乘)與硬體比對要用容許誤差(1 ulp 等級);轉成 INT16 後,若浮點結果相同則整數逐值相同,
但落在 .5 邊界的值可能因浮點最後一位不同而差 1 個 LSB -> 比對允許 |diff| <= 1 LSB 並回報比例。
運算順序固定為 (norm + ple) * c;改成 norm*c + ple*c 會在 float32 最後一位不同,要和 HLS 一致。
"""
import numpy as np

F32 = np.float32
INV_SQRT2 = F32(2.0 ** -0.5)
OUT_SCALE = 2.0 ** -10
OUT_BITS = 16


def quantize_out(x, scale=OUT_SCALE, bits=OUT_BITS):
    """float32 -> 有號整數:round-half-to-even + 飽和。scale 為 2 的冪次時除法精確。"""
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    return np.clip(np.rint(x.astype(F32) / F32(scale)), lo, hi).astype(np.int32)


def ple_add_scale(norm_out, ple):
    """-> float32 (norm+ple)*1/sqrt(2)(量化前)。"""
    return (norm_out.astype(F32) + ple.astype(F32)) * INV_SQRT2


def ple_add_to_int16(norm_out, ple):
    y = ple_add_scale(norm_out, ple)
    return y, quantize_out(y)


def compare_int(hw, golden, tol_lsb=1):
    """硬體 INT16 vs golden:回報完全相同比例與最大 LSB 差。"""
    d = np.abs(hw.astype(np.int64) - golden.astype(np.int64))
    return float(np.mean(d == 0)), int(d.max()), bool(d.max() <= tol_lsb)


def selftest():
    t = np.array([0.5, 1.5, 2.5, -0.5, -1.5, 1e9, -1e9], dtype=F32) * F32(OUT_SCALE)
    assert quantize_out(t).tolist() == [0, 2, 2, 0, -2, 32767, -32768]
    print("[ok] quantize_out:RNE 與 INT16 飽和正確")
    rng = np.random.default_rng(1)
    n = rng.normal(0, 8, (4, 35, 256)).astype(F32); p = rng.normal(0, 3, (4, 35, 256)).astype(F32)
    y, q = ple_add_to_int16(n, p)
    assert q.shape == n.shape and q.min() >= -32768 and q.max() <= 32767
    ref = ((n.astype(np.float64) + p) * 2 ** -0.5)
    err = np.max(np.abs(q * OUT_SCALE - ref))
    assert err <= OUT_SCALE / 2 + 1e-5, err
    print(f"[ok] 後段:還原後與 float64 參考最大差 {err:.2e}(上限 scale/2 = {OUT_SCALE/2:.2e})")
    # 順序示範:先轉 INT16 再乘 1/sqrt(2) 會飽和
    big = np.array([35.5], dtype=F32)
    assert quantize_out(big)[0] == 32767 and quantize_out(big * INV_SQRT2)[0] < 32767
    print("[ok] sum=35.5 先轉會飽和(32767),乘 1/sqrt(2) 後轉不會 -> 轉換放在 x1/sqrt(2) 之後")
    f, m, ok = compare_int(q, q); assert f == 1.0 and m == 0 and ok


if __name__ == "__main__":
    selftest()
