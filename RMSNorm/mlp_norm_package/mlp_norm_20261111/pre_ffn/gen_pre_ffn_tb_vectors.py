#!/usr/bin/env python3
"""pre_feedforward_layernorm（方案 Q）C-sim 向量（tb_data/pfn_vectors.bin，給 tb_pre_ffn.cpp）（任務 K 步驟 C6）。
以 hls/input_ln/gen_input_ln_tb_vectors.py 為範本。

每層（0～34）：
  rand    ：常態 acc1，rms 從 2^3 到 2^14（F=7 整數單位）各一筆
  outlier ：常態 acc1 + 少數極端通道（±32767 ~ ±2^20），強迫夾位、測 INT16 以外的寬值
  extreme ：全元素 = 該層實測最大 |acc1|（正、負各一，步驟 A 的 data/acc1_stats.json）、全 0、單一非零 −2^25、
            支援界限：全元素 65,535（rms 剛好在界內）與 65,536（剛好超出 → mean_sq 飽和）、全 −2^25 / 全 2^25−1（飽和）
  real    ：data/acc1_real_samples.npz（步驟 A：硬體忠實路徑的真實 acc1，每層 64 token）
另產生 tb_data/pfn_requant_unit.bin：requant 單元測試（shift 35～44，−131～131 每 0.5 一組，含所有 .5 tie、
  ±127.5 / −128.5 夾位邊界，以及 tie ±1 LSB）。格式 int32 n；每筆 int64 p、int32 shift、int32 預期 code。
格式（little-endian）：int32 ncase；每筆 int32[3] = (layer, kind, saturated)、int32[1536] x、int8[1536] 預期 code。
--table / --out 給突變測試用（錯表）。
"""
import argparse
import json
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "golden_model"))
import rmsnorm_pre_ffn_golden as G  # noqa: E402

KIND = {"rand": 0, "outlier": 1, "extreme": 2, "real": 3}
REAL = os.path.join(HERE, "data", "acc1_real_samples.npz")
STATS = os.path.join(HERE, "data", "acc1_stats.json")
XMAX = (1 << 25) - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=os.path.join(HERE, "rmsnorm_pre_ffn_table.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "tb_data", "pfn_vectors.bin"))
    a = ap.parse_args()
    tab = G.load_tables(a.table)
    r = np.random.default_rng(2026_11_10)
    real = np.load(REAL)
    amax = {row["layer"]: row["max_abs"] for row in json.load(open(STATS, encoding="utf-8"))["rows"]}
    cases = []
    for L in range(35):
        for e in range(3, 15):
            cases.append((L, "rand", np.clip(np.rint(r.normal(0, 2.0 ** e, G.D)), -XMAX - 1, XMAX)))
        for _ in range(4):
            x = np.rint(r.normal(0, 2.0 ** r.uniform(4, 11), G.D))
            idx = r.choice(G.D, 4, replace=False)
            x[idx] = r.choice([-32768, 32767, -(1 << 20), 1 << 20, -40000, 50000], 4)
            cases.append((L, "outlier", np.clip(x, -XMAX - 1, XMAX)))
        one = np.zeros(G.D); one[L * 37 % G.D] = -(1 << 25)
        for x in (np.full(G.D, amax[L]), np.full(G.D, -amax[L]), np.zeros(G.D), one,
                  np.full(G.D, 65535), np.full(G.D, -65536), np.full(G.D, -(1 << 25)), np.full(G.D, XMAX)):
            cases.append((L, "extreme", x))
        for x in real[f"acc1_{L}"]:
            cases.append((L, "real", x))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    n_clamp = n_sat = 0
    sat_layers = set()
    with open(a.out, "wb") as f:
        np.array([len(cases)], np.int32).tofile(f)
        for L, k, x in cases:
            x = np.asarray(x, np.int64)
            y, sat = G.pre_ffn(x[None, :], L, tab, return_sat=True)
            y, sat = y[0], bool(sat[0])
            n_clamp += int((np.abs(y) >= 127).sum())
            n_sat += sat
            if sat:
                sat_layers.add(L)
            assert not (sat and k != "extreme"), (L, k)
            np.array([L, KIND[k], int(sat)], np.int32).tofile(f)
            x.astype(np.int32).tofile(f)
            y.astype(np.int8).tofile(f)
    unit = []
    for sh in range(35, 45):
        for v2 in range(-262, 263):
            base = v2 * (1 << (sh - 1))
            for d in (-1, 0, 1):
                unit.append((base + d, sh))
    with open(os.path.join(os.path.dirname(a.out), "pfn_requant_unit.bin"), "wb") as f:
        np.array([len(unit)], np.int32).tofile(f)
        for pv, sh in unit:
            np.array([pv], np.int64).tofile(f)
            np.array([sh, int(G.requant(np.array([pv]), sh)[0])], np.int32).tofile(f)
    print(f"requant unit：{len(unit)} 組")
    print(f"{len(cases)} cases；|code| ≥ 127 的元素 {n_clamp}；超出支援範圍（mean_sq 飽和）的 case {n_sat}"
          f"（{len(sat_layers)} 層）")


if __name__ == "__main__":
    main()
