#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_chain_vectors.py -- 產生「前段 → G1 → 後段」串接 testbench 的 golden 測資
=============================================================================
輸入（都在 ple 資料夾內，不需要模型）：
  ple_fusion/bdry/                    codes_int8 / proj_acc_int32 / tok_scale_f32 / tok_q_u32 / token_ids_i32
  ple_fusion/plmp_bin_output/         plmp_weight_int8_logical.bin、w_scale_f32.bin、per_layer_projection_norm_gamma_f32.bin
  ple_lut/lut_bin/                    ple_quantized.bin、ple_scale.bin（PLE LUT，真實資料）
輸出（ple_fusion/chain_data/，raw little-endian、無 header）：
  ple_f32.bin            float32 [5][8960]  每個 token 的 PLE（ple_lut_golden.ple_lut_lookup）
  norm_standin_f32.bin   float32 [5][8960]  標準 float32 RMSNorm（ple_fusion_golden.rmsnorm_standin）
  y_golden_f32.bin       float32 [5][8960]  (norm_standin + ple) × float32(1/√2)
  out_golden_i16.bin     int16   [5][8960]  INT16 @2^-10（ple_add_golden.ple_add_to_int16）
  addtest_norm_f32.bin / addtest_ple_f32.bin / addtest_out_i16.bin   [N]  後段單元測試：.5 平手、飽和、一般值
  chain_info.json        說明與統計
合成的全 0 碼 token（id = -1）沒有自己的 PLE，借用第 0 個 token（tok_scale 最小，167959）的 PLE。
用法：PYTHONUTF8=1 python gen_chain_vectors.py
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FUSION = os.path.dirname(HERE)
PLE_ROOT = os.path.dirname(FUSION)
sys.path.insert(0, FUSION)
sys.path.insert(0, os.path.join(PLE_ROOT, "ple_lut"))

from ple_proj_golden import ple_projection, tok_scale_to_q, HIDDEN, NUM_LAYERS, PLE_DIM, PROJ_N  # noqa: E402
from ple_fusion_golden import rmsnorm_standin                                                  # noqa: E402
from ple_add_golden import ple_add_to_int16, INV_SQRT2, OUT_SCALE                              # noqa: E402
from ple_lut_golden import load_bins, ple_lut_lookup                                           # noqa: E402

F32 = np.float32
EPS = 1e-6
OUT = os.path.join(FUSION, "chain_data")


def rd(rel, dtype, shape=None):
    a = np.fromfile(os.path.join(FUSION, rel), dtype=dtype)
    return a.reshape(shape) if shape is not None else a


def addtest_vectors(rng):
    """後段單元測試：讓 y×1024 剛好落在 .5（測 RNE）、超過 ±32（測飽和）、以及一般值。p=0 時 n+p 精確。"""
    norms, ples = [], []
    ties = 0
    for k in list(range(-40, 41)) + list(rng.integers(-32000, 32000, 400)):
        t = F32((int(k) + 0.5) * OUT_SCALE)                       # 目標 y：剛好 x.5 LSB
        s0 = F32(t / INV_SQRT2)
        for s in (s0, np.nextafter(s0, F32(np.inf)), np.nextafter(s0, F32(-np.inf))):
            if F32(F32(s) * INV_SQRT2) == t:
                norms.append(s); ples.append(F32(0)); ties += 1
                break
    for v in (45.0, 46.0, 100.0, -45.0, -46.0, -100.0, 45.25, -45.25):   # ×1/√2 後超過 ±32 → 飽和
        norms.append(F32(v)); ples.append(F32(0))
    for v in (0.0, -0.0, 1e-30, -1e-30):
        norms.append(F32(v)); ples.append(F32(0))
    n = rng.normal(0, 8, 2000).astype(F32); p = rng.normal(0, 3, 2000).astype(F32)
    norms += list(n); ples += list(p)
    n = np.array(norms, dtype=F32); p = np.array(ples, dtype=F32)
    _, q = ple_add_to_int16(n, p)
    return n, p, q.astype(np.int16), ties


def main():
    os.makedirs(OUT, exist_ok=True)
    S = 5
    codes = rd("bdry/codes_int8.bin", np.int8, (S, HIDDEN))
    acc = rd("bdry/proj_acc_int32.bin", "<i4", (S, NUM_LAYERS, PLE_DIM))
    tok_scale = rd("bdry/tok_scale_f32.bin", "<f4")
    tok_q = rd("bdry/tok_q_u32.bin", "<u4")
    ids = rd("bdry/token_ids_i32.bin", "<i4")
    w_scale = rd("plmp_bin_output/w_scale_f32.bin", "<f4")
    gamma = rd("plmp_bin_output/per_layer_projection_norm_gamma_f32.bin", "<f4")
    Wq = rd("plmp_bin_output/plmp_weight_int8_logical.bin", np.int8, (PROJ_N, HIDDEN))
    assert np.array_equal(rd("bdry/w_scale_f32.bin", "<f4"), w_scale), "bdry 與 plmp_bin_output 的 w_scale 不同"

    # 前段 golden 重新算一次，確認 bdry 檔一致
    acc2 = ple_projection(codes, Wq)
    assert np.array_equal(acc2, acc), "bdry/proj_acc_int32.bin 與 ple_projection(codes, Wq) 不一致"
    assert np.array_equal(tok_scale_to_q(tok_scale), tok_q.astype(np.int64)), "tok_q 與 tok_scale 不一致"
    print("[ok] bdry：acc 與 ple_projection 逐值相同；tok_q = round_half_even(tok_scale × 2^26)")

    # PLE（真實 LUT）
    q_tab, s_tab = load_bins(os.path.join(PLE_ROOT, "ple_lut", "lut_bin", "ple_quantized.bin"),
                             os.path.join(PLE_ROOT, "ple_lut", "lut_bin", "ple_scale.bin"))
    ple_ids = np.where(ids >= 0, ids, ids[0]).astype(np.int64)
    ple = ple_lut_lookup(ple_ids, q_tab, s_tab).astype(F32)
    del q_tab, s_tab

    normed = rmsnorm_standin(acc, w_scale, tok_scale, gamma, EPS).astype(F32)
    y, out = ple_add_to_int16(normed, ple)
    out16 = out.astype(np.int16)

    ple.astype("<f4").tofile(os.path.join(OUT, "ple_f32.bin"))
    normed.astype("<f4").tofile(os.path.join(OUT, "norm_standin_f32.bin"))
    y.astype("<f4").tofile(os.path.join(OUT, "y_golden_f32.bin"))
    out16.astype("<i2").tofile(os.path.join(OUT, "out_golden_i16.bin"))

    rng = np.random.default_rng(2026)
    an, ap_, aq, ties = addtest_vectors(rng)
    an.astype("<f4").tofile(os.path.join(OUT, "addtest_norm_f32.bin"))
    ap_.astype("<f4").tofile(os.path.join(OUT, "addtest_ple_f32.bin"))
    aq.astype("<i2").tofile(os.path.join(OUT, "addtest_out_i16.bin"))

    sat = int(np.sum((out16 == 32767) | (out16 == -32768)))
    info = {
        "tokens": [int(i) for i in ids], "ple_token_ids": [int(i) for i in ple_ids],
        "note": "id=-1 為合成全 0 碼，PLE 借用 tokens[0]（tok_scale 最小的 token）的 PLE",
        "eps": EPS, "inv_sqrt2_f32_hex": hex(int(np.array(INV_SQRT2, dtype=F32).view(np.uint32))),
        "norm_absmax": float(np.abs(normed).max()), "ple_absmax": float(np.abs(ple).max()),
        "y_absmax": float(np.abs(y).max()), "out_saturated": sat,
        "addtest_count": int(an.size), "addtest_ties": ties,
    }
    json.dump(info, open(os.path.join(OUT, "chain_info.json"), "w"), indent=1, ensure_ascii=False)
    print(f"[ok] 寫出 {OUT}")
    for s in range(S):
        print(f"  token {ids[s]:7d}（PLE 用 {ple_ids[s]:7d}）：|norm|max={np.abs(normed[s]).max():.4f} "
              f"|ple|max={np.abs(ple[s]).max():.4f} |y|max={np.abs(y[s]).max():.4f}")
    print(f"  INT16 飽和個數 {sat}；後段單元測試 {an.size} 個值（其中 .5 平手 {ties} 個）；1/√2 float32 = {info['inv_sqrt2_f32_hex']}")


if __name__ == "__main__":
    main()
