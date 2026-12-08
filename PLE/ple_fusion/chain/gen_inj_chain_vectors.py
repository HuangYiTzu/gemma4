#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_inj_chain_vectors.py -- 步驟 2(PLE 融合模組 → 注入 kernel)的 PLE 端測資,124 個 token
=============================================================================
輸入(本機,不需要模型):
  inj_chain/            token_ids / codes / tok_scale / tok_q / proj_acc(Colab 的 export_chain_inputs.py 產生)
  inj_dump/             inject_token_ids_i32.bin(核對 token 順序)、inject_pli_int16.bin(浮點模型的 pli,只做參考比較)
  ple_fusion/plmp_bin_output/   前段權重、w_scale、G1 的 γ
  ple_lut/lut_bin/              PLE LUT
輸出(寫進 inj_chain/,小端、無 header):
  ple_f32.bin            float32 [124][8960]   Host 每個 token 寫進 ple_b
  out_golden_i16.bin     int16   [124][8960]   標準 float32 RMSNorm 版的後段輸出(上板 out_b 應在 ±1 LSB 內,同 bdry 的驗法)
用法:python -X utf8 chain/gen_inj_chain_vectors.py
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
from ple_add_golden import ple_add_to_int16                                                    # noqa: E402
from ple_lut_golden import load_bins, ple_lut_lookup                                           # noqa: E402

F32 = np.float32
EPS = 1e-6
CH = os.path.join(PLE_ROOT, "inj_chain")
N = NUM_LAYERS * PLE_DIM


def main():
    ids = np.fromfile(os.path.join(CH, "token_ids_i32.bin"), "<i4")
    S = len(ids)
    ids_dump = np.fromfile(os.path.join(PLE_ROOT, "inj_dump", "inject_token_ids_i32.bin"), "<i4")
    assert np.array_equal(ids, ids_dump), "inj_chain 與 inj_dump 的 token id 不同"
    codes = np.fromfile(os.path.join(CH, "codes_int8.bin"), np.int8).reshape(S, HIDDEN)
    tok_scale = np.fromfile(os.path.join(CH, "tok_scale_f32.bin"), "<f4")
    tok_q = np.fromfile(os.path.join(CH, "tok_q_u32.bin"), "<u4")
    acc = np.fromfile(os.path.join(CH, "proj_acc_int32.bin"), "<i4").reshape(S, NUM_LAYERS, PLE_DIM)
    Wq = np.fromfile(os.path.join(FUSION, "plmp_bin_output", "plmp_weight_int8_logical.bin"), np.int8).reshape(PROJ_N, HIDDEN)
    w_scale = np.fromfile(os.path.join(FUSION, "plmp_bin_output", "w_scale_f32.bin"), "<f4")
    gamma = np.fromfile(os.path.join(FUSION, "plmp_bin_output", "per_layer_projection_norm_gamma_f32.bin"), "<f4")

    assert set(np.unique(codes).tolist()) <= {-2, -1, 0, 1}
    assert np.array_equal(ple_projection(codes, Wq).reshape(acc.shape), acc), "proj_acc 與本機權重重算不一致"
    assert np.array_equal(tok_scale_to_q(tok_scale), tok_q.astype(np.int64)), "tok_q 與 tok_scale 不一致"
    print(f"[ok] {S} 個 token:id 與 inj_dump 相同;前段 acc 用本機權重重算逐值相同;tok_q = round_half_even(tok_scale × 2^26)")

    q_tab, s_tab = load_bins(os.path.join(PLE_ROOT, "ple_lut", "lut_bin", "ple_quantized.bin"),
                             os.path.join(PLE_ROOT, "ple_lut", "lut_bin", "ple_scale.bin"))
    ple = ple_lut_lookup(ids.astype(np.int64), q_tab, s_tab).astype(F32).reshape(S, N)
    del q_tab, s_tab
    normed = rmsnorm_standin(acc, w_scale, tok_scale, gamma, EPS).astype(F32).reshape(S, N)
    _, out = ple_add_to_int16(normed, ple)
    out16 = out.astype(np.int16).reshape(S, N)

    ple.astype("<f4").tofile(os.path.join(CH, "ple_f32.bin"))
    out16.astype("<i2").tofile(os.path.join(CH, "out_golden_i16.bin"))

    # 參考:PLE 融合模組(整數路徑)的輸出 vs 浮點模型的 pli(inj_dump),兩者本來就不會逐值相同
    pli = np.fromfile(os.path.join(PLE_ROOT, "inj_dump", "inject_pli_int16.bin"), "<i2").reshape(NUM_LAYERS, S, PLE_DIM)
    pli = pli.transpose(1, 0, 2).reshape(S, N).astype(np.int64)
    d = np.abs(out16.astype(np.int64) - pli)
    sat = int(np.sum((out16 == 32767) | (out16 == -32768)))
    info = {"S": S, "out_saturated": sat, "vs_float_pli": {"exact": float(np.mean(d == 0)), "le1": float(np.mean(d <= 1)),
            "max_abs_diff_lsb": int(d.max()), "mean_abs_diff_lsb": float(d.mean())}}
    json.dump(info, open(os.path.join(CH, "ple_side_info.json"), "w"), indent=1, ensure_ascii=False)
    print(f"[ok] 寫出 inj_chain/ple_f32.bin、out_golden_i16.bin(INT16 飽和 {sat} 個)")
    v = info["vs_float_pli"]
    print(f"  參考:PLE 融合輸出 vs 浮點模型 pli(inj_dump):逐值相同 {v['exact']:.2%}、±1 內 {v['le1']:.2%}、"
          f"最大差 {v['max_abs_diff_lsb']} LSB({v['max_abs_diff_lsb'] / 1024:.4f})、平均 {v['mean_abs_diff_lsb']:.2f} LSB")


if __name__ == "__main__":
    main()
