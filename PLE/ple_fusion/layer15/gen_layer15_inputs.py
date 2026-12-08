#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_layer15_inputs.py -- 第 15 層單層串接測試（RMSNorm 同學 2026-12-07 交接）的 PLE 前段輸入
=============================================================================
4 個 token（id 2, 109, 1031, 32469，順序 tok00 / tok07 / tok15 / tok29）。
不需要模型：碼和 tok_scale 從 Host 的 embedding bin 解（Downloads/embed_quantized.bin、embed_scale.bin，
就是 safetensors 的原始 bytes），PLE 從 ple_lut/lut_bin/ 查。
先用 inj_chain/（Colab 從 safetensors 匯出的 124 個 token）驗證解法逐值相同，才寫檔。

輸出（ple_fusion/layer15/data/，小端、無 header，格式和 bdry/ 相同）：
  token_ids_i32.bin  int32 [4]
  codes_int8.bin     int8  [4][1536]
  tok_scale_f32.bin  float32 [4]
  tok_q_u32.bin      uint32 [4]      round_half_even(tok_scale × 2^26)
  proj_acc_int32.bin int32 [4][8960] 前段 golden
  ple_f32.bin        float32 [4][8960]
  norm_standin_f32.bin float32 [4][8960]   標準 float32 RMSNorm（只用來檢查 G1 誤差 ≤ 2^-12）
  out_golden_i16.bin int16 [4][8960]   替身版後段輸出（只用來檢查 ≤ 1 LSB；真正的 pli 是 C-sim 算的）
用法：python -X utf8 ple_fusion/layer15/gen_layer15_inputs.py [--embed-dir <放 embed_quantized.bin 的資料夾，repo 裡是 embedding_bin>]
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FUSION = os.path.dirname(HERE)
PLE_ROOT = os.path.dirname(FUSION)
sys.path.insert(0, FUSION)
sys.path.insert(0, os.path.join(PLE_ROOT, "ple_lut"))

from ple_proj_golden import (decode_offset_binary_2bit, ple_projection, tok_scale_to_q,  # noqa: E402
                             HIDDEN, NUM_LAYERS, PLE_DIM, PROJ_N)
from ple_fusion_golden import rmsnorm_standin                                            # noqa: E402
from ple_add_golden import ple_add_to_int16                                              # noqa: E402
from ple_lut_golden import load_bins, ple_lut_lookup                                     # noqa: E402

IDS = [2, 109, 1031, 32469]
NAMES = ["tok00", "tok07", "tok15", "tok29"]
ROW = HIDDEN // 4   # 384 bytes / token


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed-dir", default=os.path.join(os.path.expanduser("~"), "Downloads"))
    a = ap.parse_args()
    qf, sf = os.path.join(a.embed_dir, "embed_quantized.bin"), os.path.join(a.embed_dir, "embed_scale.bin")
    vocab = os.path.getsize(qf) // ROW
    assert os.path.getsize(qf) == vocab * ROW and os.path.getsize(sf) == vocab * 4, "embedding bin 大小不對"
    eq = np.memmap(qf, np.uint8, "r", shape=(vocab, ROW))
    es = np.memmap(sf, "<f4", "r", shape=(vocab,))

    # ---- 1. 驗證：解 inj_chain 的 124 個 token，要和 Colab（safetensors）匯出的逐值相同 ----
    ch = os.path.join(PLE_ROOT, "inj_chain")
    ids_v = np.fromfile(os.path.join(ch, "token_ids_i32.bin"), "<i4").astype(np.int64)
    codes_v = np.fromfile(os.path.join(ch, "codes_int8.bin"), np.int8).reshape(len(ids_v), HIDDEN)
    ts_v = np.fromfile(os.path.join(ch, "tok_scale_f32.bin"), "<f4")
    c_bad = int(np.sum(decode_offset_binary_2bit(np.asarray(eq[ids_v])) != codes_v))
    s_bad = int(np.sum(np.asarray(es[ids_v]).view("<u4") != ts_v.view("<u4")))
    print(f"[驗證] 本機 embedding bin vs inj_chain（Colab safetensors）{len(ids_v)} 個 token：碼不同 {c_bad}、tok_scale 不同 {s_bad}")
    assert c_bad == 0 and s_bad == 0, "解法不一致，停止"

    # ---- 2. 4 個 token ----
    ids = np.array(IDS, np.int64)
    S = len(ids)
    codes = decode_offset_binary_2bit(np.asarray(eq[ids]))
    tok_scale = np.asarray(es[ids]).astype(np.float32)
    tok_q = tok_scale_to_q(tok_scale)
    assert set(np.unique(codes).tolist()) <= {-2, -1, 0, 1}
    assert tok_q.min() >= 830319 and tok_q.max() <= 7353222, "tok_q 超出全詞表範圍"
    Wq = np.fromfile(os.path.join(FUSION, "plmp_bin_output", "plmp_weight_int8_logical.bin"), np.int8).reshape(PROJ_N, HIDDEN)
    w_scale = np.fromfile(os.path.join(FUSION, "plmp_bin_output", "w_scale_f32.bin"), "<f4")
    gamma = np.fromfile(os.path.join(FUSION, "plmp_bin_output", "per_layer_projection_norm_gamma_f32.bin"), "<f4")
    acc = ple_projection(codes, Wq).reshape(S, NUM_LAYERS, PLE_DIM)
    q_tab, s_tab = load_bins(os.path.join(PLE_ROOT, "ple_lut", "lut_bin", "ple_quantized.bin"),
                             os.path.join(PLE_ROOT, "ple_lut", "lut_bin", "ple_scale.bin"))
    N = NUM_LAYERS * PLE_DIM
    ple = ple_lut_lookup(ids, q_tab, s_tab).astype(np.float32).reshape(S, N)
    del q_tab, s_tab
    normed = rmsnorm_standin(acc, w_scale, tok_scale, gamma, 1e-6).astype(np.float32).reshape(S, N)
    _, out = ple_add_to_int16(normed, ple)

    d = os.path.join(HERE, "data")
    os.makedirs(d, exist_ok=True)
    files = {"token_ids_i32.bin": ids.astype("<i4"), "codes_int8.bin": codes.astype(np.int8),
             "tok_scale_f32.bin": tok_scale.astype("<f4"), "tok_q_u32.bin": tok_q.astype("<u4"),
             "proj_acc_int32.bin": acc.reshape(S, N).astype("<i4"), "ple_f32.bin": ple.astype("<f4"),
             "norm_standin_f32.bin": normed.astype("<f4"), "out_golden_i16.bin": out.astype("<i2").reshape(S, N)}
    for name, arr in files.items():
        arr.tofile(os.path.join(d, name))
    json.dump({"ids": IDS, "names": NAMES, "tok_scale": tok_scale.tolist(), "tok_q": tok_q.tolist(),
               "acc_absmax": int(np.abs(acc).max())}, open(os.path.join(d, "inputs_info.json"), "w"), indent=1)
    for s in range(S):
        print(f"  {NAMES[s]} id {IDS[s]:6d}：tok_scale {tok_scale[s]:.7g}  tok_q {tok_q[s]}  |acc|max {np.abs(acc[s]).max()}")
    print(f"[ok] 寫出 {d}/（{len(files)} 個 bin）")


if __name__ == "__main__":
    main()
