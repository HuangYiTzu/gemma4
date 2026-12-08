#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_layer15_accp.py -- 第 15 層串接測試：注入（ple_inject_hls，layer 15）的 golden acc_p
=============================================================================
h   = RMSNorm 同學交接的 acc2.bin（handoff_layer15_20261207/tokNN/）
pli = layer15/data/pli_csim_i16.bin 的第 15 層（tb_layer15_pli 的 C-sim，和板上 out_b 逐位元相同）
注入算法 = ple_inject_golden.inject_layer(fixed=True, wide=True)，和 chain/check_inj_chain.py 同一份
         （它 selftest 0 diff，也和 11/28、12/5 上板 acc_p 逐值相同）。
輸出（layer15/out/）：
  acc_p_tokNN.bin  int32 [1536]          給 RMSNorm 同學（#8 / addB golden 的輸入）
  pli_tokNN.bin    int16 [35][256]       用到的 pli（整個 8960；kernel 讀 pli[15*256 + k]）
  pli_l15_tokNN.bin int16 [256]          只有第 15 層
  SHA256SUMS、README 用的摘要 layer15_accp_info.json
用法：python -X utf8 ple_fusion/layer15/gen_layer15_accp.py [--selftest-first]
"""
import argparse, hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FUSION = os.path.dirname(HERE)
PLE_ROOT = os.path.dirname(FUSION)
sys.path.insert(0, os.path.join(FUSION, "chain"))
import check_inj_chain as cic   # noqa: E402  (load_consts / golden_acc_p / selftest)

LAYER = 15
NAMES = ["tok00", "tok07", "tok15", "tok29"]
IDS = [2, 109, 1031, 32469]
D, G, L = 1536, 256, 35


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--handoff", default=os.path.join(PLE_ROOT, "handoff_layer15_20261207"))
    ap.add_argument("--selftest-first", action="store_true")
    a = ap.parse_args()
    cs = cic.load_consts()
    if a.selftest_first:
        h_all = cic.rd("inj_dump/inject_h_int32.bin", "<i4", (L, cic.S_ALL, D))
        assert cic.selftest(cs, h_all), "注入 golden selftest 失敗"

    dat = os.path.join(HERE, "data")
    ids = np.fromfile(os.path.join(dat, "token_ids_i32.bin"), "<i4")
    assert ids.tolist() == IDS
    pli = np.fromfile(os.path.join(dat, "pli_csim_i16.bin"), "<i2").reshape(len(IDS), L, G)
    h = np.stack([np.fromfile(os.path.join(a.handoff, n, "acc2.bin"), "<i4") for n in NAMES])
    assert h.shape == (4, D)
    assert h.min() >= -(1 << 25) and h.max() < (1 << 25), "acc2 超出 26 bit"
    acc_p = cic.golden_acc_p(cs, h, pli[:, LAYER, :], LAYER).astype(np.int64)
    assert acc_p.min() >= -(1 << 31) and acc_p.max() < (1 << 31)

    out = os.path.join(HERE, "out")
    os.makedirs(out, exist_ok=True)
    info = {"layer": LAYER, "tokens": []}
    sums = []
    for t, n in enumerate(NAMES):
        files = {f"acc_p_{n}.bin": acc_p[t].astype("<i4"), f"pli_{n}.bin": pli[t].astype("<i2"),
                 f"pli_l15_{n}.bin": pli[t, LAYER].astype("<i2")}
        for fn, arr in files.items():
            arr.tofile(os.path.join(out, fn))
            sums.append(f"{hashlib.sha256(arr.tobytes()).hexdigest()}  {fn}")
        r = {"name": n, "id": IDS[t], "h_range": [int(h[t].min()), int(h[t].max())],
             "pli_l15_range": [int(pli[t, LAYER].min()), int(pli[t, LAYER].max())],
             "acc_p_range": [int(acc_p[t].min()), int(acc_p[t].max())]}
        info["tokens"].append(r)
        print(f"  {n} id {IDS[t]:6d}：h [{r['h_range'][0]}, {r['h_range'][1]}]  pli(l15) [{r['pli_l15_range'][0]}, "
              f"{r['pli_l15_range'][1]}]  acc_p [{r['acc_p_range'][0]}, {r['acc_p_range'][1]}]")
    open(os.path.join(out, "SHA256SUMS"), "w").write("\n".join(sums) + "\n")
    json.dump(info, open(os.path.join(out, "layer15_accp_info.json"), "w"), indent=1)
    print(f"[ok] 寫出 {out}/（{len(sums)} 個 bin + SHA256SUMS）")


if __name__ == "__main__":
    main()
