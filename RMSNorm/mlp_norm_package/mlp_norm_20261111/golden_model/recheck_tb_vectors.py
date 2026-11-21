#!/usr/bin/env python3
"""打包用（mlp_norm_20261111）：只用包內檔案，以整數 golden 重算 tb_data 內的期望輸出，確認與向量檔逐元素相同。
不需要 checkpoint、不需要 HLS。在包的根目錄執行：python golden_model/recheck_tb_vectors.py
  pre_ffn ：pre_ffn/tb_data/pfn_vectors.bin  ← golden_model/rmsnorm_pre_ffn_golden.py + pre_ffn/rmsnorm_pre_ffn_table.npz
  post_ffn：rmsnorm/tb_data/postsrq_MLP_vectors.bin ← golden_model/rmsnorm_srq_postnorm_golden.py
            + rmsnorm/rmsnorm_srq_tables.npz（M、eps）+ rmsnorm/rmsnorm_gamma_table.h（RMSNORM_GAMMA_POST）
"""
import os
import re
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "golden_model"))
import rmsnorm_pre_ffn_golden as PF          # noqa: E402
import rmsnorm_srq_postnorm_golden as PO     # noqa: E402

D = 1536


def check_pre_ffn():
    tab = PF.load_tables(os.path.join(ROOT, "pre_ffn", "rmsnorm_pre_ffn_table.npz"))
    assert str(tab["scale_source"]) == "checkpoint"
    raw = np.fromfile(os.path.join(ROOT, "pre_ffn", "tb_data", "pfn_vectors.bin"), np.uint8)
    n = int(raw[:4].view(np.int32)[0])
    rec = 12 + 4 * D + D
    bad = 0
    for c in range(n):
        b = raw[4 + c * rec: 4 + (c + 1) * rec]
        L = int(b[:4].view(np.int32)[0])
        x = b[12:12 + 4 * D].view(np.int32).astype(np.int64)
        ex = b[12 + 4 * D:].view(np.int8).astype(np.int64)
        bad += int((PF.pre_ffn(x[None, :], L, tab)[0] != ex).sum())
    print(f"[pre_ffn ] {n} cases：golden 重算 vs 向量檔 {bad} mismatch")
    return bad


def load_gamma_post():
    txt = open(os.path.join(ROOT, "rmsnorm", "rmsnorm_gamma_table.h"), encoding="utf-8", errors="replace").read()
    txt = re.sub(r"//[^\n]*", "", txt)
    m = re.search(r"static const int16_t RMSNORM_GAMMA_POST\[35\]\[1536\]\s*=\s*\{(.*?)\};", txt, re.S)
    g = np.array([int(v) for v in re.findall(r"-?\d+", m.group(1))], np.int64)
    assert g.size == 35 * D
    return g.reshape(35, D)


def check_post_ffn():
    tab = PO.load_tables(os.path.join(ROOT, "rmsnorm", "rmsnorm_srq_tables.npz"))
    gam = load_gamma_post()
    raw = np.fromfile(os.path.join(ROOT, "rmsnorm", "tb_data", "postsrq_MLP_vectors.bin"), np.int32)
    n = int(raw[0])
    rec = 2 + 2 * D
    bad = 0
    for c in range(n):
        r = raw[1 + c * rec: 1 + (c + 1) * rec]
        L = int(r[0])
        acc = r[2:2 + D].astype(np.int64)
        ex = r[2 + D:].astype(np.int64)
        bad += int((PO.postnorm_srq("MLP", acc, L, tab, gam[L]) != ex).sum())
    print(f"[post_ffn] {n} cases：golden 重算 vs 向量檔 {bad} mismatch")
    return bad


if __name__ == "__main__":
    tot = check_pre_ffn() + check_post_ffn()
    print("*** PASS" if tot == 0 else f"*** FAIL ({tot})")
    sys.exit(1 if tot else 0)
