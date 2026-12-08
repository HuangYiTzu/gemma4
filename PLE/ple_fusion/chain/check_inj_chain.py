#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_inj_chain.py -- 步驟 2(PLE → out_b → 注入)上板 / 模擬結果的本機比對
=============================================================================
注入的答案要用「硬體實際算出的 out_b」當 pli 重算(PLE 整數路徑和浮點模型的 pli 本來就不同),
所以 Host(INJ_MODE=chain)存下 out_b 與 acc_p,這裡用 ple_inject_golden.inject_layer 重算並逐值比對。

輸入:
  --run-dir DIR   裡面有 Host 寫出的 chain_out_i16.bin、chain_acc_p_int32.bin、chain_run_info.txt
  本機:inj_dump/(h)、inj_const/(Q1/Q3 M+shift、gate M+shift、GELU LUT)、
        ple_inject_bin_output_npc2/*_logical.bin(注入權重)、inj_chain/out_golden_i16.bin
用法:
  python -X utf8 chain/check_inj_chain.py --selftest           只驗證本腳本:用 dump 的 pli 重算,必須等於 inject_acc_p_int32.bin
  python -X utf8 chain/check_inj_chain.py --run-dir <資料夾>    比對上板 / 模擬結果
"""
import argparse, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PLE_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PLE_ROOT)
from ple_inject_golden import inject_layer  # noqa: E402

L, S_ALL, D, G = 35, 124, 1536, 256
N = L * G


def rd(rel, dtype, shape):
    return np.fromfile(os.path.join(PLE_ROOT, rel), dtype=dtype).reshape(shape)


def load_consts():
    cdir = "inj_const"
    Mres, shres = rd(f"{cdir}/res_M_i32.bin", "<i4", (L,)), rd(f"{cdir}/res_shift_i8.bin", "i1", (L,))
    Mg, shg = rd(f"{cdir}/gate_M_i32.bin", "<i4", (L, G)), rd(f"{cdir}/gate_shift_i8.bin", "i1", (L, G))
    Mmul, shmul = rd(f"{cdir}/mul_M_i32.bin", "<i4", (L,)), rd(f"{cdir}/mul_shift_i8.bin", "i1", (L,))
    lut = rd(f"{cdir}/gelu_lut_i16.bin", "<i2", (L, G)).astype(np.int32)
    Wg = rd("ple_inject_bin_output_npc2/ple_gate_w_int8_logical.bin", "i1", (L, G, D))
    Wp = rd("ple_inject_bin_output_npc2/ple_proj_w_int8_logical.bin", "i1", (L, D, G))
    i64 = lambda a: np.asarray(a, np.int64)
    return [{"Wg": Wg[l], "Wp": Wp[l], "Mres": i64([Mres[l]]), "shres": i64([shres[l]]),
             "Mg": i64(Mg[l]), "shg": i64(shg[l]), "Mmul": i64([Mmul[l]]), "shmul": i64([shmul[l]]),
             "m_res": None, "m_g": None, "m_mul": None, "lut": lut[l]} for l in range(L)]


def golden_acc_p(cs, h, pli_tl, l):
    """h [T,1536] int、pli_tl [T,256] int16 → acc_p [T,1536](硬體版 M+shift,wide=True)。"""
    return inject_layer(h.astype(np.int64), pli_tl.astype(np.int64), cs[l], fixed=True, wide=True)["acc_p"]


def selftest(cs, h_all):
    pli = rd("inj_dump/inject_pli_int16.bin", "<i2", (L, S_ALL, G))
    ref = rd("inj_dump/inject_acc_p_int32.bin", "<i4", (L, S_ALL, D))
    bad = 0
    for l in range(L):
        bad += int(np.sum(golden_acc_p(cs, h_all[l], pli[l], l) != ref[l]))
    print(f"[selftest] 用 dump 的 pli 重算 35 層 × 124 token:與 inject_acc_p_int32.bin 不同 {bad} 個 → {'PASS' if bad == 0 else 'FAIL'}")
    return bad == 0


def check_run(cs, h_all, run_dir):
    info = open(os.path.join(run_dir, "chain_run_info.txt")).read().split("\n")
    T = int(info[0].split()[1])
    layers = [int(x) for x in info[1].split()[1:]]
    NL = len(layers)
    out = np.fromfile(os.path.join(run_dir, "chain_out_i16.bin"), "<i2").reshape(T, L, G)
    accp = np.fromfile(os.path.join(run_dir, "chain_acc_p_int32.bin"), "<i4").reshape(T, NL, D)
    outg = rd("inj_chain/out_golden_i16.bin", "<i2", (S_ALL, L, G))[:T]
    pli_f = rd("inj_dump/inject_pli_int16.bin", "<i2", (L, S_ALL, G))
    d = np.abs(out.astype(np.int64) - outg)
    print(f"[PLE 端] {T} 個 token:out_b vs out_golden 逐值相同 {np.mean(d == 0):.2%},|差| > 1 的 {int(np.sum(d > 1))} 個,最大差 {int(d.max())}")
    bad_tot = 0
    for li, l in enumerate(layers):
        g = golden_acc_p(cs, h_all[l, :T], out[:, l, :], l)
        nb = int(np.sum(g != accp[:, li, :]))
        bad_tot += nb
        if nb:
            t, n = np.argwhere(g != accp[:, li, :])[0]
            print(f"  [不一致] 層 {l}:{nb} 個(第一個 token {t} index {n}:硬體 {accp[t, li, n]},答案 {g[t, n]})")
    print(f"[注入] {T} token × {NL} 層,pli = 硬體 out_b:acc_p 與重算答案不同 {bad_tot} 個 → {'PASS(逐值相同)' if bad_tot == 0 else 'FAIL'}")
    # 參考:如果拿浮點模型的 pli 當答案,會差多少(說明為什麼要重算)
    diff_ref = 0
    ref = rd("inj_dump/inject_acc_p_int32.bin", "<i4", (L, S_ALL, D))
    for li, l in enumerate(layers):
        diff_ref += int(np.sum(ref[l, :T] != accp[:, li, :]))
    print(f"  參考:和 inject_acc_p_int32.bin(浮點 pli 的答案)不同 {diff_ref} / {T * NL * D} 個(預期不是 0)")
    _ = pli_f
    return bad_tot == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run-dir", default=None)
    a = ap.parse_args()
    cs = load_consts()
    h_all = rd("inj_dump/inject_h_int32.bin", "<i4", (L, S_ALL, D))
    ok = True
    if a.selftest:
        ok &= selftest(cs, h_all)
    if a.run_dir:
        ok &= check_run(cs, h_all, a.run_dir)
    if not a.selftest and not a.run_dir:
        ap.print_help()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
