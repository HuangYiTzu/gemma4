#!/usr/bin/env python3
"""stage2_ple_branch 測資產生器(2026-11-27)。只在原專案 rmsnorm_verification/ 內可執行(要用專案的 golden);
交接包裡的 data/ 已是產生好的結果,庭慈不需要重跑。

  python -I gen_ple_branch_vectors.py <rmsnorm_verification 根目錄> <輸出 data/ 目錄>

產生兩個檔(little-endian):
1) ple_branch_vectors.bin:注入之後的真實資料串接(注入 → #8 → addB)
   char magic[8] = "PLEBR001"; int32 n
   每筆:int32 layer, token
         int32 acc2[1536]   = inj_dump/inject_h_int32.bin[layer][token](= addA(has_mlp=1) 的 tap_out,也是注入的 h)
         int32 acc_p[1536]  = inj_dump/inject_acc_p_int32.bin[layer][token](注入輸出 = #8 輸入)
         int32 ple[1536]    = golden_model/rmsnorm_srq_postnorm_golden.postnorm_srq("PLE", acc_p, layer)(#8 輸出 delta24)
         int16 r_out[1536]  = qat_verification/residual_fmt.residual_stage_B(acc2, ple, layer)(addB 輸出)
   token 抽樣:TOKENS(每層相同),35 層全取。
2) addA_hasmlp_vectors_subset.bin:hls/residual/tb_data/addA_hasmlp_vectors.bin 的子集(同格式 "ADDAHM01",原樣複製記錄):
   RAND 全部 140、BOUND 全部 245、REAL 每層前 2 筆(70)。
"""
import os
import re
import struct
import sys
import numpy as np

ROOT = os.path.abspath(sys.argv[1])
OUT = os.path.abspath(sys.argv[2])
sys.path.insert(0, os.path.join(ROOT, "golden_model"))
sys.path.insert(0, os.path.join(ROOT, "qat_verification"))
import rmsnorm_srq_postnorm_golden as G  # noqa: E402
from residual_fmt import residual_stage_B  # noqa: E402

NL, S, D = 35, 124, 1536
TOKENS = (0, 1, 62, 123)
RMS = os.path.join(ROOT, "hls", "rmsnorm")
DUMP = os.path.join(ROOT, "hls", "ple_inject", "data", "inj_dump")


def load_gamma_ple():
    txt = open(os.path.join(RMS, "rmsnorm_post_attn_ple_table.h"), encoding="utf-8", errors="replace").read()
    txt = re.sub(r"//[^\n]*", "", txt)
    m = re.search(r"static const int16_t RMSNORM_GAMMA_POST_PLE\[35\]\[1536\]\s*=\s*\{(.*?)\};", txt, re.S)
    v = np.array([int(x) for x in re.findall(r"-?\d+", m.group(1))], dtype=np.int64)
    assert v.size == NL * D
    return v.reshape(NL, D)


def main():
    os.makedirs(OUT, exist_ok=True)
    h = np.memmap(os.path.join(DUMP, "inject_h_int32.bin"), "<i4", "r", shape=(NL, S, D))
    ap = np.memmap(os.path.join(DUMP, "inject_acc_p_int32.bin"), "<i4", "r", shape=(NL, S, D))
    tab = G.load_tables(os.path.join(RMS, "rmsnorm_srq_tables.npz"))
    gam = load_gamma_ple()
    n = 0
    dmax = rmax = 0
    with open(os.path.join(OUT, "ple_branch_vectors.bin"), "wb") as f:
        f.write(b"PLEBR001" + struct.pack("<i", NL * len(TOKENS)))
        for L in range(NL):
            for t in TOKENS:
                acc2 = np.array(h[L, t], dtype=np.int64)
                accp = np.array(ap[L, t], dtype=np.int64)
                ple = np.asarray(G.postnorm_srq("PLE", accp, L, tab, gam[L]), dtype=np.int64)
                assert np.all(np.abs(ple) < (1 << 23)), "delta24 超出 24 bit"
                assert np.all(np.abs(acc2) < (1 << 25)), "acc2 超出 26 bit"
                r = residual_stage_B(acc2, ple, L)
                f.write(struct.pack("<ii", L, t))
                f.write(acc2.astype("<i4").tobytes() + accp.astype("<i4").tobytes()
                        + ple.astype("<i4").tobytes() + r.astype("<i2").tobytes())
                n += 1
                dmax = max(dmax, int(np.abs(ple).max()))
                rmax = max(rmax, int(np.abs(r).max()))
    print(f"ple_branch_vectors.bin: {n} 筆(35 層 × token {TOKENS}),|ple| max {dmax},|r_out| max {rmax}")

    src = os.path.join(ROOT, "hls", "residual", "tb_data", "addA_hasmlp_vectors.bin")
    R = 12 + 2 * D + 4 * D * 5 + 2 * D
    keep, real_cnt = [], {}
    with open(src, "rb") as f:
        assert f.read(8) == b"ADDAHM01"
        tot = struct.unpack("<i", f.read(4))[0]
        for _ in range(tot):
            rec = f.read(R)
            cat, L, _hp = struct.unpack("<iii", rec[:12])
            if cat in (0, 1) or (cat == 2 and real_cnt.get(L, 0) < 2):
                keep.append(rec)
                if cat == 2:
                    real_cnt[L] = real_cnt.get(L, 0) + 1
    with open(os.path.join(OUT, "addA_hasmlp_vectors_subset.bin"), "wb") as f:
        f.write(b"ADDAHM01" + struct.pack("<i", len(keep)))
        for rec in keep:
            f.write(rec)
    print(f"addA_hasmlp_vectors_subset.bin: {len(keep)} / {tot} 筆")


if __name__ == "__main__":
    main()
