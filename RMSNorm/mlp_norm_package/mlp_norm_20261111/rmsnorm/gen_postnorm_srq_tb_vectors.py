#!/usr/bin/env python3
"""任務 C：三個 post-norm STEP0_MODE=1（SRQ）的 C-sim 向量與 golden 輸出（tb_postnorm_srq.cpp 讀取）。

  python gen_postnorm_srq_tb_vectors.py --sites PLE[,ATTN,MLP] [--real ../../hls/rmsnorm/srq_check/data/postnorm_real_mac_samples.npz]

每個 site 的檔案 tb_data/postsrq_{site}_vectors.bin（little-endian）：
  header: int32 n_cases；case: int32 layer, int32 kind, int32 acc[1536], int32 expected[1536]（delta24 整數）
kind: 0 隨機（真實分布）、1 int32 全範圍、2 全零、3 單一非零、4 mac 極值、5 真實向量、6 理論 MAC 上限 ±MAC_MAX
γ 從 rmsnorm_gamma_table.h / rmsnorm_post_attn_ple_table.h 讀（與 HLS 同一份）。
MAC_MAX[site][layer] = in_features × 128 × max|W_int|（由 checkpoint 權重的 shape / dtype 決定；只讀 metadata）。
"""
import argparse
import glob
import os
import re
import struct
import sys
import numpy as np
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "golden_model"))
import rmsnorm_srq_postnorm_golden as G  # noqa: E402

CKPT = os.path.expanduser(
    "~/.cache/huggingface/hub/models--google--gemma-4-E2B-it-qat-mobile-transformers/snapshots/*/model.safetensors")
GAMMA_SRC = {"MLP": ("rmsnorm_gamma_table.h", "RMSNORM_GAMMA_POST"),
             "ATTN": ("rmsnorm_post_attn_ple_table.h", "RMSNORM_GAMMA_POST_ATTN"),
             "PLE": ("rmsnorm_post_attn_ple_table.h", "RMSNORM_GAMMA_POST_PLE")}
SITE_MOD = {"ATTN": "self_attn.o_proj", "MLP": "mlp.down_proj", "PLE": "per_layer_projection"}
NL, D = 35, 1536


def load_gamma(site):
    fn, name = GAMMA_SRC[site]
    txt = open(os.path.join(HERE, fn), encoding="utf-8", errors="replace").read()
    txt = re.sub(r"//[^\n]*", "", txt)                      # 每列有 // layer 註解
    m = re.search(r"static const int16_t " + name + r"\[35\]\[1536\]\s*=\s*\{(.*?)\};", txt, re.S)
    vals = np.array([int(v) for v in re.findall(r"-?\d+", m.group(1))], dtype=np.int64)
    assert vals.size == NL * D, (site, vals.size)
    return vals.reshape(NL, D)


def mac_max():
    """in_features × 128 × max|W_int|：U8 = 4-bit 打包（每 byte 兩個，|w| ≤ 8），I8 = 8-bit（|w| ≤ 128）。"""
    out = {}
    with safe_open(sorted(glob.glob(CKPT))[0], "pt") as f:
        for site, mod in SITE_MOD.items():
            lst = []
            for L in range(NL):
                sl = f.get_slice(f"model.language_model.layers.{L}.{mod}.weight")
                shape, dt = sl.get_shape(), sl.get_dtype()
                if dt == "U8":
                    n_in, wmax = shape[1] * 2, 8
                else:
                    assert dt == "I8", dt
                    n_in, wmax = shape[1], 128
                lst.append(n_in * 128 * wmax)
            out[site] = lst
    return out


def cases(site, L, tab, rng, real, mmax):
    m = tab[f"m_{site}"][L].astype(np.int64)
    mf = int(tab[f"m_frac_{site}"])
    lim = min(mmax, 2 ** 31 - 1)
    out = []
    for _ in range(3):
        rms = rng.uniform(5, 45)
        qt = rng.standard_normal(D) * rms * rng.uniform(0.5, 1.5, D)
        out.append((0, np.clip(np.rint(qt * 2.0 ** mf / m), -lim, lim).astype(np.int64)))
    out.append((1, rng.integers(-2 ** 31, 2 ** 31, D, dtype=np.int64)))
    out.append((2, np.zeros(D, dtype=np.int64)))
    for qv in (1, -1, -128, 127):
        mac = np.zeros(D, dtype=np.int64)
        i = int(rng.integers(D))
        mac[i] = int(np.rint(qv * 2.0 ** mf / m[i]))
        out.append((3, mac))
    out.append((4, np.full(D, 2 ** 31 - 1, dtype=np.int64)))
    out.append((4, np.full(D, -2 ** 31, dtype=np.int64)))
    out.append((4, np.where(np.arange(D) % 2 == 0, 2 ** 31 - 1, -2 ** 31).astype(np.int64)))
    out.append((6, np.where(rng.random(D) < 0.5, lim, -lim).astype(np.int64)))
    if real is not None and f"{site}_mac_{L}" in real:
        for v in real[f"{site}_mac_{L}"]:
            out.append((5, np.asarray(v, dtype=np.int64)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default="PLE")
    ap.add_argument("--table", default=os.path.join(HERE, "rmsnorm_srq_tables.npz"))
    ap.add_argument("--real", default="")
    ap.add_argument("--mutate", default="")
    ap.add_argument("--outdir", default=os.path.join(HERE, "tb_data"))
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    tab = G.load_tables(a.table)
    real = dict(np.load(a.real)) if a.real else None
    mut = tuple(x for x in a.mutate.split(",") if x)
    rng = np.random.default_rng(a.seed)
    mm = mac_max()
    os.makedirs(a.outdir, exist_ok=True)
    for site in a.sites.split(","):
        gam = load_gamma(site)
        allc = []
        for L in range(NL):
            for kind, acc in cases(site, L, tab, rng, real, mm[site][L]):
                allc.append((L, kind, acc, G.postnorm_srq(site, acc, L, tab, gam[L], mut)))
        path = os.path.join(a.outdir, f"postsrq_{site}_vectors.bin")
        with open(path, "wb") as f:
            f.write(struct.pack("<i", len(allc)))
            for L, kind, acc, exp in allc:
                f.write(struct.pack("<ii", L, kind))
                f.write(acc.astype("<i4").tobytes())
                f.write(exp.astype("<i4").tobytes())
        print(f"{site}: {len(allc)} cases, kinds={np.bincount([c[1] for c in allc], minlength=7).tolist()}, "
              f"MAC_MAX {min(mm[site]):,}~{max(mm[site]):,}, |y| max {max(int(np.abs(c[3]).max()) for c in allc):,} -> {path}")


if __name__ == "__main__":
    main()
