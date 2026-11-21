#!/usr/bin/env python3
"""任務 C：三個 post-norm 的 Step0 SRQ 常數表（方案 Q），產生 hls/rmsnorm/rmsnorm_srq_tables.h。

  M[l][n] = round(s_in × ws[n] / S_out × 2^M_FRAC)       （ATTN = o_proj、MLP = down_proj、PLE = per_layer_projection）
  M_FRAC：逐表選，沿用任務 D 的 choose_m_frac（hls/qkv/generate_rmsnorm_qkv_const_tables.py，直接 import 同一個函式）
          → 使 max|M| < 2^31 的最大 M_FRAC，且 min|M| ≥ 2^15，做不到就報錯
  RMSNORM_EPS_OVER_S2_*[35] = round(eps / S_out² × 2^24)（ms_t 原始整數，F=24），eps = 1e-6
  γ：沿用現有表（RMSNORM_GAMMA_POST / _POST_ATTN / _POST_PLE，F = RMSNORM_GAMMA_POST_FRAC = 8），本檔不產生。

checkpoint 只用 safetensors.safe_open 逐一讀取需要的張量。
同時輸出 .npz（整數表與原始 scale），給 golden 與一致性檢查用同一份數字。
突變測試用：--m-frac ATTN=16,...；--denom old（分母改為舊 Step0 單位 S_STEP0 = 2^-5，不含 K）。
"""
import argparse
import glob
import os
import sys
import numpy as np
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "hls", "qkv"))
from generate_rmsnorm_qkv_const_tables import choose_m_frac, M_MIN, M_MAX  # noqa: E402  任務 D 的同一個函式

CKPT = os.path.expanduser(
    "~/.cache/huggingface/hub/models--google--gemma-4-E2B-it-qat-mobile-transformers/snapshots/*/model.safetensors")
NL, D = 35, 1536
EPS = 1e-6
MS_FRAC = 24
S_STEP0_OLD = 2.0 ** -5
SITES = {"ATTN": "self_attn.o_proj", "MLP": "mlp.down_proj", "PLE": "per_layer_projection"}


def extract(path):
    d = {}
    with safe_open(path, "pt") as f:
        for L in range(NL):
            for tag, mod in SITES.items():
                pre = f"model.language_model.layers.{L}.{mod}."
                d[f"{tag}_sin_{L}"] = float(f.get_tensor(pre + "input_activation_scale").float())
                d[f"{tag}_sout_{L}"] = float(f.get_tensor(pre + "output_activation_scale").float())
                d[f"{tag}_ws_{L}"] = f.get_tensor(pre + "weight_scale").float().numpy().astype(np.float64).reshape(-1)
                assert d[f"{tag}_ws_{L}"].size == D
    return d


def fmt2(name, ctype, arr):
    rows = ",\n".join("    {" + ",".join(str(int(x)) for x in r) + "}" for r in arr)
    return f"static const {ctype} {name}[{arr.shape[0]}][{arr.shape[1]}] = {{\n{rows}\n}};\n"


def fmt1(name, ctype, arr):
    return f"static const {ctype} {name}[{arr.size}] = {{{','.join(str(int(x)) for x in arr)}}};\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("-o", "--out", default=os.path.join(HERE, "..", "hls", "rmsnorm", "rmsnorm_srq_tables.h"))
    ap.add_argument("--m-frac", default="", help="突變測試用：強制 M_FRAC，例如 ATTN=16,MLP=16,PLE=16")
    ap.add_argument("--denom", choices=("sout", "old"), default="sout", help="突變測試用：M 的分母")
    a = ap.parse_args()
    force = {k: int(v) for k, v in (kv.split("=") for kv in a.m_frac.split(",") if kv)}
    path = sorted(glob.glob(a.ckpt))[0]
    d = extract(path)

    out_npz, lines = {}, []
    for tag in SITES:
        ratio = np.stack([d[f"{tag}_sin_{L}"] * d[f"{tag}_ws_{L}"] /
                          (d[f"{tag}_sout_{L}"] if a.denom == "sout" else S_STEP0_OLD) for L in range(NL)])
        mutated = tag in force or a.denom != "sout"
        if tag in force:
            f = force[tag]
        elif mutated:                    # 突變表：只依 max|M| < 2^31 選 M_FRAC，不檢查 min（正式表仍走 choose_m_frac）
            f = 0
            while np.rint(np.abs(ratio).max() * 2.0 ** (f + 1)) < M_MAX:
                f += 1
        else:
            f = choose_m_frac(ratio, tag)
        m = np.rint(ratio * 2.0 ** f).astype(np.int64)
        if mutated:
            print(f"!! 突變：M_{tag} 未檢查位寬（M_FRAC={f}, denom={a.denom}）")
            m = np.clip(m, -(M_MAX - 1), M_MAX - 1)
        else:
            assert np.abs(m).max() < M_MAX and np.abs(m).min() >= M_MIN
        eps = np.array([int(np.rint(EPS / d[f"{tag}_sout_{L}"] ** 2 * (1 << MS_FRAC))) for L in range(NL)], dtype=np.int64)
        assert eps.max() < 2 ** 32
        print(f"M_{tag}: M_FRAC={f}, |M| 2^{np.log2(np.abs(m).min()):.1f} ~ 2^{np.log2(np.abs(m).max()):.1f} "
              f"(ratio 跨 {np.abs(ratio).max() / np.abs(ratio).min():.0f} 倍); "
              f"eps/S_out^2 = {eps.min() / 2**24:.3g} ~ {eps.max() / 2**24:.3g}（raw {eps.min()} ~ {eps.max()}）")
        out_npz[f"m_{tag}"], out_npz[f"m_frac_{tag}"], out_npz[f"eps_{tag}"] = m, np.int64(f), eps
        for k in ("sin", "sout"):
            out_npz[f"{k}_{tag}"] = np.array([d[f"{tag}_{k}_{L}"] for L in range(NL)])
        out_npz[f"ws_{tag}"] = np.stack([d[f"{tag}_ws_{L}"] for L in range(NL)])
        lines.append((tag, f, m, eps))

    with open(a.out, "w", encoding="utf-8") as fo:
        fo.write("// 自動產生，勿手改。由 golden_model/generate_rmsnorm_srq_tables.py 產生（任務 C，方案 Q）。\n")
        fo.write(f"// 來源：{os.path.basename(path)}{'' if a.denom == 'sout' and not force else '  !! 突變表'}\n")
        fo.write("// M[l][n] = round(s_in * ws[n] / S_out * 2^M_FRAC)；EPS = round(1e-6 / S_out^2 * 2^24)（ms_t 原始整數）\n")
        fo.write("#ifndef RMSNORM_SRQ_TABLES_H\n#define RMSNORM_SRQ_TABLES_H\n#include <cstdint>\n\n")
        for tag, f, _, _ in lines:
            fo.write(f"#define RMSNORM_STEP0_M_FRAC_SRQ_{tag} {f}\n")
        fo.write("\n")
        for tag, f, m, eps in lines:
            fo.write(fmt2(f"RMSNORM_STEP0_M_SRQ_{tag}", "int32_t", m))
            fo.write(fmt1(f"RMSNORM_EPS_OVER_S2_{tag}", "uint32_t", eps))
        fo.write("\n#endif\n")
    np.savez(os.path.splitext(a.out)[0] + ".npz", **out_npz)
    print("wrote", os.path.normpath(a.out))


if __name__ == "__main__":
    main()
