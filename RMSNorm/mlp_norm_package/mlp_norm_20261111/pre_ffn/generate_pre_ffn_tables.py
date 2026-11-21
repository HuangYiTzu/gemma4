#!/usr/bin/env python3
"""產生 pre_feedforward_layernorm（方案 Q）的常數表 rmsnorm_pre_ffn_table.h（與同名 .npz）（任務 K 步驟 C，2026-11-10）。
以 hls/input_ln/generate_input_ln_tables.py 為範本。

只用 safetensors.safe_open 讀 checkpoint（不建模型）：
  model.language_model.layers.{L}.pre_feedforward_layernorm.weight      γ（1536，逐通道，不加 1）
  model.language_model.layers.{L}.mlp.gate_proj.input_activation_scale  s_in（up_proj 同值，逐層 assert）

--scale-source：
  checkpoint（預設）：s_in = gate_proj.input_activation_scale（gate / up 共用的 checkpoint 值）
  recalibrated     ：v5.0 規格附錄 B 的「重新校準值」= outputs/wikitext_layer_scale_calibration.json 的
                     pre_feedforward_layernorm[L].global_max / 127（qat_verification/layer_scale_calibration.py，
                     只讀取既有 JSON，不重新校準）。**僅供比較，不交付**（預設與交付一律 checkpoint；MLP 負責人已確認用 checkpoint 值）。

演算法（與 input_layernorm 同型；輸入是 Add① 的 acc1，INT @ F=RES_F，scale 在比值中消掉）：
  mean_sq = Σ x² / 1536 + eps / s_x²，s_x = 2^-RES_F → eps_raw = round(1e-6 × 2^(2·RES_F) × 2^24)（ms_t F=24）
  code    = clamp(round_half_even(x × inv_raw × C[c] >> (20 + C_FRAC[L])), -128, 127)
  C[c]    = round(γ[c] / s_in × 2^C_FRAC[L])
C_FRAC 逐層：使 max|C| < 2^31 的最大值；assert max|C| < 2^31（γ 量化無飽和）、C 捨入的輸出誤差上界 ≤ 2^-10 LSB；
min|C| ≥ 2^15 除了 layer 1、9 各一個通道（γ 層內動態範圍超過 2^16，見 build()）之外都成立。
"""
import argparse
import glob
import os
import sys
import numpy as np

NL, D = 35, 1536
EPS = 1e-6
RES_F_DEFAULT = 7
MS_FRAC = 24
C_MIN, C_MAX = 1 << 15, 1 << 31
SMALL_C_ALLOWED = {1: 1, 9: 1}        # |C| < 2^15 的已知例外（層: 通道數），見 build() 的註解
DEFAULT_CKPT = os.path.expanduser(
    "~/.cache/huggingface/hub/models--google--gemma-4-E2B-it-qat-mobile-transformers/snapshots/*/model.safetensors")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")


def read_ckpt(path):
    from safetensors import safe_open
    g, s = [], []
    with safe_open(path, "pt") as f:
        for L in range(NL):
            pre = f"model.language_model.layers.{L}."
            g.append(f.get_tensor(pre + "pre_feedforward_layernorm.weight").float().numpy().astype(np.float64))
            sg = float(f.get_tensor(pre + "mlp.gate_proj.input_activation_scale").float())
            su = float(f.get_tensor(pre + "mlp.up_proj.input_activation_scale").float())
            assert sg == su, f"L{L}: gate_proj s_in {sg} != up_proj s_in {su}（停止條件 2）"
            s.append(sg)
    return np.array(g), np.array(s)


def recalibrated_scales():
    sys.path.insert(0, os.path.join(ROOT, "qat_verification"))
    from layer_scale_calibration import get_all_recalibrated_gate_up_scales
    r = get_all_recalibrated_gate_up_scales()
    return np.array([float(r[L]) for L in range(NL)])


def build(gamma, s_in, mutate=(), res_f=RES_F_DEFAULT):
    c_tab, c_frac = [], []
    for L in range(NL):
        gL = gamma[(L + 1) % NL] if "gamma_wrong_layer" in mutate else gamma[L]
        sL = s_in[(L + 1) % NL] if "sin_wrong_layer" in mutate else s_in[L]
        r = gL / sL
        assert r.size == D
        f = 0
        while np.rint(np.abs(r).max() * 2.0 ** (f + 1)) < C_MAX:
            f += 1
        if "c_frac_minus4" in mutate:
            f -= 4
        c = np.rint(r * 2.0 ** f).astype(np.int64)
        assert np.abs(c).max() < C_MAX, f"L{L}: C 飽和"
        if not mutate:
            # 與 input_layernorm 不同：pre_feedforward 的 γ 層內動態範圍最大約 2^18（layer 9），超過 32-bit C 的
            # [2^15, 2^31) 視窗，任何 C_FRAC 都無法讓全部通道 ≥ 2^15。實際只有 2 個通道（layer 1、9 各 1 個）。
            # 精度的真正條件是 C 捨入造成的輸出絕對誤差：|x / rms| ≤ √1536，捨入 ≤ 0.5 → ≤ √1536 × 0.5 / 2^C_FRAC
            # code LSB，要求 ≤ 2^-10。低於 2^15 的通道只允許下列已知例外，出現其他通道就失敗。
            small = int((np.abs(c) < C_MIN).sum())
            assert small <= SMALL_C_ALLOWED.get(L, 0), f"L{L}: {small} 個通道 |C| < 2^15（允許 {SMALL_C_ALLOWED.get(L, 0)}）"
            assert np.sqrt(D) * 0.5 / 2.0 ** f <= 2.0 ** -10, f"L{L}: C 捨入誤差上界過大"
        c_tab.append(c)
        c_frac.append(f)
    eps_raw = int(np.rint(EPS * 2.0 ** (2 * res_f) * 2.0 ** MS_FRAC))
    return np.concatenate(c_tab), np.array(c_frac, np.int64), np.full(NL, eps_raw, np.int64)


def fmt(name, ctype, arr):
    return f"static const {ctype} {name}[{len(arr)}] = {{{','.join(str(int(x)) for x in arr)}}};\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("-o", "--out", default=os.path.join(HERE, "rmsnorm_pre_ffn_table.h"))
    ap.add_argument("--res-f", type=int, default=RES_F_DEFAULT, help="acc1 的小數位 RES_F（預設 7）")
    ap.add_argument("--scale-source", choices=("checkpoint", "recalibrated"), default="checkpoint",
                    help="checkpoint＝預設／交付；recalibrated＝僅供比較，不交付")
    ap.add_argument("--mutate", default="", help="突變測試用（不可用於正式表）：c_frac_minus4 / sin_wrong_layer / gamma_wrong_layer")
    a = ap.parse_args()
    mut = tuple(m for m in a.mutate.split(",") if m)
    path = sorted(glob.glob(a.ckpt))[0]
    gamma, s_ckpt = read_ckpt(path)
    s_in = s_ckpt if a.scale_source == "checkpoint" else recalibrated_scales()
    c, cf, eps = build(gamma, s_in, mut, a.res_f)
    if mut:
        print("!! 突變表：", mut)
    print(f"scale source = {a.scale_source}")
    for L in range(NL):
        cl = np.abs(c[L * D:(L + 1) * D])
        print(f"L{L:2d}: s_in={s_in[L]:.9g} C_FRAC={cf[L]} |C| 2^{np.log2(cl.min()):.1f} ~ 2^{np.log2(cl.max()):.1f}"
              f"  γ distinct={len(np.unique(gamma[L]))}")
    print(f"eps_raw = {eps[0]}；C 表 {c.size} 筆")
    with open(a.out, "w", encoding="utf-8") as fo:
        fo.write("// 自動產生，勿手改。由 hls/pre_ffn/generate_pre_ffn_tables.py 從 checkpoint（safe_open）產生。\n")
        fo.write("#ifndef RMSNORM_PRE_FFN_TABLE_H\n#define RMSNORM_PRE_FFN_TABLE_H\n#include <stdint.h>\n\n")
        fo.write(f"// 輸入 acc1 @ F=RES_F；這份表的 eps 依 RES_F={a.res_f} 計算\n#define PFN_RES_F_TABLE {a.res_f}\n")
        fo.write(f"// s_in 來源：{a.scale_source}（0 = checkpoint gate/up input_activation_scale，1 = 重新校準值）\n")
        fo.write(f"#define PFN_SCALE_SOURCE_TABLE {0 if a.scale_source == 'checkpoint' else 1}\n\n")
        fo.write("// C[c] = round(γ[c] / s_in × 2^C_FRAC[L])，逐層串接，第 L 層起點 L×1536\n")
        fo.write(fmt("PFN_C", "int32_t", c))
        fo.write("// C 的小數位，每層一個（Stage3 shift = 20 + C_FRAC[L]）\n")
        fo.write(fmt("PFN_C_FRAC", "uint8_t", cf))
        fo.write("// eps / s_x^2（s_x = 2^-RES_F），ms_t 原始整數（F=24），每層一個\n")
        fo.write(fmt("PFN_EPS_RAW", "uint32_t", eps))
        fo.write("\n#endif\n")
    np.savez(os.path.splitext(a.out)[0] + ".npz", c=c, c_frac=cf, eps=eps, res_f=a.res_f, s_in=s_in, gamma=gamma,
             s_ckpt=s_ckpt, scale_source=a.scale_source)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
