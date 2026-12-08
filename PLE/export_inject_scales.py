#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
export_inject_scales.py -- 把 decoder 內 PLE 注入(per_layer_projection 之後)要交給 RMSNorm 同學的 scale 表存成 bin
=====================================================================================================
輸出(皆 float32 小端,層 0..34 依序):
  inject_proj_weight_scale_f32.bin   [35][1536]  per_layer_projection 每個輸出通道的 weight_scale
  inject_proj_in_scale_f32.bin       [35]        per_layer_projection 的 input_activation_scale(S_in)
  inject_proj_out_scale_f32.bin      [35]        per_layer_projection 的 output_activation_scale(S_out;要不要用待同學確認)
  inject_gate_in_scale_f32.bin       [35]        per_layer_input_gate 的 input_activation_scale(residual -> INT8 用)
  post_ple_norm_gamma_f32.bin        [35][1536]  post_per_layer_input_norm 的 γ(若 checkpoint 有此 key;同學多半已有)
  inject_scales_manifest.json        範圍與說明

還原:real_proj_out[l, n] = acc_p[l, n] * proj_weight_scale[l, n] * proj_in_scale[l]
      (若 Post_PLE norm 前要比照真實模型量化輸出:再 clamp(rint(real/S_out), -128, 127) * S_out)

用法(Colab):
  python export_inject_scales.py --selftest
  python export_inject_scales.py --out-dir inject_scales
"""
import argparse, json, os
import numpy as np

SAFETENSORS_PATH = "/content/drive/MyDrive/model.safetensors"
NUM_LAYERS, HIDDEN = 35, 1536
P = "model.language_model.layers.{}."


def collect(get):
    """get(key)->numpy 或 None。回傳各表。"""
    ws, s_in, s_out, g_in, gam = [], [], [], [], []
    for i in range(NUM_LAYERS):
        k = P.format(i)
        w = np.asarray(get(k + "per_layer_projection.weight_scale"), np.float32).reshape(-1)
        assert w.shape == (HIDDEN,), (i, w.shape)
        ws.append(w)
        s_in.append(float(np.asarray(get(k + "per_layer_projection.input_activation_scale"))))
        s_out.append(float(np.asarray(get(k + "per_layer_projection.output_activation_scale"))))
        g_in.append(float(np.asarray(get(k + "per_layer_input_gate.input_activation_scale"))))
        g = get(k + "post_per_layer_input_norm.weight")
        gam.append(None if g is None else np.asarray(g, np.float32).reshape(-1))
    out = {"proj_weight_scale": np.stack(ws).astype("<f4"), "proj_in_scale": np.array(s_in, "<f4"),
           "proj_out_scale": np.array(s_out, "<f4"), "gate_in_scale": np.array(g_in, "<f4")}
    if all(g is not None for g in gam):
        out["post_ple_gamma"] = np.stack(gam).astype("<f4")
    return out


FILES = {"proj_weight_scale": "inject_proj_weight_scale_f32.bin", "proj_in_scale": "inject_proj_in_scale_f32.bin",
         "proj_out_scale": "inject_proj_out_scale_f32.bin", "gate_in_scale": "inject_gate_in_scale_f32.bin",
         "post_ple_gamma": "post_ple_norm_gamma_f32.bin"}


def write_all(tabs, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    man = {}
    for k, arr in tabs.items():
        p = os.path.join(out_dir, FILES[k]); arr.astype("<f4").tofile(p)
        back = np.fromfile(p, dtype="<f4").reshape(arr.shape)
        assert np.array_equal(back.view(np.uint32), arr.astype("<f4").view(np.uint32)), k   # 讀回逐位元相同
        man[k] = {"file": FILES[k], "shape": list(arr.shape), "min": float(arr.min()), "max": float(arr.max())}
    json.dump(man, open(os.path.join(out_dir, "inject_scales_manifest.json"), "w"), indent=1, ensure_ascii=False)
    return man


def selftest():
    import tempfile
    rng = np.random.default_rng(0)
    fake = {}
    for i in range(NUM_LAYERS):
        k = P.format(i)
        fake[k + "per_layer_projection.weight_scale"] = rng.uniform(1e-4, 1e-3, (HIDDEN, 1)).astype(np.float32)
        fake[k + "per_layer_projection.input_activation_scale"] = np.float32(rng.uniform(0.01, 0.1))
        fake[k + "per_layer_projection.output_activation_scale"] = np.float32(rng.uniform(0.01, 0.5))
        fake[k + "per_layer_input_gate.input_activation_scale"] = np.float32(rng.uniform(0.1, 0.5))
    t = collect(lambda key: fake.get(key))
    assert "post_ple_gamma" not in t and t["proj_weight_scale"].shape == (NUM_LAYERS, HIDDEN)
    for i in range(NUM_LAYERS):
        fake[P.format(i) + "post_per_layer_input_norm.weight"] = rng.normal(1, .1, HIDDEN).astype(np.float32)
    t = collect(lambda key: fake.get(key)); assert t["post_ple_gamma"].shape == (NUM_LAYERS, HIDDEN)
    with tempfile.TemporaryDirectory() as d:
        man = write_all(t, d)
        assert os.path.getsize(os.path.join(d, FILES["proj_weight_scale"])) == NUM_LAYERS * HIDDEN * 4
        assert os.path.getsize(os.path.join(d, FILES["proj_in_scale"])) == NUM_LAYERS * 4
    print(f"[ok] export_inject_scales selftest 通過(輸出 {len(man)} 個表,讀回逐位元相同)")


def main():
    from safetensors import safe_open
    ap = argparse.ArgumentParser(); ap.add_argument("--out-dir", default="inject_scales")
    args, _ = ap.parse_known_args()
    with safe_open(SAFETENSORS_PATH, framework="pt") as f:
        keys = set(f.keys())
        def get(k):
            return f.get_tensor(k).float().numpy() if k in keys else None
        tabs = collect(get)
    man = write_all(tabs, args.out_dir)
    print(f"已寫出到 {args.out_dir}/")
    for k, v in man.items():
        print(f"  {v['file']:36s} shape={v['shape']}  範圍 [{v['min']:.4g}, {v['max']:.4g}]")
    if "post_ple_gamma" not in tabs:
        print("  (checkpoint 沒找到 post_per_layer_input_norm.weight,未輸出 γ;請向同學確認他的 γ 來源)")


if __name__ == "__main__":
    ap0 = argparse.ArgumentParser(add_help=False); ap0.add_argument("--selftest", action="store_true")
    a0, _ = ap0.parse_known_args()
    selftest() if a0.selftest else main()
