#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ple_inject_range_stats.py -- 量 decoder layer 內「PLE 注入」那一段的各階段數值範圍(Colab 執行)
==================================================================================================
對應圖上這一段(Post_PLE LayerNorm 之前):
   hidden --> per_layer_input_gate(1536->256) --> GELU --> x per_layer_input --> per_layer_projection(256->1536)

每一層(0..34)量:
  1. 各階段的最大絕對值(float32 真實模型)
  2. 各階段 / checkpoint 的 activation scale 的比值
        -> 看 checkpoint 的 activation scale 對應的是「INT8 格子」還是「INT16 格子」
  3. 用 checkpoint 的 INT8 權重做整數累加(模擬硬體),兩種輸入量化方式:
        A: 輸入用 checkpoint 的 input_activation_scale 量化
        B: 輸入用 INT16、scale = 2 的冪次(剛好不溢位的最小冪次)
     回報:INT32 累加器最大絕對值、需要幾 bit(有號)、是否超過 INT32
     並檢查  acc * w_scale * s_in  還原後,跟真實模型該層輸出差多少(模擬有沒有貼近)

輸出:表格 + ple_inject_range_stats.json

用法(Colab,可直接改最上面設定):
  python ple_inject_range_stats.py --selftest    # 只測純 numpy 的分析函式,不需模型
  python ple_inject_range_stats.py
"""
import argparse, json
import numpy as np

# ===== 設定區 =====
SAFETENSORS_PATH = "/content/drive/MyDrive/model.safetensors"
MODEL_ID = "google/gemma-4-E2B-it-qat-mobile-transformers"
USE_WIKITEXT = False          # True:額外載入 wikitext 一段文字,樣本更多(需要網路)
WIKITEXT_CHARS = 20000
TEXTS = [
    "The quick brown fox jumps over the lazy dog, and today the weather is unusually cold for this time of year.",
    "In 1969, astronauts landed on the Moon; the mission required years of engineering, careful planning, and enormous teamwork.",
    "def fibonacci(n):\n    return n if n < 2 else fibonacci(n - 1) + fibonacci(n - 2)",
    "台灣的新竹以風和科學園區聞名,許多半導體公司的總部都設在這裡。",
    "Photosynthesis converts light energy into chemical energy stored in glucose, releasing oxygen as a byproduct.",
]
NUM_LAYERS = 35
INT16_MAX = 32767
# ==================

P = "model.language_model.layers.{}."


def bits_signed(m):
    """能容納 ±m 的最小有號位寬。"""
    return int(np.ceil(np.log2(float(m) + 1.0))) + 1


def pow2_scale_int16(maxabs):
    """INT16 下,讓 maxabs 不溢位的最小 2 的冪次 scale。"""
    if maxabs <= 0:
        return 2.0 ** -15
    return float(2.0 ** np.ceil(np.log2(maxabs / INT16_MAX)))


def int_matmul(x, s_x, Wq, clip=None):
    """x [S,K] float -> 量化(rint)-> 與 int8 權重 [N,K] 做整數累加,回傳 (acc int64 [S,N], x_int)。"""
    xi = np.rint(x.astype(np.float64) / s_x)
    if clip is not None:
        xi = np.clip(xi, -clip, clip)
    xi = xi.astype(np.int64)
    return xi @ Wq.astype(np.int64).T, xi


def analyze_matmul(x, y_real, Wq, w_scale, s_ckpt_in):
    """一個矩陣乘法:x [S,K] 輸入、y_real [S,N] 真實輸出。回傳 dict。"""
    out = {"in_max": float(np.max(np.abs(x))), "out_max": float(np.max(np.abs(y_real)))}
    ws = w_scale.reshape(-1).astype(np.float64)
    for tag, s_x, clip in (("A", s_ckpt_in, None), ("B", pow2_scale_int16(out["in_max"]), INT16_MAX)):
        acc, xi = int_matmul(x, s_x, Wq, clip)
        am = int(np.max(np.abs(acc)))
        y_emu = acc * ws[None, :] * s_x
        err = float(np.max(np.abs(y_emu - y_real)) / (out["out_max"] + 1e-30))
        out[tag] = {"s_x": float(s_x), "x_int_max": int(np.max(np.abs(xi))), "acc_max": am,
                    "acc_bits": bits_signed(am), "fits_int32": bool(am <= 2 ** 31 - 1), "emu_rel_err": err}
    return out


def gelu_tanh(x):
    k1, k3 = 0.7978845608028654, 0.044715
    return 0.5 * x * (1.0 + np.tanh(k1 * (x + k3 * x ** 3)))


def analyze_layer(h, gate_out, pli, prod, proj_out, Wg, wsg, Wp, wsp, sc):
    """h [S,1536] gate 輸入;gate_out [S,256];pli [S,256];prod [S,256] (projection 輸入);proj_out [S,1536]。
    sc: dict 含 g_in,g_out,p_in,p_out (checkpoint 的 activation scale)。"""
    g = analyze_matmul(h, gate_out, Wg, wsg, sc["g_in"])
    gel = gelu_tanh(gate_out.astype(np.float64))
    p = analyze_matmul(prod, proj_out, Wp, wsp, sc["p_in"])
    return {
        "gate": g, "proj": p,
        "gelu_max": float(np.max(np.abs(gel))), "pli_max": float(np.max(np.abs(pli))),
        "prod_max": float(np.max(np.abs(prod))),
        "prod_vs_gelu_x_pli": float(np.max(np.abs(prod - gel * pli))),
        "ratio": {"gate_in/s_in": g["in_max"] / sc["g_in"], "gate_out/s_out": g["out_max"] / sc["g_out"],
                  "proj_in/s_in": p["in_max"] / sc["p_in"], "proj_out/s_out": p["out_max"] / sc["p_out"]},
        "ckpt_scales": sc,
    }


def print_table(res):
    print("\n[各階段最大絕對值(float32 真實模型)]")
    print(f"{'L':>2} {'gate_in':>9} {'gate_out':>9} {'gelu':>8} {'pli':>8} {'prod':>8} {'proj_out':>9}  prod=gelu*pli誤差")
    for L, r in enumerate(res):
        print(f"{L:>2} {r['gate']['in_max']:9.3f} {r['gate']['out_max']:9.3f} {r['gelu_max']:8.3f} {r['pli_max']:8.3f} "
              f"{r['prod_max']:8.3f} {r['proj']['out_max']:9.3f}  {r['prod_vs_gelu_x_pli']:.1e}")
    print("\n[最大值 / checkpoint activation scale = 該值在 checkpoint 格子上的整數大小]")
    print("  (若接近 127 以內 -> 像 INT8 格子;若上萬 -> 像 INT16 格子)")
    print(f"{'L':>2} {'gate_in/s':>10} {'gate_out/s':>11} {'proj_in/s':>10} {'proj_out/s':>11}")
    for L, r in enumerate(res):
        q = r["ratio"]
        print(f"{L:>2} {q['gate_in/s_in']:10.1f} {q['gate_out/s_out']:11.1f} {q['proj_in/s_in']:10.1f} {q['proj_out/s_out']:11.1f}")
    for name, key in (("gate(K=1536)", "gate"), ("projection(K=256)", "proj")):
        print(f"\n[{name} 整數累加器]  A=輸入用 checkpoint scale;B=輸入 INT16、2 的冪次 scale")
        print(f"{'L':>2} | {'A acc_max':>12} {'bits':>4} {'還原誤差':>9} | {'B s_x':>10} {'acc_max':>12} {'bits':>4} {'還原誤差':>9}")
        for L, r in enumerate(res):
            a, b = r[key]["A"], r[key]["B"]
            print(f"{L:>2} | {a['acc_max']:12d} {a['acc_bits']:4d} {a['emu_rel_err']:9.1e} | "
                  f"{b['s_x']:10.2e} {b['acc_max']:12d} {b['acc_bits']:4d} {b['emu_rel_err']:9.1e}")
        mA = max(r[key]["A"]["acc_max"] for r in res); mB = max(r[key]["B"]["acc_max"] for r in res)
        print(f"  全層最大:A {mA}(需 {bits_signed(mA)} bit);B {mB}(需 {bits_signed(mB)} bit);INT32 上限 {2**31-1}")
        print(f"  是否全部放得進 INT32:A {all(r[key]['A']['fits_int32'] for r in res)};B {all(r[key]['B']['fits_int32'] for r in res)}")


def selftest():
    rng = np.random.default_rng(0)
    S = 6
    Wg = rng.integers(-127, 128, size=(256, 1536)).astype(np.int8); wsg = rng.uniform(1e-5, 5e-5, (256, 1)).astype(np.float32)
    Wp = rng.integers(-127, 128, size=(1536, 256)).astype(np.int8); wsp = rng.uniform(1e-3, 3e-3, (1536, 1)).astype(np.float32)
    h = rng.normal(0, 20, (S, 1536))
    gate_out = (h @ (Wg.astype(np.float64) * wsg.astype(np.float64)).T)
    pli = rng.normal(0, 5, (S, 256)); prod = gelu_tanh(gate_out) * pli
    proj_out = prod @ (Wp.astype(np.float64) * wsp.astype(np.float64)).T
    sc = {"g_in": 0.2, "g_out": 0.05, "p_in": 0.03, "p_out": 0.1}
    r = analyze_layer(h, gate_out, pli, prod, proj_out, Wg, wsg, Wp, wsp, sc)
    assert r["prod_vs_gelu_x_pli"] < 1e-9
    assert r["gate"]["B"]["x_int_max"] <= INT16_MAX and r["gate"]["B"]["emu_rel_err"] < 1e-3
    assert bits_signed(32767) == 16 and bits_signed(32768) == 17
    worst = 1536 * INT16_MAX * 127
    print(f"[ok] 分析函式 selftest 通過(INT16 輸入 x INT8 權重,gate 理論最壞 {worst:.3e} 超過 INT32 = {worst > 2**31-1})")
    print_table([r])


def load_text_inputs():
    texts = list(TEXTS)
    if USE_WIKITEXT:
        try:
            from datasets import load_dataset
            try:
                ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
            except Exception:
                ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
            texts.append(" ".join(ds["text"])[:WIKITEXT_CHARS])
        except Exception as e:
            print(f"[警告] 載入 wikitext 失敗,只用內建文字:{e}")
    return texts


def main():
    import torch
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True,
                                                 dtype=torch.float32, device_map="auto").to(torch.float32).eval()

    def find(suffix):
        for n, m in model.named_modules():
            if n.endswith(suffix) and "language_model" in n:
                return m
        raise RuntimeError(f"找不到 {suffix}")

    store = {i: {} for i in range(NUM_LAYERS)}
    hooks = []

    def np64(t):
        return t.detach().to(torch.float64).cpu().numpy()

    def dec_pre(i):
        def h(module, args, kwargs):
            v = args[1] if len(args) > 1 and torch.is_tensor(args[1]) else kwargs["per_layer_input"]
            store[i].setdefault("pli", []).append(np64(v)[0])
        return h

    def lin_hook(i, name):
        def h(module, args, kwargs, output):
            x = args[0] if len(args) > 0 else kwargs.get("hidden_states")
            store[i].setdefault(name + "_in", []).append(np64(x)[0])
            store[i].setdefault(name + "_out", []).append(np64(output)[0])
        return h

    for i in range(NUM_LAYERS):
        hooks.append(find(f"layers.{i}").register_forward_pre_hook(dec_pre(i), with_kwargs=True))
        hooks.append(find(f"layers.{i}.per_layer_input_gate").register_forward_hook(lin_hook(i, "gate"), with_kwargs=True))
        hooks.append(find(f"layers.{i}.per_layer_projection").register_forward_hook(lin_hook(i, "proj"), with_kwargs=True))

    texts = load_text_inputs()
    n_tok = 0
    for t in texts:
        enc = tok(t, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
        n_tok += enc["input_ids"].shape[1]
        with torch.no_grad():
            model(**enc)
    for h in hooks:
        h.remove()
    print(f"共 {len(texts)} 段文字、{n_tok} 個 token(樣本越多,最大值越可信;這只是抽樣,不是全部可能輸入)")

    res = []
    with safe_open(SAFETENSORS_PATH, framework="pt") as f:
        for i in range(NUM_LAYERS):
            def cat(k): return np.concatenate(store[i][k], axis=0)
            def tw(m, n): return f.get_tensor(P.format(i) + f"{m}.{n}")
            Wg = tw("per_layer_input_gate", "weight").numpy(); wsg = tw("per_layer_input_gate", "weight_scale").float().numpy()
            Wp = tw("per_layer_projection", "weight").numpy(); wsp = tw("per_layer_projection", "weight_scale").float().numpy()
            assert Wg.dtype == np.int8 and Wp.dtype == np.int8, (Wg.dtype, Wp.dtype)
            sc = {"g_in": float(tw("per_layer_input_gate", "input_activation_scale")),
                  "g_out": float(tw("per_layer_input_gate", "output_activation_scale")),
                  "p_in": float(tw("per_layer_projection", "input_activation_scale")),
                  "p_out": float(tw("per_layer_projection", "output_activation_scale"))}
            res.append(analyze_layer(cat("gate_in"), cat("gate_out"), cat("pli"), cat("proj_in"), cat("proj_out"),
                                     Wg, wsg, Wp, wsp, sc))
    print_table(res)
    with open("ple_inject_range_stats.json", "w") as fo:
        json.dump(res, fo, indent=1)
    print("\n已存 ple_inject_range_stats.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(add_help=False); ap.add_argument("--selftest", action="store_true")
    a, _ = ap.parse_known_args()
    selftest() if a.selftest else main()
