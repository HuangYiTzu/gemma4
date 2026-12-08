#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ple_fusion_golden.py  --  PLE 融合模組端到端檢查(前段 + 替身 RMSNorm + 後段)
===============================================================================
本檔不再放你的運算本體,只是把兩段接起來並對真實模型比對:
  前段  ple_proj_golden.py : INT2 x INT8 (MUX) -> INT32 acc [S,35,256]      <- 你,整數逐值比對
  中段  rmsnorm_standin()  : 標準 float32 RMSNorm,「RMSNorm 同學 FP32 輸出」的替身
  後段  ple_add_golden.py  : + PLE(float32) -> x 1/sqrt(2) -> INT16 @ 2^-10  <- 你

替身只用來確認介面與整條公式;同學的 rsqrt 近似、累加順序會讓最後幾位不同,
拿到他的 golden 後,把 rmsnorm_standin 換成他的函式即可(輸入介面相同:acc、w_scale、tok_scale)。
還原:x[k] = acc[k] * w_scale[k] * tok_scale(float32),再 RMSNorm(256 維、γ 直接乘不加 1、eps)。
"""
import argparse
import numpy as np
from ple_proj_golden import (decode_offset_binary_2bit, quantize_weight_int8_per_channel,
                             ple_projection, HIDDEN, NUM_LAYERS, PLE_DIM, PROJ_N)
from ple_add_golden import ple_add_to_int16, quantize_out, INV_SQRT2, OUT_SCALE, OUT_BITS

SAFETENSORS_PATH = "/content/drive/MyDrive/model.safetensors"
MODEL_ID = "google/gemma-4-E2B-it-qat-mobile-transformers"
PROMPT = "The quick brown fox jumps over the lazy dog, and today the weather is unusually cold for this time of year."
F32 = np.float32
P = "model.language_model."
KEY_PROJ_W = P + "per_layer_model_projection.weight"
KEY_NORM_W = P + "per_layer_projection_norm.weight"
KEY_EMB_Q = P + "embed_tokens.embedding_quantized"
KEY_EMB_S = P + "embed_tokens.embedding_scale"


def rmsnorm_standin(acc, w_scale, tok_scale, gamma, eps):
    """替身:acc int32 [S,35,256] -> float32 normed [S,35,256]。"""
    S = acc.shape[0]
    x = (acc.reshape(S, -1).astype(F32) * w_scale.astype(F32)[None, :]) * tok_scale.astype(F32)[:, None]
    x = x.reshape(S, NUM_LAYERS, PLE_DIM)
    ms = np.mean(x * x, axis=-1, keepdims=True, dtype=F32)
    return (x * (F32(1.0) / np.sqrt(ms + F32(eps)))) * gamma.astype(F32)


def ple_fusion(codes, tok_scale, Wq, w_scale, gamma, ple, eps):
    acc = ple_projection(codes, Wq)                                  # 前段(你)
    normed = rmsnorm_standin(acc, w_scale, tok_scale, gamma, eps)    # 中段(同學,此處替身)
    out_f32, out_int = ple_add_to_int16(normed, ple)                 # 後段(你)
    return out_f32, out_int, {"acc": acc, "normed": normed}


def metrics(a, b):
    a, b = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    return (float(np.max(np.abs(a - b))), float(np.mean(np.abs(a - b))),
            float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30)))


def selftest():
    rng = np.random.default_rng(0)
    S = 3
    codes = rng.integers(-2, 2, size=(S, HIDDEN)).astype(np.int8)
    W = (rng.normal(0, 0.02, size=(PROJ_N, HIDDEN)) * 0.04).astype(np.float32)
    Wq, ws = quantize_weight_int8_per_channel(W)
    tok = np.array([0.02, 0.035, 0.012], dtype=F32)
    gamma = np.abs(rng.normal(1, 0.5, size=PLE_DIM)).astype(F32)
    ple = rng.normal(0, 3, size=(S, NUM_LAYERS, PLE_DIM)).astype(F32)
    o, oi, mid = ple_fusion(codes, tok, Wq, ws, gamma, ple, 1e-6)
    x64 = (mid["acc"].reshape(S, -1).astype(np.float64) * ws.astype(np.float64)[None] * tok.astype(np.float64)[:, None]).reshape(S, NUM_LAYERS, PLE_DIM)
    ref = (x64 / np.sqrt(np.mean(x64 ** 2, -1, keepdims=True) + 1e-6) * gamma + ple) * 2 ** -0.5
    print(f"[ok] 端到端(前段+替身+後段)vs float64 參考:float32 輸出最大差 {np.max(np.abs(o - ref)):.2e};"
          f"INT16 還原最大差 {np.max(np.abs(oi * OUT_SCALE - ref)):.2e}(上限 {OUT_SCALE/2:.2e})")
    assert np.max(np.abs(o - ref)) < 1e-4


# ---------------------------------------------------------------- 真實模型比對(Colab)
def main():
    import torch
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True,
                                                 dtype=torch.float32, device_map="auto").to(torch.float32).eval()
    try:
        eps = float(model.config.get_text_config().rms_norm_eps)
    except Exception:
        eps = 1e-6
    print(f"rms_norm_eps = {eps};輸出 INT{OUT_BITS},scale = 2^{int(np.log2(OUT_SCALE))}")

    got, hs = {}, []
    def layer_hook(i):
        def h(module, args, kwargs):
            v = args[1] if len(args) > 1 and torch.is_tensor(args[1]) else kwargs["per_layer_input"]
            got[f"pli{i}"] = v.detach().cpu().numpy()[0].astype(F32)
        return h
    for i in range(NUM_LAYERS):
        m = [m for n, m in model.named_modules() if n.endswith(f"layers.{i}") and "language_model" in n][0]
        hs.append(m.register_forward_pre_hook(layer_hook(i), with_kwargs=True))
    ple_mod = [m for n, m in model.named_modules() if n.endswith("embed_tokens_per_layer") and "language_model" in n][0]
    hs.append(ple_mod.register_forward_hook(
        lambda m, a, o: got.__setitem__("ple", o.detach().cpu().numpy().reshape(-1, NUM_LAYERS, PLE_DIM).astype(F32))))
    enc = tok(PROMPT, return_tensors="pt").to(model.device)
    with torch.no_grad():
        model(**enc)
    for h in hs:
        h.remove()
    ids = enc["input_ids"][0].cpu().numpy()
    real = np.stack([got[f"pli{i}"] for i in range(NUM_LAYERS)], axis=1)       # [S,35,256] float32
    print(f"token 數 S={len(ids)},真實 per_layer_inputs {real.shape}")

    with safe_open(SAFETENSORS_PATH, framework="pt") as f:
        W = f.get_tensor(KEY_PROJ_W).float().numpy()
        gamma = f.get_tensor(KEY_NORM_W).float().numpy()
        emb_q = f.get_tensor(KEY_EMB_Q).numpy()
        emb_s = f.get_tensor(KEY_EMB_S).float().numpy()
    codes = decode_offset_binary_2bit(emb_q[ids])
    tok_scale = emb_s[ids, 0].astype(F32)
    assert set(np.unique(codes)) <= {-2, -1, 0, 1}

    Wq, ws = quantize_weight_int8_per_channel(W)
    pre_f = ((codes.astype(F32) * tok_scale[:, None]) @ W.astype(F32).T).reshape(-1, NUM_LAYERS, PLE_DIM)
    ms = np.mean(pre_f * pre_f, axis=-1, keepdims=True, dtype=F32)
    out_F = ((pre_f * (F32(1) / np.sqrt(ms + F32(eps)))) * gamma.astype(F32) + got["ple"]) * INV_SQRT2
    o, oi, mid = ple_fusion(codes, tok_scale, Wq, ws, gamma, got["ple"], eps)
    print("\n量化前(float32 輸出)對真實模型:")
    print(f"{'版本':36s} {'max abs err':>12s} {'MAE':>10s} {'cosine':>10s}")
    for name, v in (("F  權重不量化(驗公式)", out_F), ("A  INT8 權重 + MUX + 替身 RMSNorm", o)):
        mx, mae, cs = metrics(v, real)
        print(f"{name:36s} {mx:12.3e} {mae:10.3e} {cs:10.6f}")
    deq = oi.astype(F32) * F32(OUT_SCALE)
    mx, mae, cs = metrics(deq, real)
    print(f"\n最終 INT{OUT_BITS}(2^{int(np.log2(OUT_SCALE))})還原後對真實模型:max {mx:.3e}  MAE {mae:.3e}  cosine {cs:.6f}")
    print(f"量化上限 scale/2 = {OUT_SCALE / 2:.3e};飽和個數 = {int(np.sum((oi == 32767) | (oi == -32768)))}")
    print(f"INT32 累加器範圍 [{mid['acc'].min()}, {mid['acc'].max()}]")
    oi_main = oi
    np.save("ple_fusion_out_int16.npy", oi_main)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true")
    args, _ = ap.parse_known_args()
    selftest() if args.selftest else main()
