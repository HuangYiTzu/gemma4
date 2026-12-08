#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ple_lut_golden.py  --  PLE LUT(Host 端)golden model(float32 版)
==================================================================
流程:token_id -> 查表(INT4) -> offset-binary decode -> x embedding_scale[token, layer]
      -> x sqrt(256)=16 -> reshape(8960 -> 35x256) -> 輸出 float32(不做 requantize)

決定:RMSNorm 同學的輸出是 FP32,加法在 Kernel 以 FP32 做,所以 PLE LUT 不量化、
      直接傳 float32。運算順序與真實模型相同:(code * scale) * 16,全程 float32,
      所以預期與真實 embed_tokens_per_layer 輸出「逐位元相同」(誤差 0)。

用法(Colab 可直接改最上面的設定,不必用命令列):
  python ple_lut_golden.py --selftest
  python ple_lut_golden.py                               # 與真實模型比對
  python ple_lut_golden.py --compare-cpp ple_cpp_out.bin --ids 1,2,100,1000
"""
import argparse
import numpy as np

SAFETENSORS_PATH = "/content/drive/MyDrive/model.safetensors"
MODEL_ID = "google/gemma-4-E2B-it-qat-mobile-transformers"
PROMPT = "The quick brown fox jumps over the lazy dog, and today the weather is unusually cold for this time of year."
NUM_LAYERS, PLE_DIM = 35, 256
SQRT_PLE = np.float32(16.0)   # sqrt(256)
KEY_Q = "model.language_model.embed_tokens_per_layer.embedding_quantized"   # (262144, 4480) uint8
KEY_S = "model.language_model.embed_tokens_per_layer.embedding_scale"       # (262144, 35)


def decode_offset_binary(data_u8, num_bits):
    """value = code - 2^(bits-1);同一 byte 低位 lane 在前。"""
    factor = 8 // num_bits
    offset = 1 << (num_bits - 1)
    mask = (1 << num_bits) - 1
    out = np.empty(data_u8.shape[:-1] + (data_u8.shape[-1] * factor,), dtype=np.int8)
    for i in range(factor):
        out[..., i::factor] = (((data_u8.astype(np.int32) >> (i * num_bits)) & mask) - offset).astype(np.int8)
    return out


def ple_lut_lookup(token_ids, table_q, table_scale):
    """回傳 float32 [S, 35, 256]。運算順序:(code * scale) * 16,全程 float32(與 C++ / 真實模型一致)。"""
    codes = decode_offset_binary(table_q[token_ids], 4).astype(np.float32)        # [S, 8960]
    codes = codes.reshape(len(token_ids), NUM_LAYERS, PLE_DIM)                    # reshape 8960 -> 35x256
    sc = table_scale[token_ids].astype(np.float32)                                # [S, 35]
    return (codes * sc[:, :, None]) * SQRT_PLE


def load_bins(q_bin="ple_quantized.bin", s_bin="ple_scale.bin"):
    """讀 export_ple_bins.py 輸出的 bin(無任何打包,就是 safetensors 原始 bytes,列優先 [vocab, ...])。
    q: uint8 [vocab, 4480];scale: float32 [vocab, 35]。vocab 由檔案大小推得。用 memmap,不會把 1.17GB 全讀進記憶體。"""
    row_bytes = NUM_LAYERS * PLE_DIM // 2           # 4480
    import os
    n_q = os.path.getsize(q_bin); n_s = os.path.getsize(s_bin)
    assert n_q % row_bytes == 0, f"{q_bin} 大小 {n_q} 不是 {row_bytes} 的整數倍"
    vocab = n_q // row_bytes
    assert n_s == vocab * NUM_LAYERS * 4, f"{s_bin} 大小 {n_s} 與 vocab={vocab} 不符(應為 {vocab*NUM_LAYERS*4})"
    q = np.memmap(q_bin, dtype=np.uint8, mode="r", shape=(vocab, row_bytes))
    s = np.memmap(s_bin, dtype="<f4", mode="r", shape=(vocab, NUM_LAYERS))
    return q, s


def compare_cpp(cpp_bin, ids, q, s):
    """讀 C++ 輸出的 ple_cpp_out.bin(float32,[len(ids), 8960]),與本 golden 逐位元比對。"""
    ids = np.asarray(ids)
    cpp = np.fromfile(cpp_bin, dtype=np.float32).reshape(len(ids), NUM_LAYERS, PLE_DIM)
    mine = ple_lut_lookup(ids, q, s)
    n_diff = int(np.sum(cpp.view(np.uint32) != mine.view(np.uint32)))
    print(f"[C++ vs Python golden] 逐位元不同的元素數:{n_diff} / {cpp.size}"
          f"  最大絕對差 {np.max(np.abs(cpp - mine)):.3e}  ->  {'逐位元相同 OK' if n_diff == 0 else '有差異,檢查解碼/運算順序'}")
    return n_diff


def selftest():
    b = np.array([[0x21, 0xF0]], dtype=np.uint8)
    assert decode_offset_binary(b, 4).tolist() == [[-7, -6, -8, 7]]
    rng = np.random.default_rng(0)
    q = rng.integers(0, 256, size=(10, NUM_LAYERS * PLE_DIM // 2), dtype=np.uint8)
    s = rng.uniform(0.01, 0.1, size=(10, NUM_LAYERS)).astype(np.float32)
    out = ple_lut_lookup(np.array([3, 7]), q, s)
    assert out.shape == (2, NUM_LAYERS, PLE_DIM) and out.dtype == np.float32
    flat = decode_offset_binary(q[3:4], 4)[0].astype(np.float64)
    ref = flat[2 * PLE_DIM + 5] * float(s[3, 2]) * 16
    assert abs(out[0, 2, 5] - ref) <= 1e-6 * max(1, abs(ref))
    # float32 與 float64 版本差異應小於 1 ulp 等級
    out64 = decode_offset_binary(q[[3, 7]], 4).astype(np.float64).reshape(2, NUM_LAYERS, PLE_DIM) * s[[3, 7]].astype(np.float64)[:, :, None] * 16
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        q.tofile(os.path.join(d, "q.bin")); s.astype("<f4").tofile(os.path.join(d, "s.bin"))
        qb, sb = load_bins(os.path.join(d, "q.bin"), os.path.join(d, "s.bin"))
        assert qb.shape == q.shape and sb.shape == s.shape
        o2 = ple_lut_lookup(np.array([3, 7]), qb, sb)
        assert o2.view(np.uint32).tolist() == out.view(np.uint32).tolist()
        print("[ok] bin 讀取(memmap)結果與記憶體陣列逐位元相同")
    print(f"[ok] PLE LUT selftest 通過;float32 vs float64 最大相對差 {np.max(np.abs(out - out64) / (np.abs(out64) + 1e-30)):.2e}")


def main():
    import torch
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare-cpp", default=None)
    ap.add_argument("--ids", default="1,2,100,1000")
    ap.add_argument("--bin-dir", default=None, help="資料夾內有 ple_quantized.bin / ple_scale.bin 時,改讀 bin 並與 safetensors 結果比對")
    args, _ = ap.parse_known_args()

    with safe_open(SAFETENSORS_PATH, framework="pt") as f:
        q = f.get_tensor(KEY_Q).numpy()
        s = f.get_tensor(KEY_S).float().numpy()
    if args.bin_dir:
        import os
        qb, sb = load_bins(os.path.join(args.bin_dir, "ple_quantized.bin"), os.path.join(args.bin_dir, "ple_scale.bin"))
        ids = np.array([int(x) for x in args.ids.split(",")] + [len(qb) - 1])
        a = ple_lut_lookup(ids, np.asarray(q), np.asarray(s))
        b = ple_lut_lookup(ids, qb, sb)
        n = int(np.sum(a.view(np.uint32) != b.view(np.uint32)))
        print(f"[bin vs safetensors] vocab={len(qb)};逐位元不同 {n} / {a.size} -> {'相同 OK' if n == 0 else '不一致!'}")
        return
    if args.compare_cpp:
        compare_cpp(args.compare_cpp, [int(x) for x in args.ids.split(",")], q, s)
        return

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True,
                                                 dtype=torch.float32, device_map="auto").to(torch.float32).eval()
    mod = [m for n, m in model.named_modules() if n.endswith("embed_tokens_per_layer") and "language_model" in n][0]
    got = {}
    h = mod.register_forward_hook(lambda m, a, o: got.__setitem__("o", o.detach().cpu().numpy().reshape(-1, NUM_LAYERS, PLE_DIM)))
    enc = tok(PROMPT, return_tensors="pt").to(model.device)
    with torch.no_grad():
        model(**enc)
    h.remove()
    ids = enc["input_ids"][0].cpu().numpy()
    mine = ple_lut_lookup(ids, q, s)
    real = got["o"].astype(np.float32)
    n_diff = int(np.sum(mine.view(np.uint32) != real.view(np.uint32)))
    err = float(np.max(np.abs(mine - real)))
    print(f"PLE LUT golden(float32) vs 真實 embed_tokens_per_layer:最大絕對誤差 {err:.2e};逐位元不同 {n_diff} / {mine.size}")
    print("-> 逐位元相同 OK" if n_diff == 0 else "-> 不是逐位元相同:若誤差在 1e-7 量級,多半是真實模型內部運算順序不同(例如先乘 16 再乘 scale),仍可接受;若更大請回報")
    print(f"輸出值範圍 [{mine.min():.3f}, {mine.max():.3f}]")
    np.save("ple_lut_real_out.npy", mine)


if __name__ == "__main__":
    ap0 = argparse.ArgumentParser(add_help=False); ap0.add_argument("--selftest", action="store_true")
    a0, _ = ap0.parse_known_args()
    selftest() if a0.selftest else main()
