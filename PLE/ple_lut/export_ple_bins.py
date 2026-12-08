#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
export_ple_bins.py -- 把 embed_tokens_per_layer 匯出成 C++ 讀的 bin 檔(Colab 執行)
  ple_quantized.bin : embedding_quantized 的原始位元組(uint8,[262144, 4480]),不做任何轉換
  ple_scale.bin     : embedding_scale(float32,[262144, 35])
"""
import numpy as np
from safetensors import safe_open

SAFETENSORS_PATH = "/content/drive/MyDrive/model.safetensors"
P = "model.language_model.embed_tokens_per_layer."

with safe_open(SAFETENSORS_PATH, framework="pt") as f:
    q = f.get_tensor(P + "embedding_quantized").numpy()
    s = f.get_tensor(P + "embedding_scale").float().numpy()
assert q.dtype == np.uint8 and q.shape == (262144, 4480), (q.dtype, q.shape)
assert s.shape == (262144, 35), s.shape
np.ascontiguousarray(q).tofile("ple_quantized.bin")
np.ascontiguousarray(s.astype(np.float32)).tofile("ple_scale.bin")
print(f"已匯出 ple_quantized.bin({q.nbytes/1e9:.2f} GB)與 ple_scale.bin({s.astype(np.float32).nbytes/1e6:.1f} MB)")
