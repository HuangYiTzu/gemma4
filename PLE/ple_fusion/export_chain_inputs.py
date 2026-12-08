"""
export_chain_inputs.py -- 步驟 2(PLE 融合模組 → 注入 kernel 串接)用的 PLE 前段輸入(Colab 執行)

對 inject_token_ids_i32.bin 的 124 個 token(和 inj_dump/ 同一組、同一順序)匯出:
  token_ids_i32.bin   int32 [S]
  codes_int8.bin      int8  [S][1536]       embedding 的 2-bit 碼(值 -2..1),前段 kernel 的輸入
  tok_scale_f32.bin   float32 [S]           embedding_scale
  tok_q_u32.bin       uint32 [S]            round_half_even(tok_scale × 2^26),G1 的 AXI-Lite 純量
  proj_acc_int32.bin  int32 [S][35][256]    前段 golden(上板時前段 acc 必須逐值相同)
格式與 bdry/ 相同(小端、無 header),只是 token 換成 124 個。

用法(Colab,與 ple_proj_golden.py 放同一個資料夾;model.safetensors 路徑同 ple_proj_golden.py):
  python export_chain_inputs.py --ids-file inject_token_ids_i32.bin --out-dir inj_chain
"""
import argparse, json, os
import numpy as np
from ple_proj_golden import (SAFETENSORS_PATH, KEY_PROJ_W, KEY_EMB_Q, KEY_EMB_S, HIDDEN, NUM_LAYERS, PLE_DIM,
                             decode_offset_binary_2bit, quantize_weight_int8_per_channel, ple_projection, tok_scale_to_q)


def main():
    from safetensors import safe_open
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--out-dir", default="inj_chain")
    a = ap.parse_args()
    ids = np.fromfile(a.ids_file, dtype="<i4").astype(np.int64)
    S = len(ids)
    with safe_open(SAFETENSORS_PATH, framework="pt") as f:
        W = f.get_tensor(KEY_PROJ_W).float().numpy()
        eq = f.get_slice(KEY_EMB_Q)
        rows = np.stack([eq[int(i):int(i) + 1].numpy()[0] for i in ids])
        es = f.get_tensor(KEY_EMB_S).float().numpy()
    codes = decode_offset_binary_2bit(rows)
    assert codes.shape == (S, HIDDEN) and set(np.unique(codes)) <= {-2, -1, 0, 1}
    tok_scale = es[ids, 0].astype(np.float32)
    tok_q = tok_scale_to_q(tok_scale)
    Wq, _ = quantize_weight_int8_per_channel(W)
    acc = ple_projection(codes, Wq).reshape(S, NUM_LAYERS, PLE_DIM).astype("<i4")

    d = a.out_dir
    os.makedirs(d, exist_ok=True)
    out = {"token_ids_i32.bin": ids.astype("<i4"), "codes_int8.bin": codes.astype(np.int8),
           "tok_scale_f32.bin": tok_scale.astype("<f4"), "tok_q_u32.bin": tok_q.astype("<u4"),
           "proj_acc_int32.bin": acc}
    for name, arr in out.items():
        arr.tofile(os.path.join(d, name))
        back = np.fromfile(os.path.join(d, name), dtype=arr.dtype).reshape(arr.shape)
        assert np.array_equal(back, arr), name
    json.dump({"S": S, "source": os.path.basename(a.ids_file), "note": "token 順序與 inj_dump/ 相同",
               "tok_q_range": [int(tok_q.min()), int(tok_q.max())], "acc_absmax": int(np.abs(acc).max())},
              open(os.path.join(d, "chain_inputs_manifest.json"), "w"), indent=1, ensure_ascii=False)
    print(f"已寫出 {d}/:{S} 個 token")
    print(f"  前 5 個 id {ids[:5].tolist()}")
    print(f"  tok_q 範圍 [{tok_q.min()}, {tok_q.max()}](全詞表 [830319, 7353222])")
    print(f"  acc |max| {np.abs(acc).max()};codes 值 {sorted(np.unique(codes).tolist())}")


if __name__ == "__main__":
    main()
