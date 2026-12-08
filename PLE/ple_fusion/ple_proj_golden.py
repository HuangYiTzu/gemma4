#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ple_proj_golden.py  --  PLE 融合模組「前段」golden(你負責的部分)
=================================================================
raw INT2 embedding 碼 [S,1536] x INT8 權重 [8960,1536] (MUX,不用乘法器)
  -> INT32 累加器 [S,8960] -> reshape [S,35,256] -> 交給 RMSNorm 同學

全部是整數運算,硬體輸出必須「逐值相同」(bit-exact)。
交給同學的東西(介面):
  1. acc  : int32,排列 [token][layer 0..34][dim 0..255](= 8960 維的原順序切成 35 段)
  2. w_scale : float32 [8960],離線表(量化權重時算出,= max|W[n]|/127)
  3. tok_scale : float32,該 token 的 embedding_scale(Host 查 embedding LUT 時一起給)
  還原公式:real[k] = acc[k] * w_scale[k] * tok_scale   (k = 0..8959)

用法:
  python ple_proj_golden.py --selftest
  python ple_proj_golden.py --ids 2,100,5000      # Colab:真實權重 + 真實 embedding bin/safetensors
  python ple_proj_golden.py --dump-dir acc_dump    # 同時把 acc 寫成 bin 供 HLS testbench 比對
  python ple_proj_golden.py --export-dir scale_out # 只匯出靜態表:w_scale / INT8 權重 / γ(不需要 token)
  python ple_proj_golden.py --boundary-dump bdry   # 掃全詞表挑邊界 token(tok_scale 最小/最大、|acc| 最大/最小)+ 全 0 合成,
                                                   # 寫出 acc / tok_scale / tok_q 給 RMSNorm 同學逐值比對(掃描需數分鐘)
"""
import argparse, os
import numpy as np

SAFETENSORS_PATH = "/content/drive/MyDrive/model.safetensors"
HIDDEN, NUM_LAYERS, PLE_DIM = 1536, 35, 256
PROJ_N = NUM_LAYERS * PLE_DIM
P = "model.language_model."
KEY_PROJ_W = P + "per_layer_model_projection.weight"
KEY_NORM_W = P + "per_layer_projection_norm.weight"
KEY_EMB_Q = P + "embed_tokens.embedding_quantized"
KEY_EMB_S = P + "embed_tokens.embedding_scale"


def decode_offset_binary_2bit(data_u8):
    """INT2 offset-binary:value = code - 2,同一 byte 低位 lane 在前。[...,384] uint8 -> [...,1536] int8。"""
    out = np.empty(data_u8.shape[:-1] + (data_u8.shape[-1] * 4,), dtype=np.int8)
    for i in range(4):
        out[..., i::4] = (((data_u8.astype(np.int32) >> (2 * i)) & 3) - 2).astype(np.int8)
    return out


def quantize_weight_int8_per_channel(W):
    """離線:W [N,K] -> (Wq int8 [N,K], w_scale float32 [N])。scale[n]=max|W[n]|/127。只看權重。"""
    W = W.astype(np.float64)
    amax = np.max(np.abs(W), axis=1)
    scale = np.where(amax > 0, amax / 127.0, 1.0)
    Wq = np.clip(np.rint(W / scale[:, None]), -127, 127).astype(np.int8)
    return Wq, scale.astype(np.float32)


def mux_product(code, w):
    """INT2 碼 x INT8 權重 = {-2W,-W,0,W}:移位/取負/選擇。code [K], w [N,K] -> [N,K] int32。"""
    w32 = w.astype(np.int32)
    c = code[None, :]
    return np.where(c == 1, w32, np.where(c == -1, -w32, np.where(c == -2, -(w32 << 1), 0))).astype(np.int32)


def project_int(codes, Wq):
    """-> INT32 累加器 [S,8960](檢查不溢位)。"""
    acc = np.empty((codes.shape[0], Wq.shape[0]), dtype=np.int64)
    for s in range(codes.shape[0]):
        acc[s] = mux_product(codes[s], Wq).sum(axis=1, dtype=np.int64)
    assert acc.min() >= -(2 ** 31) and acc.max() <= 2 ** 31 - 1, "累加器超出 INT32"
    return acc.astype(np.int32)


def ple_projection(codes, Wq):
    """前段完整輸出:INT32 [S,35,256]。reshape 只是把 8960 切成 35 段,不改變數值。"""
    return project_int(codes, Wq).reshape(-1, NUM_LAYERS, PLE_DIM)


def dump_interface(acc, w_scale, tok_scale, out_dir):
    """寫出介面檔(給 HLS testbench / 同學比對)。acc 為 int32 小端 [S][35][256]。"""
    os.makedirs(out_dir, exist_ok=True)
    acc.astype("<i4").tofile(os.path.join(out_dir, "proj_acc_int32.bin"))
    w_scale.astype("<f4").tofile(os.path.join(out_dir, "w_scale_f32.bin"))
    tok_scale.astype("<f4").tofile(os.path.join(out_dir, "tok_scale_f32.bin"))


def export_static_tables(W, gamma, out_dir):
    """離線匯出(只看權重,與 token 無關):
       w_scale_f32.bin                          float32 小端 [8960],w_scale[n] = max|W[n]|/127
       plmp_weight_int8_logical.bin             int8 [8960,1536](輸出通道在前),未打包
       per_layer_projection_norm_gamma_f32.bin  float32 [256],原始 γ(直接乘、不加 1)
    寫完立刻讀回比對。回傳 (Wq, w_scale)。"""
    os.makedirs(out_dir, exist_ok=True)
    Wq, ws = quantize_weight_int8_per_channel(W)
    ws.astype("<f4").tofile(os.path.join(out_dir, "w_scale_f32.bin"))
    Wq.tofile(os.path.join(out_dir, "plmp_weight_int8_logical.bin"))
    g = np.asarray(gamma, dtype=np.float32)
    g.astype("<f4").tofile(os.path.join(out_dir, "per_layer_projection_norm_gamma_f32.bin"))
    assert np.array_equal(np.fromfile(os.path.join(out_dir, "w_scale_f32.bin"), dtype="<f4"), ws)
    assert np.array_equal(np.fromfile(os.path.join(out_dir, "plmp_weight_int8_logical.bin"), dtype=np.int8).reshape(Wq.shape), Wq)
    assert np.array_equal(np.fromfile(os.path.join(out_dir, "per_layer_projection_norm_gamma_f32.bin"), dtype="<f4"), g)
    return Wq, ws


TOK_Q_SHIFT = 26


def tok_scale_to_q(tok_scale):
    """給 RMSNorm 同學:tok_q = round(tok_scale * 2^26)(round-half-to-even),ap_uint<24>。
    float32 x 2^26 是 2 的冪次,在 float64 內精確。同學給的全詞表範圍:830319 ~ 7353222。"""
    q = np.rint(np.asarray(tok_scale, dtype=np.float64) * float(1 << TOK_Q_SHIFT)).astype(np.int64)
    return q


def select_boundary_tokens(emb_q_all, tok_scale_all, Wq, chunk=1024):
    """掃全詞表,回傳 {標籤: token id}。per-token |acc| 最大值用 float32 矩陣乘法算:
    所有部分和都是 < 2^24 的整數,float32 內精確,結果與整數累加相同。"""
    V = emb_q_all.shape[0]
    Wf = Wq.astype(np.float32).T.copy()                       # [1536, 8960]
    maxabs = np.empty(V, dtype=np.int64)
    for a in range(0, V, chunk):
        c = decode_offset_binary_2bit(emb_q_all[a:a + chunk]).astype(np.float32)
        maxabs[a:a + chunk] = np.rint(np.abs(c @ Wf).max(axis=1)).astype(np.int64)
    sc = np.asarray(tok_scale_all, dtype=np.float32)
    return {"tok_scale_min": int(np.argmin(sc)), "tok_scale_max": int(np.argmax(sc)),
            "acc_absmax_max": int(np.argmax(maxabs)), "acc_absmax_min": int(np.argmin(maxabs))}, maxabs


def dump_boundary(emb_q_all, tok_scale_all, Wq, w_scale, out_dir, chunk=1024):
    import json
    picks, maxabs = select_boundary_tokens(emb_q_all, tok_scale_all, Wq, chunk)
    labels = list(picks.keys()); ids = [picks[k] for k in labels]
    codes = decode_offset_binary_2bit(emb_q_all[ids])
    tok = np.asarray(tok_scale_all, dtype=np.float32)[ids]
    # 合成:acc 全 0(碼全 0),借用 tok_scale 最小的那個 token 的 scale
    codes = np.concatenate([codes, np.zeros((1, HIDDEN), np.int8)], axis=0)
    tok = np.concatenate([tok, tok[:1]]); labels.append("synthetic_all_zero_codes"); ids.append(-1)
    acc = ple_projection(codes, Wq)
    dump_interface(acc, w_scale, tok, out_dir)
    tq = tok_scale_to_q(tok)
    tq.astype("<u4").tofile(os.path.join(out_dir, "tok_q_u32.bin"))
    np.array(ids, dtype="<i4").tofile(os.path.join(out_dir, "token_ids_i32.bin"))
    allq = tok_scale_to_q(tok_scale_all)
    info = {"labels": labels, "token_ids": ids, "tok_scale": [float(x) for x in tok], "tok_q": [int(x) for x in tq],
            "acc_absmax": [int(np.abs(acc[i]).max()) for i in range(len(ids))],
            "fullvocab_tok_q_range": [int(allq.min()), int(allq.max())],
            "fullvocab_acc_absmax_range": [int(maxabs.min()), int(maxabs.max())]}
    json.dump(info, open(os.path.join(out_dir, "boundary_tokens.json"), "w"), indent=1, ensure_ascii=False)
    return info


def selftest():
    b = np.array([[0b11_10_01_00]], dtype=np.uint8)           # lanes: 0,1,2,3 -> -2,-1,0,1
    assert decode_offset_binary_2bit(b).tolist() == [[-2, -1, 0, 1]]
    rng = np.random.default_rng(0)
    S = 3
    codes = rng.integers(-2, 2, size=(S, HIDDEN)).astype(np.int8)
    W = rng.normal(0, 0.02, size=(PROJ_N, HIDDEN)).astype(np.float32)
    Wq, ws = quantize_weight_int8_per_channel(W)
    assert Wq.min() >= -127 and ws.shape == (PROJ_N,)
    acc = ple_projection(codes, Wq)
    ref = np.stack([Wq.astype(np.int64) @ c.astype(np.int64) for c in codes]).reshape(S, NUM_LAYERS, PLE_DIM)
    assert acc.dtype == np.int32 and acc.shape == (S, NUM_LAYERS, PLE_DIM)
    assert np.array_equal(acc.astype(np.int64), ref), "MUX 與一般乘法不一致"
    # reshape 順序:acc[s, l, d] 必須等於 8960 維向量的第 l*256+d 個
    flat = project_int(codes, Wq)
    assert acc[1, 7, 13] == flat[1, 7 * PLE_DIM + 13]
    # 理論最壞值
    worst = HIDDEN * 2 * 127
    print(f"[ok] 投影前段:MUX == 一般乘法(整數逐值相同);acc 範圍 [{acc.min()}, {acc.max()}];理論最壞 {worst} < 2^31")
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        dump_interface(acc, ws, np.ones(S, np.float32), d)
        back = np.fromfile(os.path.join(d, "proj_acc_int32.bin"), dtype="<i4").reshape(acc.shape)
        assert np.array_equal(back, acc)
    print("[ok] 介面檔寫出再讀回一致")
    with tempfile.TemporaryDirectory() as d:
        gm = rng.uniform(0.1, 5, PLE_DIM).astype(np.float32)
        Wq2, ws2 = export_static_tables(W, gm, d)
        assert np.array_equal(Wq2, Wq) and np.array_equal(ws2, ws)
        assert os.path.getsize(os.path.join(d, "w_scale_f32.bin")) == PROJ_N * 4
        assert os.path.getsize(os.path.join(d, "plmp_weight_int8_logical.bin")) == PROJ_N * HIDDEN
    print("[ok] 靜態表匯出(w_scale / INT8 權重 / γ)寫出再讀回一致;大小 8960*4 與 8960*1536 bytes 正確")
    # tok_q:同學給的範圍端點與 .5 平手(取偶數)
    assert tok_scale_to_q(np.float32(830319 / 2 ** 26)) == 830319 and tok_scale_to_q(np.float32(7353222 / 2 ** 26)) == 7353222
    assert tok_scale_to_q(np.float32(830319.5 / 2 ** 26)) == 830320 and tok_scale_to_q(np.float32(830320.5 / 2 ** 26)) == 830320
    print("[ok] tok_q = round(tok_scale * 2^26):範圍端點正確,.5 平手取偶數")
    # 邊界 token 掃描與傾印(小詞表合成資料)
    Vs = 300
    eq = rng.integers(0, 256, size=(Vs, HIDDEN // 4), dtype=np.uint8)
    ts = rng.uniform(0.0124, 0.1096, size=Vs).astype(np.float32)
    with tempfile.TemporaryDirectory() as d:
        info = dump_boundary(eq, ts, Wq, ws, d, chunk=64)
        full = project_int(decode_offset_binary_2bit(eq), Wq)
        mx = np.abs(full).max(axis=1)
        assert info["token_ids"][2] == int(np.argmax(mx)) and info["token_ids"][3] == int(np.argmin(mx))
        assert info["acc_absmax"][2] == int(mx.max()) and info["acc_absmax"][4] == 0
        back = np.fromfile(os.path.join(d, "proj_acc_int32.bin"), dtype="<i4").reshape(len(info["token_ids"]), NUM_LAYERS, PLE_DIM)
        assert np.array_equal(back[2], project_int(decode_offset_binary_2bit(eq[[info["token_ids"][2]]]), Wq).reshape(NUM_LAYERS, PLE_DIM))
        assert os.path.getsize(os.path.join(d, "tok_q_u32.bin")) == 4 * len(info["token_ids"])
    print("[ok] 邊界 token 掃描(float32 BLAS)與整數累加結果一致;傾印檔寫出讀回一致")


def main():
    from safetensors import safe_open
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="2,100,5000,262143")
    ap.add_argument("--dump-dir", default=None)
    ap.add_argument("--export-dir", default=None, help="只匯出 w_scale / INT8 權重 / γ,不跑 token")
    ap.add_argument("--boundary-dump", default=None, help="掃全詞表挑邊界 token 並傾印 acc / tok_scale / tok_q")
    args, _ = ap.parse_known_args()
    if args.boundary_dump:
        with safe_open(SAFETENSORS_PATH, framework="pt") as f:
            W = f.get_tensor(KEY_PROJ_W).float().numpy()
            eq = f.get_tensor(KEY_EMB_Q).numpy()
            es = f.get_tensor(KEY_EMB_S).float().numpy()[:, 0]
        Wq, ws = quantize_weight_int8_per_channel(W)
        info = dump_boundary(eq, es, Wq, ws, args.boundary_dump)
        print(f"已寫出到 {args.boundary_dump}")
        for lab, i, ts_, tq_, am in zip(info["labels"], info["token_ids"], info["tok_scale"], info["tok_q"], info["acc_absmax"]):
            print(f"  {lab:28s} token_id={i:7d}  tok_scale={ts_:.6g}  tok_q={tq_:8d}  |acc|max={am}")
        print(f"全詞表 tok_q 範圍 {info['fullvocab_tok_q_range']}(同學給的:[830319, 7353222])")
        print(f"全詞表 per-token |acc| 最大值範圍 {info['fullvocab_acc_absmax_range']}")
        return
    if args.export_dir:
        with safe_open(SAFETENSORS_PATH, framework="pt") as f:
            W = f.get_tensor(KEY_PROJ_W).float().numpy()
            gamma = f.get_tensor(KEY_NORM_W).float().numpy()
        assert W.shape == (PROJ_N, HIDDEN), W.shape
        assert gamma.shape == (PLE_DIM,), gamma.shape
        Wq, ws = export_static_tables(W, gamma, args.export_dir)
        print(f"已匯出到 {args.export_dir}(讀回比對通過)")
        print(f"  w_scale_f32.bin                         float32 [{ws.shape[0]}],範圍 [{ws.min():.3e}, {ws.max():.3e}]")
        print(f"  plmp_weight_int8_logical.bin            int8 {Wq.shape},範圍 [{Wq.min()}, {Wq.max()}]")
        print(f"  per_layer_projection_norm_gamma_f32.bin float32 [{gamma.shape[0]}],範圍 [{gamma.min():.3f}, {gamma.max():.3f}]")
        return
    ids = np.array([int(x) for x in args.ids.split(",")])
    with safe_open(SAFETENSORS_PATH, framework="pt") as f:
        W = f.get_tensor(KEY_PROJ_W).float().numpy()
        emb_q = f.get_slice(KEY_EMB_Q)
        emb_s = f.get_tensor(KEY_EMB_S).float().numpy()
        rows = np.stack([emb_q[int(i):int(i) + 1].numpy()[0] for i in ids])
    codes = decode_offset_binary_2bit(rows)
    assert set(np.unique(codes)) <= {-2, -1, 0, 1}
    Wq, ws = quantize_weight_int8_per_channel(W)
    acc = ple_projection(codes, Wq)
    ref = np.stack([Wq.astype(np.int64) @ c.astype(np.int64) for c in codes]).reshape(acc.shape)
    print(f"MUX vs 一般乘法:{'逐值相同 OK' if np.array_equal(acc.astype(np.int64), ref) else '不一致!'}")
    print(f"acc 範圍 [{acc.min()}, {acc.max()}];w_scale 範圍 [{ws.min():.3e}, {ws.max():.3e}]")
    tok_scale = emb_s[ids, 0].astype(np.float32)
    real = (acc.reshape(len(ids), -1).astype(np.float32) * ws[None]) * tok_scale[:, None]
    pf = ((codes.astype(np.float32) * tok_scale[:, None]) @ W.astype(np.float32).T)
    print(f"還原後 vs 權重不量化的 float 投影:最大差 {np.max(np.abs(real - pf)):.3e}(INT8 權重量化誤差)")
    if args.dump_dir:
        dump_interface(acc, ws, tok_scale, args.dump_dir)
        print(f"已寫出介面檔到 {args.dump_dir}")


if __name__ == "__main__":
    ap0 = argparse.ArgumentParser(add_help=False); ap0.add_argument("--selftest", action="store_true")
    a0, _ = ap0.parse_known_args()
    selftest() if a0.selftest else main()
