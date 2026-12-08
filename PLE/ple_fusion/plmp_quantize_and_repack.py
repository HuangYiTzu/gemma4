#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plmp_quantize_and_repack.py
==============================
per_layer_model_projection.weight(bf16,1536->8960)-> INT8 per-channel 量化 -> 依 32 pseudo-channel tiling 打包。

輸出(OUTPUT_DIR):
  plmp_weight_pc00~31.bin / plmp_scale_pc00~31.bin : HBM 打包版(排列見 repack_plmp_weight)
  plmp_weight_int8_logical.bin : 邏輯陣列 int8 [8960,1536](輸出通道在前),給 golden / 同學 / testbench 對照
  w_scale_f32.bin              : float32 [8960],給 RMSNorm 同學的 Step0 常數表(未打包)
  per_layer_projection_norm_gamma_f32.bin : float32 [256],原始 γ(不加 1),給同學
  dma_index_table.json         : 每個 tile 的 offset / 對應層

NPC 可調(2026-11-04 決定 D7):--npc N(N ∈ 1,2,4,8,16,32,預設 32),CPP = 256/N,每個 tile 仍是一層。
   N≠32 時輸出到 ./plmp_bin_output_npcN/。前段 HLS 要用同一個 N 編譯(-DPROJ_NPC=N)。
⚠️ SLR 分配 [12,12,11] 未定案(D8 改由工具自動擺):它只寫進 dma_index_table.json 的 dest_slr 欄位,
   不影響每個 PC 檔的 byte 排列(tile 一律依 0..34 順序寫入)。
   量化函式與 ple_proj_golden.py 共用同一份(只有一個真相來源)。
用法:python plmp_quantize_and_repack.py [--npc N] --selftest   |   python plmp_quantize_and_repack.py [--npc N]   (Colab,真實權重)
"""

import os
import numpy as np

SAFETENSORS_PATH = "/content/drive/MyDrive/model.safetensors"
OUTPUT_DIR = "./plmp_bin_output"

K, N = 1536, 8960           # per_layer_model_projection: 1536 → 8960
DN, NPC, CPP = 256, 32, 8   # DN=256 對齊 35 層，每個 tile 剛好一層
SLR_TILES_ALLOCATION = [12, 12, 11]   # 只是 metadata(dest_slr),未定案;不影響打包排列


def set_npc(npc):
    """改 NPC(D7)。CPP = 256/NPC。N≠32 時輸出資料夾加後綴,避免蓋掉 NPC=32 的檔。"""
    global NPC, CPP, OUTPUT_DIR
    assert npc in (1, 2, 4, 8, 16, 32), "NPC 只支援 1,2,4,8,16,32(要整除 256,U280 只有 32 個 PC)"
    NPC, CPP = npc, DN // npc
    if npc != 32:
        OUTPUT_DIR = f"./plmp_bin_output_npc{npc}"
T0 = [0, 12, 24]


def quantize_int8_per_channel(W):
    """與 ple_proj_golden 共用:W [N,K] -> (int8 [N,K], float32 [N])。"""
    from ple_proj_golden import quantize_weight_int8_per_channel
    return quantize_weight_int8_per_channel(W)


def repack_plmp_weight(W_int8):
    """W_int8: [N, K] int8。回傳 NPC 個 HBM 通道各自的 bytearray。"""
    hbm_streams = [bytearray() for _ in range(NPC)]
    dma_index_table = []
    offset_bytes = 0

    for slr_id in range(3):
        for t in range(T0[slr_id], T0[slr_id] + SLR_TILES_ALLOCATION[slr_id]):
            blk = W_int8[t * DN:(t + 1) * DN]          # [256, 1536]
            for p in range(NPC):
                seg = blk[p * CPP:(p + 1) * CPP]        # [CPP, 1536]
                hbm_streams[p] += seg.tobytes()
            dma_index_table.append({
                "tile": t, "dest_slr": slr_id,
                "offset": offset_bytes, "len": CPP * K,
                "decoder_layer": t,   # DN=256 對齊層數，tile 編號就是層編號
            })
            offset_bytes += CPP * K

    return hbm_streams, dma_index_table


def repack_plmp_scale(scale):
    """scale: [N] float32。排列順序要跟權重完全一致，才能對得上。"""
    scale_streams = [bytearray() for _ in range(NPC)]
    for slr_id in range(3):
        for t in range(T0[slr_id], T0[slr_id] + SLR_TILES_ALLOCATION[slr_id]):
            blk = scale[t * DN:(t + 1) * DN]
            for p in range(NPC):
                seg = blk[p * CPP:(p + 1) * CPP]
                scale_streams[p] += seg.astype(np.float32).tobytes()
    return scale_streams


def verify_repack(W_int8, scale, hbm_streams, scale_streams):
    """寫檔前先驗證：從打包好的 bytes 重建回來，逐一比對是不是跟原始
    量化結果完全一致。跟 MLP 那邊 verify_one_layer() 同樣的把關邏輯。"""
    rebuilt_W = np.empty((N, K), dtype=np.int8)
    rebuilt_scale = np.empty((N,), dtype=np.float32)

    offset_w = [0] * NPC
    offset_s = [0] * NPC
    for slr_id in range(3):
        for t in range(T0[slr_id], T0[slr_id] + SLR_TILES_ALLOCATION[slr_id]):
            for p in range(NPC):
                w_bytes = hbm_streams[p][offset_w[p]:offset_w[p] + CPP * K]
                seg_w = np.frombuffer(w_bytes, dtype=np.int8).reshape(CPP, K)
                rebuilt_W[t * DN + p * CPP: t * DN + (p + 1) * CPP] = seg_w
                offset_w[p] += CPP * K

                s_bytes = scale_streams[p][offset_s[p]:offset_s[p] + CPP * 4]
                seg_s = np.frombuffer(s_bytes, dtype=np.float32)
                rebuilt_scale[t * DN + p * CPP: t * DN + (p + 1) * CPP] = seg_s
                offset_s[p] += CPP * 4

    ok_w = np.array_equal(rebuilt_W, W_int8)
    ok_s = np.allclose(rebuilt_scale, scale)
    return ok_w and ok_s


def selftest():
    rng = np.random.default_rng(0)
    W = rng.normal(0, 0.02, size=(N, K))
    Wq, sc = quantize_int8_per_channel(W)
    hbm, table = repack_plmp_weight(Wq)
    sst = repack_plmp_scale(sc)
    assert len(table) == 35 and all(len(x) == 35 * CPP * K for x in hbm)
    assert verify_repack(Wq, sc, hbm, sst), "round-trip 失敗"
    assert table[12]["dest_slr"] == 1 and table[24]["dest_slr"] == 2 and table[34]["decoder_layer"] == 34
    bad = bytearray(hbm[3]); bad[100] ^= 1; hbm[3] = bad
    assert not verify_repack(Wq, sc, hbm, sst), "故意改壞一個 byte 應該驗證失敗"
    print("[ok] 打包 round-trip:打包 -> 讀回逐值等於邏輯陣列;改壞 1 byte 會被抓到;每個 PC", 35 * CPP * K, "bytes")


def main():
    import json, torch
    from safetensors import safe_open
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with safe_open(SAFETENSORS_PATH, framework="pt") as f:
        W = f.get_tensor("model.language_model.per_layer_model_projection.weight").to(torch.float64).numpy()
        gamma = f.get_tensor("model.language_model.per_layer_projection_norm.weight").to(torch.float32).numpy()
    assert W.shape == (N, K), f"weight shape 不對: {W.shape}"
    assert gamma.shape == (256,), f"norm weight shape 不對: {gamma.shape}"

    Wq, scale = quantize_int8_per_channel(W)
    hbm, table = repack_plmp_weight(Wq)
    sst = repack_plmp_scale(scale)
    if not verify_repack(Wq, scale, hbm, sst):
        raise RuntimeError("repack 驗證失敗,已中止,不寫檔")
    print("[驗證] repack round-trip 通過")

    for p in range(NPC):
        open(os.path.join(OUTPUT_DIR, f"plmp_weight_pc{p:02d}.bin"), "wb").write(hbm[p])
        open(os.path.join(OUTPUT_DIR, f"plmp_scale_pc{p:02d}.bin"), "wb").write(sst[p])
    Wq.tofile(os.path.join(OUTPUT_DIR, "plmp_weight_int8_logical.bin"))
    scale.astype("<f4").tofile(os.path.join(OUTPUT_DIR, "w_scale_f32.bin"))
    gamma.astype("<f4").tofile(os.path.join(OUTPUT_DIR, "per_layer_projection_norm_gamma_f32.bin"))
    json.dump(table, open(os.path.join(OUTPUT_DIR, "dma_index_table.json"), "w"), indent=1)

    # 邏輯檔讀回再確認一次
    back = np.fromfile(os.path.join(OUTPUT_DIR, "plmp_weight_int8_logical.bin"), dtype=np.int8).reshape(N, K)
    assert np.array_equal(back, Wq)
    print(f"INT8 權重範圍 [{Wq.min()}, {Wq.max()}];w_scale 範圍 [{scale.min():.3e}, {scale.max():.3e}];"
          f"γ 範圍 [{gamma.min():.3f}, {gamma.max():.3f}]")
    print(f"輸出目錄: {OUTPUT_DIR}(每個 pc 權重 {len(hbm[0])} bytes)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--npc", type=int, default=32, help="HBM PC 數,預設 32")
    a, _ = ap.parse_known_args()
    set_npc(a.npc)
    selftest() if a.selftest else main()
