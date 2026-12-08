#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ple_inject_golden.py -- decoder layer 內「PLE 注入」整數 golden model(gate -> GELU -> x pli -> projection)
===========================================================================================================
範圍:從「residual(Add② 之後、乘 layer_scalar 之前)」到「per_layer_projection 的輸出」,
      停在 Post_PLE LayerNorm 之前(norm 是 RMSNorm 同學的)。

真實模型的規則(apply_srq 原始碼已確認):
    apply_srq(x, s) = clamp(round(x / s), -128, 127) * s      (torch.round = 四捨五入取偶數;s=0 則不量化)
    QuantizedLinear.forward = apply_srq(F.linear(apply_srq(x, s_in), 反量化權重), s_out)
所以整條整數化資料流是:
    h:寬 residual tap(Add② 之後、乘 layer_scalar 之前;定點 F_RES=7、RES_BITS=26 位有號,由 RMSNorm 同學交進來)
      -> [Q1] INT8 @s_in_g     = clamp(rint(h * 2^-7 / s_in_g), -128, 127)    <- **PLE 這邊做**(2026-11-02 與同學討論決定);每層一個 M+shift
         (若改成同學做,inject_layer(wide=False) 直接收 INT8 的 q1)
      -> [MAC1] acc_g[n]       = sum_k Wg[n,k] * q1[k]                  (INT8xINT8 -> INT32)
      -> [Q2] INT8 @s_out_g    = clamp(rint(acc_g[n] * ws_g[n]*s_in_g/s_out_g), -128, 127)   <- 每通道 M+shift
      -> [LUT] GELU 256 項/層    lut[q+128] = rint(gelu_tanh(q*s_out_g) * 2^frac_L)  (frac_L 每層自動選,讓 LUT 放進 INT16)
      -> [MUL] prod            = lut * pli_int16(@2^-10)                  (scale 2^-(frac_L+10))
      -> [Q3] INT8 @s_in_p     = clamp(rint(prod * 2^-(frac_L+10) / s_in_p), -128, 127)    <- 整層一個 M+shift
      -> [MAC2] acc_p[n]       = sum_k Wp[n,k] * q3[k]                  (INT8xINT8 -> INT32)
      -> 輸出 acc_p(INT32 累加器)。**不做 output 量化(Q4)**:還原(acc_p*ws_p*s_in_p)、output_activation_scale 的
         量化/夾位、Post_PLE norm 全部交給 RMSNorm 同學(其 Step0)。Q4 只在比對時當檢查用(check_q4)。

M+shift:m = 實數乘數,M = rint(m*2^sh) 落在 [2^30, 2^31),結果 = (v*M + 2^(sh-1)) >> sh(算術右移,等於 round-half-up)。
         v*M 需 64-bit 乘法。與 rint(四捨五入取偶數)只在剛好 .5 時不同(最多差 1)。

用法(Colab):
  python ple_inject_golden.py --selftest          # 不需模型
  python ple_inject_golden.py                      # 與真實模型逐層比對
  python ple_inject_golden.py --export-dir inj_const   # 另外輸出 M/shift/LUT 常數表(給 HLS)
"""
import argparse, json, os
import numpy as np

# ===== 設定區 =====
SAFETENSORS_PATH = "/content/drive/MyDrive/model.safetensors"
MODEL_ID = "google/gemma-4-E2B-it-qat-mobile-transformers"
NUM_LAYERS = 35
TEXTS = [
    "The quick brown fox jumps over the lazy dog, and today the weather is unusually cold for this time of year.",
    "In 1969, astronauts landed on the Moon; the mission required years of engineering, careful planning, and enormous teamwork.",
    "def fibonacci(n):\n    return n if n < 2 else fibonacci(n - 1) + fibonacci(n - 2)",
    "台灣的新竹以風和科學園區聞名,許多半導體公司的總部都設在這裡。",
    "Photosynthesis converts light energy into chemical energy stored in glucose, releasing oxygen as a byproduct.",
]
F_RES = 7                  # residual 小數位元(2^-7)
RES_BITS = 26              # residual 寬 tap 位寬(有號),依 RMSNorm 同學的設計;實測最大約 730*2^7 -> 18 bit
ACC_BITS_GATE = 26         # gate 累加器位寬(有號):理論最壞 1536*128*128 = 25,165,824 < 2^25
ACC_BITS_PROJ = 24         # projection 累加器位寬(有號):理論最壞 256*128*128 = 4,194,304 = 2^22,需 24 bit(若權重不含 -128 則 23 bit 夠)
PLI_FRAC = 10              # per_layer_inputs INT16 的小數位元(2^-10)
LUT_FRAC = None            # GELU LUT 小數位元:None=每層自動選(讓該層 LUT 最大值剛好放進 INT16);也可填固定整數(如 13=Q3.13)
# ==================
P = "model.language_model.layers.{}."


# ---------------------------------------------------------------- 基本運算
def srq_int(x, s):
    """apply_srq 的整數部分(float32 除法,與真實模型一致):回傳 int32 -128..127。"""
    x32 = np.asarray(x, dtype=np.float32)
    return np.clip(np.rint(x32 / np.float32(s)), -128, 127).astype(np.int32)


def mult_to_m_shift(m):
    """實數乘數(陣列)-> (M int64 in [2^30,2^31), sh int)。m 必須 > 0。"""
    m = np.asarray(m, dtype=np.float64)
    assert np.all(m > 0)
    e = np.floor(np.log2(m)).astype(np.int64)
    sh = 30 - e
    M = np.rint(m * np.exp2(sh.astype(np.float64))).astype(np.int64)
    over = M >= (1 << 31)
    M = np.where(over, M >> 1, M)
    sh = np.where(over, sh - 1, sh)
    assert np.all((M >= (1 << 30)) & (M < (1 << 31)))
    return M, sh


def requant_fixed(v, M, sh):
    """v int(陣列,最後一軸與 M 對齊或 M 為純量)-> clamp(round_half_up(v*M / 2^sh), -128, 127)。需 64-bit 不溢位。"""
    v = np.asarray(v, dtype=np.int64)
    M = np.asarray(M, dtype=np.int64); sh = np.asarray(sh, dtype=np.int64)
    if float(np.max(np.abs(v))) * float(2 ** 31) >= 2 ** 62:
        # v*M 會超過 int64:改用 Python 任意精度整數(只影響 golden;硬體要用更寬的乘法器,見報告的 prodbits)
        vb, Mb, shb = np.broadcast_arrays(v.astype(object), M.astype(object), sh.astype(object))
        r = np.empty(vb.shape, dtype=object)
        for idx in np.ndindex(vb.shape):
            r[idx] = (int(vb[idx]) * int(Mb[idx]) + (1 << (int(shb[idx]) - 1))) >> int(shb[idx])
        return np.clip(r.astype(np.int64), -128, 127).astype(np.int32)
    r = (v * M + (np.int64(1) << (sh - 1))) >> sh
    return np.clip(r, -128, 127).astype(np.int32)


def requant_ideal(v, m):
    """理想版(float64 rint,四捨五入取偶數),用來對照 M+shift 的誤差。"""
    return np.clip(np.rint(np.asarray(v, dtype=np.float64) * np.asarray(m, dtype=np.float64)), -128, 127).astype(np.int32)


def gelu_tanh(x):
    x = np.asarray(x, dtype=np.float64)
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))


def auto_lut_frac(s_out_g, bits=16):
    """該層 GELU 最大值 gmax = max|gelu(q*s_out_g)|;選最大的 frac 使 rint(gmax*2^frac) <= 2^(bits-1)-1。"""
    q = np.arange(-128, 128, dtype=np.float64)
    gmax = float(np.max(np.abs(gelu_tanh(q * float(s_out_g)))))
    return int(np.clip(np.floor(np.log2((2 ** (bits - 1) - 1) / max(gmax, 1e-12))), 0, 24))


def build_gelu_lut(s_out_g, frac):
    """256 項:index = q+128(q=-128..127),值 = rint(gelu(q*s_out_g) * 2^frac),int32。"""
    q = np.arange(-128, 128, dtype=np.float64)
    return np.rint(gelu_tanh(q * float(s_out_g)) * 2.0 ** frac).astype(np.int32)


def bits_needed(m):
    """能容納 [-m, m] 的最小有號位寬。"""
    return int(m).bit_length() + 1


def check_acc_width(acc, bits, name):
    """累加結果是否都放得進 bits 位有號整數;放不進就報錯(位寬不夠會讓硬體溢位、與 golden 不同)。"""
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    a_min, a_max = int(np.min(acc)), int(np.max(acc))
    assert lo <= a_min and a_max <= hi, f"{name} 累加器 [{a_min}, {a_max}] 超出 {bits} bit 有號範圍 [{lo}, {hi}]"


def int_mac(Wq, xq):
    """Wq int8 [N,K] x xq int [S,K] -> acc int64 [S,N](float64 BLAS,值皆為整數且 <2^53,結果精確)。"""
    return np.rint(xq.astype(np.float64) @ Wq.astype(np.float64).T).astype(np.int64)


# ---------------------------------------------------------------- 一層
def make_consts(Wg, wsg, Wp, wsp, sc, lut_frac=None):
    """從 checkpoint 張量算出該層全部常數(給 HLS 的 M/shift/LUT 都在這)。"""
    if lut_frac is None:
        lut_frac = LUT_FRAC if LUT_FRAC is not None else auto_lut_frac(sc["g_out"])
    ws_g = np.asarray(wsg, np.float64).reshape(-1); ws_p = np.asarray(wsp, np.float64).reshape(-1)
    c = {"Wg": Wg, "Wp": Wp, "sc": sc,
         "m_g": ws_g * sc["g_in"] / sc["g_out"],               # [256]
         "m_p": ws_p * sc["p_in"] / sc["p_out"],               # [1536]
         "m_res": 2.0 ** -F_RES / sc["g_in"],                   # 純量:residual 定點(2^-7)-> INT8 @s_in_g
         "m_mul": 2.0 ** -(lut_frac + PLI_FRAC) / sc["p_in"],   # 純量:prod -> INT8 @s_in_p
         "lut_frac": lut_frac, "lut": build_gelu_lut(sc["g_out"], lut_frac)}
    c["Mg"], c["shg"] = mult_to_m_shift(c["m_g"])
    c["Mmul"], c["shmul"] = mult_to_m_shift(np.array([c["m_mul"]]))
    c["Mres"], c["shres"] = mult_to_m_shift(np.array([c["m_res"]]))
    return c


def inject_layer(x, pli_int, c, fixed=True, wide=True):
    """wide=True:x = h_int [S,1536] 寬 residual(@2^-7,RES_BITS 位有號),本函式做 Q1;
    wide=False:x = q1 [S,1536] INT8(@s_in_g,已由別處量化)。pli_int [S,256] int16(@2^-10)。
    fixed=True:全部用 M+shift(硬體版);False:理想 rint 版(只用來看 M+shift 帶來多少誤差)。
    回傳各級整數結果。"""
    rq = (lambda v, M, sh, m: requant_fixed(v, M, sh)) if fixed else (lambda v, M, sh, m: requant_ideal(v, m))
    if wide:
        x = np.asarray(x, dtype=np.int64)
        check_acc_width(x, RES_BITS, "residual tap")
        q1 = rq(x, c["Mres"][0], c["shres"][0], c["m_res"])
    else:
        q1 = np.asarray(x, dtype=np.int64)
        assert q1.min() >= -128 and q1.max() <= 127, "q1 必須是 INT8"
    acc_g = int_mac(c["Wg"], q1)
    check_acc_width(acc_g, ACC_BITS_GATE, "gate")
    q2 = rq(acc_g, c["Mg"], c["shg"], c["m_g"])
    g = c["lut"][q2 + 128].astype(np.int64)
    prod = g * pli_int.astype(np.int64)
    q3 = rq(prod, c["Mmul"][0], c["shmul"][0], c["m_mul"])
    acc_p = int_mac(c["Wp"], q3)
    check_acc_width(acc_p, ACC_BITS_PROJ, "projection")
    return {"q1": q1, "acc_g": acc_g, "q2": q2, "g": g, "prod": prod, "q3": q3, "acc_p": acc_p}


def check_q4(acc_p, c):
    """只用來比對真實模型:acc_p 還原並套 output_activation_scale 的量化(理想 rint)。不是硬體輸出。"""
    return requant_ideal(acc_p, c["m_p"])


def to_wide_inputs(h_float, pli_float):
    """float 輸入 -> 寬 residual tap(h * 2^7 取 rint,不飽和)+ INT16 pli。"""
    h_int = np.rint(np.asarray(h_float, np.float64) * 2.0 ** F_RES).astype(np.int64)
    pli_int = np.clip(np.rint(np.asarray(pli_float, np.float64) * 2.0 ** PLI_FRAC), -32768, 32767).astype(np.int64)
    return h_int, pli_int


def to_fixed_inputs(h_float, pli_float, s_in_g):
    """float 輸入 -> 硬體整數輸入。
    q1:用 apply_srq 規則(float32 除法、rint、夾位)模擬「RMSNorm 同學交進來的 INT8」,只是測試用替身;
    pli:INT16 @2^-10(RNE + 飽和)。"""
    q1 = srq_int(h_float, s_in_g)
    pli_int = np.clip(np.rint(np.asarray(pli_float, np.float64) * 2.0 ** PLI_FRAC), -32768, 32767).astype(np.int64)
    return q1, pli_int


def diff_stats(a, b):
    d = (np.asarray(a, np.int64) - np.asarray(b, np.int64)).ravel()
    return {"exact": float(np.mean(d == 0)), "pm1": float(np.mean(np.abs(d) == 1)), "gt1": float(np.mean(np.abs(d) > 1)),
            "maxabs": int(np.max(np.abs(d))) if d.size else 0}


# ---------------------------------------------------------------- selftest
def selftest():
    rng = np.random.default_rng(0)
    # 1) M+shift 表示正確
    m = np.array([1e-5, 3.3e-4, 0.7, 2.5e-7])
    M, sh = mult_to_m_shift(m)
    assert np.max(np.abs(M / np.exp2(sh.astype(float)) / m - 1)) < 2 ** -29
    # 2) requant_fixed 與理想 rint 只在 .5 tie 以外完全相同
    v = rng.integers(-3_000_000, 3_000_000, size=(50, 64))
    mm = rng.uniform(1e-5, 6e-5, size=64)
    Mq, shq = mult_to_m_shift(mm)
    a = requant_fixed(v, Mq, shq); b = requant_ideal(v, mm)
    assert np.max(np.abs(a - b)) <= 1 and np.mean(a == b) > 0.999, diff_stats(a, b)
    # 3) 整層:假權重/假 scale,固定點 vs 理想(float 邏輯)
    S = 8
    Wg = rng.integers(-127, 128, (256, 1536)).astype(np.int8); wsg = rng.uniform(1e-5, 5e-5, 256)
    Wp = rng.integers(-127, 128, (1536, 256)).astype(np.int8); wsp = rng.uniform(1e-3, 3e-3, 1536)
    sc = {"g_in": 0.2, "g_out": 0.08, "p_in": 0.03, "p_out": 0.5}
    c = make_consts(Wg, wsg, Wp, wsp, sc)
    h = rng.normal(0, 30, (S, 1536)); pli = rng.normal(0, 3, (S, 256))
    q1, pi = to_fixed_inputs(h, pli, sc["g_in"])
    rf = inject_layer(q1, pi, c, fixed=True, wide=False); ri = inject_layer(q1, pi, c, fixed=False, wide=False)
    for k in ("q2", "q3"):
        assert np.all(rf[k] >= -128) and np.all(rf[k] <= 127)
    # 位寬檢查:極端輸入(全 -128 / 全 127,權重同號)也要放得進理論位寬;超出位寬要報錯
    Wmax = np.full((256, 1536), 127, np.int8); xq = np.full((2, 1536), 127)
    check_acc_width(int_mac(Wmax, xq), ACC_BITS_GATE, "gate(最壞)")
    Wmin = np.full((256, 1536), -128, np.int8); xq = np.full((2, 1536), -128)
    check_acc_width(int_mac(Wmin, xq), ACC_BITS_GATE, "gate(最壞 -128)")
    check_acc_width(int_mac(np.full((1536, 256), -128, np.int8), np.full((2, 256), -128)), ACC_BITS_PROJ, "proj(最壞 -128)")
    try:
        check_acc_width(int_mac(Wmin, xq), 25, "gate"); raise SystemExit("位寬檢查沒有抓到溢位!")
    except AssertionError:
        pass
    assert bits_needed(25165824) == 26 and bits_needed(4194304) == 24
    assert np.max(np.abs(rf["acc_g"]) ) < 2 ** 31 and np.max(np.abs(rf["acc_p"])) < 2 ** 31
    # 4) 獨立浮點參考(與整數路徑同公式,float64)
    # 寬 residual 路徑(Q1 在本檔):與 INT8 輸入路徑相比,q1 只應在剛好 .5 或 2^-7 取樣造成的邊界上差 1
    hi, _ = to_wide_inputs(h, pli)
    rw = inject_layer(hi, pi, c, fixed=True, wide=True)
    d1 = diff_stats(rw["q1"], q1); assert d1["maxabs"] <= 1 and d1["exact"] > 0.98, d1
    check_acc_width(np.array([(1 << 25) - 1, -(1 << 25)]), RES_BITS, "residual tap")
    try:
        check_acc_width(np.array([1 << 25]), RES_BITS, "residual tap"); raise SystemExit("residual 位寬檢查沒抓到!")
    except AssertionError:
        pass
    og = np.clip(np.rint((q1 @ (Wg.astype(float) * wsg[:, None]).T * sc["g_in"]) / sc["g_out"]), -128, 127)
    assert np.mean(og == rf["q2"]) > 0.99
    # 5) LUT:q=0 -> 0;單調區間;形狀
    assert c["lut"].shape == (256,) and c["lut"][128] == 0
    print(f"[ok] selftest:M+shift 表示正確;固定點 vs 理想 acc_p 逐值相同比例 {diff_stats(rf['acc_p'], ri['acc_p'])['exact']:.4f},"
          f"INT32 不溢位,LUT 形狀正確")
    print(f"     LUT 範圍 [{c['lut'].min()}, {c['lut'].max()}](INT16 範圍 ±32767:{'OK' if np.max(np.abs(c['lut'])) <= 32767 else '超出!'})")


# ---------------------------------------------------------------- 真實模型比對
def fix_ple_embedding_scale(model):
    """把 checkpoint 的 PLE embedding_scale [262144, 35] 放回模型(新版 transformers 載入時會把它重設成 [262144, 1] 的 1)。
    QuantizedEmbedding._dequantize_weights 會依 scale.shape[-1] 自動分塊(8960 / 35 = 256 維一塊 = 一層),所以放回去即可。"""
    import torch
    from safetensors import safe_open
    key = "model.language_model.embed_tokens_per_layer.embedding_scale"
    mod = [m for n, m in model.named_modules() if n.endswith("embed_tokens_per_layer") and "language_model" in n][0]
    with safe_open(SAFETENSORS_PATH, framework="pt") as f:
        t = f.get_tensor(key).float()
    assert t.shape == (mod.num_embeddings, NUM_LAYERS), t.shape
    assert not torch.all(t == 1.0), "embedding_scale 全是 1,讀錯了?"
    mod.embedding_scale = torch.nn.Parameter(t.to(mod.embedding_quantized.device), requires_grad=False)
    print(f"[fix] PLE embedding_scale 已換成 checkpoint 的 {tuple(t.shape)}(範圍 {t.min():.4g} ~ {t.max():.4g})")


def main():
    import torch
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--export-dir", default=None)
    ap.add_argument("--dump-dir", default=None, help="傾印 acc_p(輸出)、residual 與 per_layer_inputs(輸入)、Q1/Q2/Q3 中間結果,給 HLS testbench 比對")
    ap.add_argument("--f-res", type=int, default=None, help="覆蓋 residual tap 的小數位元(預設 7);用來看 tap 精度對結果的影響")
    args, _ = ap.parse_known_args()
    global F_RES
    if args.f_res is not None:
        F_RES = args.f_res
    print(f"residual tap:F_RES={F_RES}(2^-{F_RES}),RES_BITS={RES_BITS}")

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    # transformers 5.x 把 PLE 的 embedding_scale 定義成 [262144,1],但 checkpoint 是 [262144,35](每層一組)。
    # ignore_mismatched_sizes=True 讓它載入,隨後 fix_ple_embedding_scale 把真實的 [262144,35] 放回去
    # (不放回去的話縮放會變成 1,per_layer_inputs 就是錯的)。
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True, dtype=torch.float32,
                                                 device_map="auto", ignore_mismatched_sizes=True).to(torch.float32).eval()
    fix_ple_embedding_scale(model)

    def find(suffix):
        for n, m in model.named_modules():
            if n.endswith(suffix) and "language_model" in n:
                return m
        raise RuntimeError(suffix)

    store = {i: {} for i in range(NUM_LAYERS)}
    hooks = []
    npf = lambda t: t.detach().float().cpu().numpy()[0]

    def dec_pre(i):
        def h(module, args, kwargs):
            v = args[1] if len(args) > 1 and torch.is_tensor(args[1]) else kwargs["per_layer_input"]
            store[i].setdefault("pli", []).append(npf(v))
        return h

    def lin_hook(i, name):
        def h(module, args, kwargs, output):
            x = args[0] if len(args) > 0 else kwargs.get("hidden_states")
            store[i].setdefault(name + "_in", []).append(npf(x)); store[i].setdefault(name + "_out", []).append(npf(output))
        return h

    for i in range(NUM_LAYERS):
        hooks.append(find(f"layers.{i}").register_forward_pre_hook(dec_pre(i), with_kwargs=True))
        hooks.append(find(f"layers.{i}.per_layer_input_gate").register_forward_hook(lin_hook(i, "gate"), with_kwargs=True))
        hooks.append(find(f"layers.{i}.per_layer_projection").register_forward_hook(lin_hook(i, "proj"), with_kwargs=True))
    n_tok = 0
    for t in TEXTS:
        enc = tok(t, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
        n_tok += enc["input_ids"].shape[1]
        with torch.no_grad():
            model(**enc)
    for h in hooks:
        h.remove()
    print(f"{len(TEXTS)} 段文字、{n_tok} 個 token\n")

    rows = []
    acc_p_all = []
    h_all, pli_all, q1_all, q2_all, q3_all = [], [], [], [], []   # --dump-dir:輸入與各級中間結果
    consts_all = []
    with safe_open(SAFETENSORS_PATH, framework="pt") as f:
        for i in range(NUM_LAYERS):
            cat = lambda k: np.concatenate(store[i][k], axis=0)
            tw = lambda m, n: f.get_tensor(P.format(i) + f"{m}.{n}")
            sc = {"g_in": float(tw("per_layer_input_gate", "input_activation_scale")),
                  "g_out": float(tw("per_layer_input_gate", "output_activation_scale")),
                  "p_in": float(tw("per_layer_projection", "input_activation_scale")),
                  "p_out": float(tw("per_layer_projection", "output_activation_scale"))}
            c = make_consts(tw("per_layer_input_gate", "weight").numpy(), tw("per_layer_input_gate", "weight_scale").float().numpy(),
                            tw("per_layer_projection", "weight").numpy(), tw("per_layer_projection", "weight_scale").float().numpy(), sc)
            consts_all.append(c)
            h, pli, gate_out, proj_out = cat("gate_in"), cat("pli"), cat("gate_out"), cat("proj_out")
            q1_ref = srq_int(h, sc["g_in"])                       # 真實模型的 q1(apply_srq,float32、round-half-even)
            hi, pi = to_wide_inputs(h, pli)
            hw = inject_layer(hi, pi, c, fixed=True, wide=True)     # 本設計:寬 residual -> Q1(M+shift)-> ...
            ideal = inject_layer(hi, pi, c, fixed=False, wide=True)
            # 真實模型的整數值(輸出 = q * s_out,所以除回去)
            real_q2 = np.rint(gate_out / np.float32(sc["g_out"])).astype(np.int64)
            real_q4 = np.rint(proj_out / np.float32(sc["p_out"])).astype(np.int64)
            # 輸出只有 acc_p;為了和真實模型比,把 acc_p 還原並套 output scale 量化(check_q4,僅檢查用)
            row = {"L": i, "q1": diff_stats(hw["q1"], q1_ref), "h_int_max": int(np.max(np.abs(hi))), "gate": diff_stats(hw["q2"], real_q2), "out": diff_stats(check_q4(hw["acc_p"], c), real_q4),
                   "fixed_vs_ideal_q4": diff_stats(hw["acc_p"], ideal["acc_p"]),
                   "acc_g_max": int(np.max(np.abs(hw["acc_g"]))), "acc_p_max": int(np.max(np.abs(hw["acc_p"]))),
                   "lut_max": int(np.max(np.abs(c["lut"]))), "prod_bits": int(np.max(np.abs(hw["prod"]))).bit_length() + 1,
                   "gelu_real_max": float(np.max(np.abs(c["lut"])) / 2.0 ** c["lut_frac"]), "lut_frac": int(c["lut_frac"]), "q3_sat": float(np.mean(np.abs(hw["q3"]) >= 127)),
                   "g_out_x127": float(sc["g_out"] * 127), "pli_sat": float(np.mean(np.abs(pi) >= 32767))}
            rows.append(row)
            acc_p_all.append(hw["acc_p"].astype("<i4"))
            h_all.append(np.asarray(hi).astype("<i4")); pli_all.append(np.asarray(pi).astype("<i2"))
            q1_all.append(hw["q1"].astype(np.int8)); q2_all.append(hw["q2"].astype(np.int8)); q3_all.append(hw["q3"].astype(np.int8))

    print("[硬體整數 golden vs 真實模型](以真實輸出 / s_out 還原成整數比較;exact=逐值相同比例,±1=差一格)")
    print(f"{'L':>2} | {'q1 exact':>9} {'q1 ±1':>6} | {'gate q2 exact':>13} {'±1':>7} {'>1':>7} | {'proj acc_p→q4 exact':>19} {'±1':>7} {'>1':>7} {'max':>4} | "
          f"{'M+shift vs 理想(acc_p exact)':>28} | {'acc_g':>10} {'acc_p':>9} {'LUTmax':>7} {'frac':>4} {'GELU實值max':>10} {'prod位寬':>7} {'q3夾位':>7}")
    for r in rows:
        g, o, fi = r["gate"], r["out"], r["fixed_vs_ideal_q4"]
        print(f"{r['L']:>2} | {r['q1']['exact']:9.4%} {r['q1']['pm1']:6.3%} | {g['exact']:13.4%} {g['pm1']:7.3%} {g['gt1']:7.3%} | {o['exact']:19.4%} {o['pm1']:7.3%} {o['gt1']:7.3%} {o['maxabs']:4d} | "
              f"{fi['exact']:28.5%} | {r['acc_g_max']:10d} {r['acc_p_max']:9d} {r['lut_max']:7d} {r['lut_frac']:4d} {r['gelu_real_max']:10.2f} {r['prod_bits']:7d} {r['q3_sat']:7.2%}")
    print(f"\n全層:LUT 最大 {max(r['lut_max'] for r in rows)}(INT16 上限 32767;已每層自動選 frac);acc_g 最大 {max(r['acc_g_max'] for r in rows)}、"
          f"acc_p 最大 {max(r['acc_p_max'] for r in rows)}(INT32 上限 {2**31-1});實測需要 gate {bits_needed(max(r['acc_g_max'] for r in rows))} bit、projection {bits_needed(max(r['acc_p_max'] for r in rows))} bit"
          f"(只是抽樣;設計位寬 gate {ACC_BITS_GATE}、projection {ACC_BITS_PROJ} 是理論上限,已逐層檢查未溢位);pli 飽和比例最大 {max(r['pli_sat'] for r in rows):.2e};"
          f"\nresidual 寬 tap:實測最大 {max(r['h_int_max'] for r in rows)}(2^-7 定點,需 {bits_needed(max(r['h_int_max'] for r in rows))} bit;設計 RES_BITS={RES_BITS},已檢查未溢位)")
    with open("ple_inject_golden_report.json", "w") as fo:
        json.dump(rows, fo, indent=1)

    if args.dump_dir:
        d = args.dump_dir; os.makedirs(d, exist_ok=True)
        acc = np.stack(acc_p_all)                                   # [35][S][1536]
        acc.tofile(os.path.join(d, "inject_acc_p_int32.bin"))
        back = np.fromfile(os.path.join(d, "inject_acc_p_int32.bin"), dtype="<i4").reshape(acc.shape)
        assert np.array_equal(back, acc)
        json.dump({"file": "inject_acc_p_int32.bin", "dtype": "int32 little-endian", "shape": ["layer(35)", "token(S)", "dim(1536)"],
                   "S": int(acc.shape[1]), "F_RES": F_RES, "note": "acc_p = projection 的 INT32 累加器;還原 real = acc_p * proj_weight_scale[l,n] * proj_in_scale[l]"},
                  open(os.path.join(d, "inject_acc_p_manifest.json"), "w"), indent=1, ensure_ascii=False)
        print(f"\n已輸出 acc_p 到 {d}/(int32 [35][S={acc.shape[1]}][1536],小端)")
        # 輸入(testbench 用)與各級中間結果(逐級除錯用);形狀皆 [layer 35][token S][dim],小端,無 header
        extra = {"inject_h_int32.bin": (np.stack(h_all), "<i4", "residual 寬 tap,F=7、RES_BITS=26 位有號的整數(Q1 的輸入)"),
                 "inject_pli_int16.bin": (np.stack(pli_all), "<i2", "per_layer_inputs,INT16 @2^-10(MUL 的輸入)"),
                 "inject_q1_int8.bin": (np.stack(q1_all), "i1", "Q1 輸出 INT8 @s_in_gate(gate MAC 的輸入)"),
                 "inject_q2_int8.bin": (np.stack(q2_all), "i1", "Q2 輸出 INT8 @s_out_gate(LUT 索引為 q2+128)"),
                 "inject_q3_int8.bin": (np.stack(q3_all), "i1", "Q3 輸出 INT8 @s_in_proj(projection MAC 的輸入)")}
        man = {"S": int(acc.shape[1]), "F_RES": F_RES, "layout": "[layer(35)][token(S)][dim],little-endian,無 header,token 順序與 inject_acc_p_int32.bin 相同", "files": {}}
        for fn, (arr, dt, note) in extra.items():
            arr = arr.astype(dt); arr.tofile(os.path.join(d, fn))
            assert np.array_equal(np.fromfile(os.path.join(d, fn), dtype=dt).reshape(arr.shape), arr)
            man["files"][fn] = {"dtype": dt, "shape": list(arr.shape), "note": note}
        json.dump(man, open(os.path.join(d, "inject_testvec_manifest.json"), "w"), indent=1, ensure_ascii=False)
        print(f"已輸出 testbench 輸入與中間結果到 {d}/:" + "、".join(extra))
    if args.export_dir:
        d = args.export_dir; os.makedirs(d, exist_ok=True)
        st = lambda k, dt: np.stack([np.asarray(c[k]).reshape(-1) for c in consts_all]).astype(dt)
        st("Mg", "<i4").tofile(os.path.join(d, "gate_M_i32.bin")); st("shg", "<i1").tofile(os.path.join(d, "gate_shift_i8.bin"))
        st("lut_frac", "<i1").tofile(os.path.join(d, "gelu_lut_frac_i8.bin"))   # 僅供參考;其效果已含在 mul 的 M+shift 裡
        st("Mres", "<i4").tofile(os.path.join(d, "res_M_i32.bin")); st("shres", "<i1").tofile(os.path.join(d, "res_shift_i8.bin"))
        st("Mmul", "<i4").tofile(os.path.join(d, "mul_M_i32.bin")); st("shmul", "<i1").tofile(os.path.join(d, "mul_shift_i8.bin"))
        st("lut", "<i2").tofile(os.path.join(d, "gelu_lut_i16.bin"))
        print(f"\n已輸出常數表到 {d}/(res/gate/mul 的 M int32、shift int8,GELU LUT int16 [35][256],皆小端;projection 不需要 M+shift)")


if __name__ == "__main__":
    ap0 = argparse.ArgumentParser(add_help=False); ap0.add_argument("--selftest", action="store_true")
    a0, _ = ap0.parse_known_args()
    selftest() if a0.selftest else main()
