# MLP 前後的 RMSNorm → MLP（gate_proj / up_proj / down_proj）確認清單

（2026-11-11，隨 `mlp_norm_20261111` 包更新。細節見 `pre_feedforward_layernorm_interface.md`、`post_feedforward_layernorm_interface.md`。）

| # | 項目 | 狀態 |
|---|---|---|
| a | **scale 來源一致**：pre_ffn 輸出 INT8 code，實數 = code × `mlp.gate_proj.input_activation_scale[layer]`（checkpoint 值；與 `up_proj` 在 35 層 bit-identical）。MLP 端反量化用同一份 checkpoint 值。 | ✅ 已確認 |
| b | **pre_ffn → gate/up**：輸入 acc1（INT26 @ F=7）由我們的 `residual_addA(has_mlp=0)` 提供，你不用處理。輸出 INT8 code，範圍 **[−128, 127]**（−128 會出現），gate/up **直接當 INT8 輸入使用，不要再量化**。請確認 gate/up 接受 −128（沒有像 Attention 那樣固定成 ±127）。 | ⬜ 請確認 −128 |
| c | **down_proj → post_ffn**：請交 **INT32 MAC 原始整數** `mac[c] = Σ_k x_int8[k] × W_int[c][k]`（k 到 D_in = 6,144），不含 bias、s_in、weight_scale、output scale，不做任何 requantize；down_proj 輸出的 INT8 SRQ 由 RMSNorm 的 Step0 做，你那邊不要做。`x_int8` 必須是 `clamp(round_half_even(x / s_in), −128, 127)`，s_in = `mlp.down_proj.input_activation_scale[layer]`。post_ffn 輸出 `delta24_t` @ F=7 直接交給我們的 `residual_addA(has_mlp=1)`，不飽和、不縮放。請確認 `MLP.cpp` 的 down_proj 能輸出這個 MAC（不是已 requantize 的 INT16 `y_q`）。 | ⬜ 請確認 |
