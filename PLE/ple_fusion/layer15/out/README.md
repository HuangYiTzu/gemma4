# 第 15 層串接測試：PLE inject 的 golden（庭慈 → RMSNorm，2026-12-08）

接續 `handoff_tingci_layer15_20261207.zip`（SHA256 838c00bf…，57 個檔 SHA256 全部核對通過）。

| 檔案 | 內容 |
|---|---|
| `acc_p_tokNN.bin` | int32 × 1536，`ple_inject_hls`（layer 15）的 `acc_p` 期望值 = #8 的 `per_layer_proj_mac_out` |
| `pli_tokNN.bin` | int16 × 8960（[35][256] @2^-10），PLE 融合模組輸出；kernel 讀 `pli[15*256 + k]` |
| `pli_l15_tokNN.bin` | int16 × 256，上面那個的第 15 層 |

tokNN = tok00 / tok07 / tok15 / tok29（token id 2 / 109 / 1031 / 32469），全部 little-endian、無檔頭。

怎麼算的：
- pli 只依賴 token id。碼、tok_scale 由 embedding 解出（先用之前 Colab 從 safetensors 匯出的 124 個 token 驗證：碼、tok_scale 0 個不同）。
- pli = 前段 → G1 → 後段的 C-sim（和 hw_emu / 上板 out_b 逐位元相同的那條 C 路徑），不是浮點模型的 pli。前段 acc 與 Python golden 逐值相同；對 float32 替身 RMSNorm ≤ 1 LSB。
- acc_p = `ple_inject_golden.inject_layer(fixed=True, wide=True)`，h = 你給的 `acc2.bin`，pli = 上面第 15 層。這份 golden 的 selftest（35 層 × 124 token 對 `inject_acc_p_int32.bin`）0 個不同，也和之前上板的 acc_p 逐值相同。

| token | h 範圍 | pli(l15) 範圍 | acc_p 範圍 |
|---|---|---|---|
| tok00 | [-2502, 3863] | [-2867, 6604] | [-4776, 5193] |
| tok07 | [-3799, 5098] | [-12454, 6695] | [-10261, 9012] |
| tok15 | [-4808, 4121] | [-12991, 7755] | [-14047, 11675] |
| tok29 | [-4193, 5091] | [-8299, 6239] | [-5365, 5170] |

上板時：pli 由板上 PLE 三段算出（Host 不寫 pli），應該和 `pli_tokNN.bin` 逐位元相同。
