#!/usr/bin/env bash
# 前段 C-sim：在 proj_hls/ 下執行 ./run_csim.sh [NPC ...]
# 碼輸入固定 int8（D4）。預設測 NPC=32（實際用的）與 16、8（確認 NPC 參數化正確，D7）。
# Vitis HLS include 可用 XILINX_HLS_INC 覆寫
set -e
cd "$(dirname "$0")"
# Git Bash 下 msys64 的 g++ 需要自己的 bin 在 PATH，否則會無訊息地失敗
[ -d /c/msys64/ucrt64/bin ] && export PATH=/c/msys64/ucrt64/bin:$PATH
INC="${XILINX_HLS_INC:-C:/Xilinx/Vitis_HLS/2022.1/include}"
NPCS="${*:-32 16 8}"
for n in $NPCS; do
    g++ -std=c++14 -O2 -DPROJ_NPC=$n -I. -I"$INC" tb_ple_proj.cpp ple_proj.cpp -o tb_ple_proj_npc$n
    ./tb_ple_proj_npc$n ..
done
