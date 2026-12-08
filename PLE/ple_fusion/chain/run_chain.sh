#!/usr/bin/env bash
# 串接 C-sim（g++ 快速檢查）：在 chain/ 下執行 ./run_chain.sh
# 1) 產生 golden 測資（chain_data/）2) 後段單元測試 3) 前段 → G1 → 後段 串接（int8 碼；NPC=32 與 16）
set -e
cd "$(dirname "$0")"
[ -d /c/msys64/ucrt64/bin ] && export PATH=/c/msys64/ucrt64/bin:$PATH
INC="${XILINX_HLS_INC:-C:/Xilinx/Vitis_HLS/2022.1/include}"
G1=../rmsnorm/G1_package

PYTHONUTF8=1 python gen_chain_vectors.py

g++ -std=c++14 -O2 -I../add_hls -I"$INC" ../add_hls/tb_ple_add.cpp ../add_hls/ple_add.cpp -o tb_ple_add
./tb_ple_add ../chain_data

SRCS="tb_chain.cpp ../proj_hls/ple_proj.cpp $G1/per_layer_projection_norm_hls.cpp ../add_hls/ple_add.cpp"
FLAGS="-std=c++14 -O2 -w -I../proj_hls -I$G1 -I../add_hls -I$INC"
for n in 32 16; do
    g++ $FLAGS -DPROJ_NPC=$n $SRCS -o tb_chain_npc$n
    ./tb_chain_npc$n ..
done
