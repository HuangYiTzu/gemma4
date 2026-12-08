#!/usr/bin/env bash
# G1 C-sim：在 G1_package/ 下執行 ./run_csim.sh
# Vitis HLS include 路徑可用環境變數 XILINX_HLS_INC 覆寫
set -e
cd "$(dirname "$0")"
INC="${XILINX_HLS_INC:-C:/Xilinx/Vitis_HLS/2022.1/include}"
g++ -std=c++14 -O1 -I. -I"$INC" tb_g1.cpp per_layer_projection_norm_hls.cpp -o tb_g1
./tb_g1 tb_data/g1_vectors.bin
