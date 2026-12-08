#!/usr/bin/env bash
# stage2_ple_branch 的 C-sim(g++,不需要 vitis_hls 執行;只需要 Vitis HLS 的 include 目錄裡的 ap_int.h / ap_fixed.h)
# 用法(在 stage2_ple_branch/ 下):
#   XILINX_HLS_INC=/tools/Xilinx/Vitis_HLS/2023.2/include bash tb/run_csim.sh
# 兩個測試:
#   tb_ple_branch  :#8 → addB 串接(真實 acc_p / acc2,35 層 × 4 token)
#   tb_addA_hasmlp :addA(has_mlp=0 / 1)+ addB(RAND 140、BOUND 245、REAL 70 筆)
set -e
cd "$(dirname "$0")/.."
INC="${XILINX_HLS_INC:-${XILINX_HLS:+$XILINX_HLS/include}}"
[ -n "$INC" ] && [ -f "$INC/ap_int.h" ] || { echo "找不到 ap_int.h:設 XILINX_HLS_INC=<Vitis_HLS>/include(或先 source settings64.sh)"; exit 1; }
CXX="${CXX:-g++}"
F="-std=c++14 -O1 -Isrc/common -Isrc/rmsnorm -Isrc/residual -I$INC"
mkdir -p build
$CXX $F -o build/tb_ple_branch tb/tb_ple_branch.cpp \
    src/rmsnorm/post_per_layer_input_norm_hls.cpp src/residual/residual_addB_hls.cpp
$CXX $F -o build/tb_addA_hasmlp tb/tb_addA_hasmlp.cpp \
    src/residual/residual_addA_hls.cpp src/residual/residual_addB_hls.cpp
echo "=== tb_ple_branch ===";  ./build/tb_ple_branch data/ple_branch_vectors.bin
echo "=== tb_addA_hasmlp ==="; ./build/tb_addA_hasmlp data/addA_hasmlp_vectors_subset.bin
