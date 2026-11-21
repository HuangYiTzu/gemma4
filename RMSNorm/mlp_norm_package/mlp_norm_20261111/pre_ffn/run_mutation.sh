#!/usr/bin/env bash
# 任務 K 步驟 C7：pre_feedforward_layernorm（方案 Q）突變測試（以 hls/input_ln/run_mutation.sh 為範本）。每個突變版本對正式 golden 向量（tb_data/pfn_vectors.bin、
# tb_data/pfn_requant_unit.bin）跑 C-sim，必須出現 mismatch（= 被抓到）。
# 用法：./run_mutation.sh [Vitis_HLS include 目錄]
cd "$(dirname "$0")"
INC=${1:-/c/Xilinx/Vitis_HLS/2022.1/include}
mkdir -p build_mut
run() {  # name [srcdir] -- extra flags...
  local name=$1 src=$2; shift 2
  g++ -std=c++14 -O1 "$@" -I"$src" -I../common -I"$INC" "$src/tb_pre_ffn.cpp" "$src/pre_feedforward_layernorm_hls.cpp" \
      -o "build_mut/$name.exe" 2>/dev/null || { echo "| $name | 編譯失敗 | |"; return; }
  local out bad ub verdict
  out=$(./build_mut/$name.exe)
  bad=$(echo "$out" | grep '^\[pre_ffn\]' | sed -E 's/.*elements: ([0-9]+) mismatch.*/\1/')
  ub=$(echo "$out" | grep '^\[requant\]' | tail -1 | sed -E 's/.*: ([0-9]+) mismatch/\1/')
  if [ "$name" = baseline ]; then
    [ "$bad" = 0 ] && [ "$ub" = 0 ] && verdict="正確（0 mismatch）" || verdict="**基準失敗**"
  elif [ "$bad" != 0 ] || [ "$ub" != 0 ]; then verdict=抓到; else verdict="**沒抓到**"; fi
  echo "| $name | 向量 $bad mismatch；requant 單元 $ub mismatch | $verdict |"
}
# 表突變：kernel 以 #include "..." 先找自己所在目錄，所以把原始碼複製到突變表目錄再編譯
for m in c_frac_minus4 sin_wrong_layer gamma_wrong_layer; do
  d=build_mut/tab_$m; mkdir -p $d
  python generate_pre_ffn_tables.py --mutate $m -o $d/rmsnorm_pre_ffn_table.h > /dev/null
  cp rmsnorm_pre_ffn_kernel.h pre_feedforward_layernorm_hls.cpp tb_pre_ffn.cpp $d/
done
echo "| 突變 | C-sim 結果（對正式 golden 向量） | 判定 |"
echo "|---|---|---|"
run baseline .
run half_up  . -DPFN_MUT_HALF_UP
run no_clamp . -DPFN_MUT_NO_CLAMP
run lo127    . -DPFN_MUT_LO127
run no_eps   . -DPFN_MUT_NO_EPS
for m in c_frac_minus4 sin_wrong_layer gamma_wrong_layer; do run $m build_mut/tab_$m; done
