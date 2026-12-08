# =====================================================================
# run_hls.tcl — G1 per_layer_projection_norm（同學的模組）單獨 csim → csynth → cosim
# =====================================================================
# G1 原始檔與 testbench 原封不動，直接引用 ../rmsnorm/G1_package/。
# 執行：C:\Xilinx\Vitis_HLS\2022.1\bin\vitis_hls.bat -f run_hls.tcl
#   PLE_STEPS 預設 "csim csynth cosim"
# 測資：G1_package/tb_data/g1_vectors.bin（22 個 token），通過條件見 tb_g1.cpp（max|d| <= 2^-12 等）
# 產出：g1_cosim/prj_g1/sol/{csim,syn,sim}/report/
# =====================================================================
proc env_or {name default} {
    if {[info exists ::env($name)] && $::env($name) ne ""} { return $::env($name) }
    return $default
}
set HERE  [file dirname [file normalize [info script]]]
set G1    [file normalize $HERE/../rmsnorm/G1_package]
set VEC   $G1/tb_data/g1_vectors.bin
set STEPS [env_or PLE_STEPS "csim csynth cosim"]
puts "=== G1: steps=\[$STEPS\] src=$G1 ==="

cd $HERE
open_project -reset prj_g1
set_top per_layer_projection_norm_hls
add_files     $G1/per_layer_projection_norm_hls.cpp -cflags "-I$G1"
add_files -tb $G1/tb_g1.cpp                         -cflags "-I$G1"
open_solution -reset sol -flow_target vitis
set_part xcu280-fsvh2892-2L-e
create_clock -period 5 -name default

if {[lsearch -exact $STEPS csim] >= 0}   { csim_design -argv "$VEC" }
if {[lsearch -exact $STEPS csynth] >= 0} { csynth_design }
if {[lsearch -exact $STEPS cosim] >= 0} {
    if {[lsearch -exact $STEPS csynth] < 0} { puts "ERROR: cosim needs csynth in the same run"; exit 1 }
    cosim_design -argv "$VEC" -trace_level none
}
exit
