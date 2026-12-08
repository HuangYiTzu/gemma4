# =====================================================================
# run_hls.tcl — 後段 ple_add：csim → csynth → cosim，同一個 Vitis HLS project
# =====================================================================
# 執行：C:\Xilinx\Vitis_HLS\2022.1\bin\vitis_hls.bat -f run_hls.tcl
# 先跑 chain/gen_chain_vectors.py 產生 ple_fusion/chain_data/。
#   PLE_STEPS  預設 "csim csynth cosim"；另可加 syn（export_design -flow syn，Vivado 合成）
# 產出：add_hls/prj_ple_add/sol/{csim,syn,sim}/report/
# 後段很小，cosim 跑完整測資（[1][2][3]，共 7 次呼叫）即可。
# =====================================================================
proc env_or {name default} {
    if {[info exists ::env($name)] && $::env($name) ne ""} { return $::env($name) }
    return $default
}
set HERE  [file dirname [file normalize [info script]]]
set DATA  [file normalize $HERE/../chain_data]
set STEPS [env_or PLE_STEPS "csim csynth cosim"]
puts "=== ple_add: steps=\[$STEPS\] data=$DATA ==="

cd $HERE
open_project -reset prj_ple_add
set_top ple_add_top
add_files     $HERE/ple_add.cpp     -cflags "-I$HERE"
add_files -tb $HERE/tb_ple_add.cpp  -cflags "-I$HERE"
open_solution -reset sol -flow_target vitis
set_part xcu280-fsvh2892-2L-e
create_clock -period 5 -name default

if {[lsearch -exact $STEPS csim] >= 0}   { csim_design -argv "$DATA" }
if {[lsearch -exact $STEPS csynth] >= 0} { csynth_design }
if {[lsearch -exact $STEPS syn] >= 0} {
    if {[lsearch -exact $STEPS csynth] < 0} { puts "ERROR: syn needs csynth in the same run"; exit 1 }
    export_design -flow syn -rtl verilog
}
if {[lsearch -exact $STEPS cosim] >= 0} {
    if {[lsearch -exact $STEPS csynth] < 0} { puts "ERROR: cosim needs csynth in the same run"; exit 1 }
    cosim_design -argv "$DATA" -trace_level none
}
exit
