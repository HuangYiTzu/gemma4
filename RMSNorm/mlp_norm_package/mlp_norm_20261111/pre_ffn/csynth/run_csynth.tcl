# pre_feedforward_layernorm（方案 Q）csynth（在 hls/pre_ffn/csynth 下執行：vitis_hls -f run_csynth.tcl）
set PFN    [file normalize ..]
set COMMON [file normalize ../../common]
open_project -reset prj_pre_feedforward_layernorm_hls
set_top pre_feedforward_layernorm_hls
add_files $PFN/pre_feedforward_layernorm_hls.cpp -cflags "-I$PFN -I$COMMON"
open_solution -reset sol -flow_target vitis
set_part xcu280-fsvh2892-2L-e
create_clock -period 5 -name default
csynth_design
exit
