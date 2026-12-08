# G1 per_layer_projection_norm csynth（在 G1_package/csynth 下執行：vitis_hls -f run_csynth.tcl）
set G1 [file normalize ..]
open_project -reset prj_g1
set_top per_layer_projection_norm_hls
add_files $G1/per_layer_projection_norm_hls.cpp -cflags "-I$G1"
open_solution -reset sol -flow_target vitis
set_part xcu280-fsvh2892-2L-e
create_clock -period 5 -name default
csynth_design
exit
