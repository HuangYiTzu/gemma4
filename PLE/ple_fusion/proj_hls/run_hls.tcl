# =====================================================================
# run_hls.tcl — 前段 ple_proj：csim → csynth → cosim，同一個 Vitis HLS project
# =====================================================================
# 執行（在任何資料夾都可以，路徑以本檔位置為準）：
#   C:\Xilinx\Vitis_HLS\2022.1\bin\vitis_hls.bat -f run_hls.tcl
#
# 用環境變數選擇（PowerShell：$env:PLE_STEPS="csim csynth"；Git Bash：PLE_STEPS="csim csynth" ...）
#   PLE_STEPS       要跑的步驟，預設 "csim csynth cosim"
#   PLE_NPC         HBM PC 數（D7，可調）：32（預設）、16、8、4、2、1 → -DPROJ_NPC=N
#   PLE_COSIM_MODE  cosim 時 testbench 的模式：quick（預設，只跑 5 個邊界 token）或 full（13 項）
#   PLE_TOP         full（預設，ple_proj_top）或 engine（ple_proj_engine_top：只有一個 engine，
#                   只能 csynth / syn，幾分鐘就能看單一 engine 的資源；project 為 prj_ple_proj_engine_<mux>）
#   PLE_MUX         ones（預設，新的 bit 運算 MUX）或 switch（舊寫法，-DPLE_MUX_SWITCH，只為比較資源）
#   PLE_STEPS 另可加 syn：export_design -flow syn（Vivado 合成，得到實際 LUT/FF，需先 csynth）
#
# 碼輸入固定 int8（D4）。
# 產出：proj_hls/prj_ple_proj_npc<N>/sol/
#   csim/report/ple_proj_top_csim.log
#   syn/report/ple_proj_top_csynth.rpt
#   sim/report/ple_proj_top_cosim.rpt
# 注意：完整路徑不能有空格；每次執行會 -reset 該 project。
# =====================================================================

proc env_or {name default} {
    if {[info exists ::env($name)] && $::env($name) ne ""} { return $::env($name) }
    return $default
}

set HERE  [file dirname [file normalize [info script]]]
set DATA  [file normalize $HERE/..]
set STEPS [env_or PLE_STEPS "csim csynth cosim"]
set NPC   [env_or PLE_NPC "32"]
set COSIM_MODE [env_or PLE_COSIM_MODE "quick"]
set TOP   [env_or PLE_TOP "full"]
set MUX   [env_or PLE_MUX "ones"]
if {$MUX eq "switch"} {
    set DEFS_MUX "-DPLE_MUX_SWITCH"
} elseif {$MUX eq "ones"} {
    set DEFS_MUX ""
} else {
    puts "ERROR: PLE_MUX must be ones or switch (got '$MUX')"
    exit 1
}

if {[lsearch -exact {1 2 4 8 16 32} $NPC] < 0} {
    puts "ERROR: PLE_NPC must be 1/2/4/8/16/32 (got '$NPC')"
    exit 1
}
set DEFS "-DPROJ_NPC=$NPC $DEFS_MUX"
puts "=== ple_proj: mux=$MUX steps=\[$STEPS\] npc=$NPC cosim_mode=$COSIM_MODE top=$TOP ==="
puts "=== data dir: $DATA ==="

cd $HERE
if {$TOP eq "engine"} {
    if {[lsearch -exact $STEPS csim] >= 0 || [lsearch -exact $STEPS cosim] >= 0} {
        puts "ERROR: PLE_TOP=engine only supports csynth / syn"
        exit 1
    }
    open_project -reset prj_ple_proj_engine_${MUX}_npc$NPC
    set_top ple_proj_engine_top
} elseif {$TOP eq "full"} {
    if {$MUX eq "ones"} {
        open_project -reset prj_ple_proj_npc$NPC
    } else {
        open_project -reset prj_ple_proj_npc${NPC}_$MUX
    }
    set_top ple_proj_top
} else {
    puts "ERROR: PLE_TOP must be full or engine (got '$TOP')"
    exit 1
}
add_files      $HERE/ple_proj.cpp     -cflags "-I$HERE $DEFS"
add_files -tb  $HERE/tb_ple_proj.cpp  -cflags "-I$HERE $DEFS"
open_solution -reset sol -flow_target vitis
set_part xcu280-fsvh2892-2L-e
create_clock -period 5 -name default

if {[lsearch -exact $STEPS csim] >= 0} {
    csim_design -argv "$DATA full"
}
if {[lsearch -exact $STEPS csynth] >= 0} {
    csynth_design
}
if {[lsearch -exact $STEPS syn] >= 0} {
    if {[lsearch -exact $STEPS csynth] < 0} {
        puts "ERROR: syn needs csynth in the same run (project is reset every run)"
        exit 1
    }
    export_design -flow syn -rtl verilog
}
if {[lsearch -exact $STEPS cosim] >= 0} {
    if {[lsearch -exact $STEPS csynth] < 0} {
        puts "ERROR: cosim needs csynth in the same run (project is reset every run)"
        exit 1
    }
    cosim_design -argv "$DATA $COSIM_MODE" -trace_level none
}
exit
