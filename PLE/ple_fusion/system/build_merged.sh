#!/usr/bin/env bash
# =====================================================================
# build_merged.sh — MLP（含 pre/post_ffn，MLP 同學 sx32 版）+ PLE + 注入 + 第二包 合成一個 xclbin（只做 hw）
# =====================================================================
# 用法：bash build_merged.sh [cfg|all]
#   cfg = 只產生設定檔並檢查（不跑 v++，幾秒鐘），先用這個看 connectivity 對不對
#   all = 產生設定檔 → v++ -c MLP 6 個 kernel → v++ -c addA（64-bit）→ v++ -l（很久，請用 setsid nohup 背景跑）
#
# 環境變數：
#   MLP_DIR   MLP 同學的程式資料夾（解開 gemma4_mlp_rmsnorm_u280_sx32_20261206_code.zip 的那層）
#             預設 ../../mlp_sx32_20261206/gemma4_mlp_rmsnorm_u280_sx32_20261206_code
#             ※ 不會修改這個資料夾裡的 cfg；路徑改寫後的 cfg 放在 $OUT/cfg/。
#               （mlp_blackbox.tcl 執行時會在它自己的資料夾寫 mlp_dsp_mac.json，這是 MLP 原本的流程）
#   PLE_XO    沿用已上板驗證過的 PLE / 注入 / #8 / addB 的 .xo（預設 build_hw_npc2_ddr_inj_br_plr_v2）
#   BR_SRC    addA 原始碼（預設 ../../handoff_tingci/stage2_ple_branch_v2，同學的原始檔，不改）
#   ADDA_W64  1（預設）= addA 重新 v++ -c，m_axi 限制 64 bit（和 MLP 的 pre/post_ffn 同做法，
#             因為 addA_1 在 SLR1 要跨到 SLR0 的 PLRAM[0]/[1]，512 bit 約多 1,200 條 SLL；只改編譯設定，不改原始碼）
#             0 = 直接用 PLE_XO 裡的 residual_addA.xo
#   W64_MORE  1（預設）= ple_add_top、residual_addB、#8 也用同一個 pre_tcl 重新 v++ -c（m_axi 64 bit）
#             （2026-12-07 v3 時序失敗：SLR1↔SLR2 跨線最右幾欄 143~209%，DDR[1] 控制器 -0.737 ns、
#              PCIe 時脈 -0.285 ns。這三個 kernel 在 SLR2、5 個 512 bit port 跨到 SLR1。
#              RMSNorm 同學同意 addB / #8 只加編譯選項、不改原始碼；proj 的權重是 ap_uint<512>，不收窄）
#             0 = 沿用 PLE_XO 裡的 .xo（v3 的做法）
#   TAG       輸出資料夾加 _<TAG>（不覆蓋舊的）
#   OUR_SLR   我們 8 個 CU 放哪個 SLR（預設 SLR2）
#   INNER_MEM PLE 內部三段之間的 buffer（預設 PLRAM[4]，SLR2）
#   HOST_MEM  只跟 Host 交換的 port（預設 PLRAM[3]，SLR1）
#   INJ_SLR   注入 kernel 放哪個 SLR（預設 SLR2，v8；v7 以前預設 SLR1：權重 port 接 DDR[1]，DDR[1] 在 SLR1）
#   PROJ_SLR  PLE 前段 ple_proj_top_1 放哪個 SLR（預設 SLR1，v8；v7 以前 = OUR_SLR）
#             （2026-12-10 v5 診斷：挖掉 X4Y5/X4Y6 後，DDR[1] 旁的空位被注入補上（X4Y5 注入 10.7k cells）。
#              v8 試 INJ_SLR=SLR2 PROJ_SLR=SLR1 對調：SLR2 BRAM36 529-45+70 ≈ 554/600，SLR1 ≈ 478/576）
#              v8（2026-12-12）時序全過、上板全 PASS（MLP 99/99）→ 改成預設；實際 BRAM36 使用者區域 SLR1 377/576、SLR2 522/600
#   K2K_MEM   kernel 之間共用的小 buffer（out_b、acc2_b、accp_b、ple_b，共約 36 KB）放哪裡
#             預設 PLRAM[5]（SLR2，v4 沒用到）；DDR[1] = v4 以前的做法
#             （2026-12-08 v4：DDR[1] 控制器 mmcm_clkout0 -0.334 ns、4,141 個點，含 DDR[1] 互連 905 個；
#              MLP 同學建議 DDR[1] master 從 12 個減到 2~4 個 → 只留權重：proj w0/w1 + 注入 gmem_w0/w1 = 4 個）
#   ENG2_CUT  從 MLP 的 pb_mlp_engine_2 挖掉的 clock region（預設 "X4Y5 X4Y6"，DDR[1] 接腳 bank 68~70 旁邊；
#             MLP 同學建議只挖這兩格，engine_2 DSP 71% → 78%）。空字串 = 不挖、直接用 MLP 的 mover_pblocks.tcl
#             ※ X4 欄不能整欄挖（2026-12-10 v6）：SLR1 Y5~Y7 的 BUFGCE 都在 X4 欄，engine_2 有 opt 插的 BUFGCE，
#               pblock 至少要留一個 X4 的 CLOCKREGION，否則 place 前 DRC HDPR-18；只加回 BUFGCE site range 不算數
#             做法：產生 $OUT/cfg/merged_pre_place.tcl，先 source MLP 原本的 mover_pblocks.tcl（不改它），
#             再 resize_pblock 把這幾格拿掉；找不到 pblock 或那幾格不在 pblock 裡就 error（place 前就停，不白跑）
#   ※ 2026-12-06 第一次（全放 SLR1、PLRAM[2]/[3]）在 place 前 DRC 失敗：SLR1 需要 793 個 RAMB36、只有 576 個
#     （SLR1 有 MLP 的 pre/post_ffn 161、engine_2 16、DDR[1] 控制器與互連、PLRAM，加上我們 322）
#     → 第二次：我們全部搬到 SLR2、PLRAM 用 [4]/[5]：SLR2 需要 623、只有 600（SLR1 過了）
#     → 第三次（預設）：注入（70）回 SLR1、HOST_MEM 用 SLR1 的 PLRAM[3]（PLRAM 是 BRAM 做的，128 KB 約 32 個）
#       推算上限：SLR1 ≤ 約 509 / 576、SLR2 ≤ 約 521 / 600
# 需要先：source /tools/Xilinx/Vitis/2023.2/settings64.sh
# 輸出：build_hw_merged_mlp[_TAG]/merged.xclbin；已經有 merged.xclbin 時拒絕執行（不覆蓋）
#
# 記憶體 / CU 配置（2026-12-06 規劃）：
#   MLP：照 mlp_link.cfg 不動（HBM[0..31]、PLRAM[0]/[1]、slr、stream、pblock、vivado 設定）
#   PLE：DDR[1] 權重與共用 buffer 照 PLR 版；內部 buffer → INNER_MEM、host port → HOST_MEM（預設 PLRAM[4]/[5]）
#   addA 開兩個 CU（RMSNorm 同學同意）：
#     residual_addA_1（has_mlp=0）：tap_out = acc1 → PLRAM[0]（= pre_ffn.acc1_in 同一塊 buffer）
#     residual_addA_2（has_mlp=1）：tap_out = acc2 → DDR[1]（= 注入.h = addB.acc2）
#     兩個 CU 的 r_in / attn → HOST_MEM；mlp → PLRAM[1]（直接讀 post_ffn 的 delta24）
#   DDR[1] master：K2K_MEM=PLRAM[5]（預設，v5 起）時只有 proj w0/w1 + 注入 gmem_w0/gmem_w1 = 4 個
#     （v4 以前：PLE 前段 2 + 後段 out 1 + 注入 5 + addA_2.tap_out 1 + addB 2 + #8 1 = 12）
#   我們的 8 個 CU 預設全部 slr=SLR2、PLRAM 用 [4]/[5]（見上面 OUR_SLR 說明）
# =====================================================================
set -e
cd "$(dirname "$0")"
STAGE="${1:-cfg}"
case "$STAGE" in cfg|all) ;; *) echo "用法：bash build_merged.sh [cfg|all]"; exit 1;; esac
PLATFORM="${PLATFORM:-xilinx_u280_gen3x16_xdma_1_202211_1}"
MLP_DIR="${MLP_DIR:-../../mlp_sx32_20261206/gemma4_mlp_rmsnorm_u280_sx32_20261206_code}"
PLE_XO="${PLE_XO:-build_hw_npc2_ddr_inj_br_plr_v2}"
BR_SRC="${BR_SRC:-../../handoff_tingci/stage2_ple_branch_v2}"
ADDA_W64="${ADDA_W64:-1}"
OUR_SLR="${OUR_SLR:-SLR2}"
INNER_MEM="${INNER_MEM:-PLRAM[4]}"
HOST_MEM="${HOST_MEM:-PLRAM[3]}"
INJ_SLR="${INJ_SLR:-SLR2}"
PROJ_SLR="${PROJ_SLR:-SLR1}"
W64_MORE="${W64_MORE:-1}"
ADD_SRC="${ADD_SRC:-../add_hls}"
K2K_MEM="${K2K_MEM:-PLRAM[5]}"
ENG2_CUT="${ENG2_CUT-X4Y5 X4Y6}"
for c in $ENG2_CUT; do
    echo "$c" | grep -qE '^X[0-9]+Y[0-9]+$' || { echo "ENG2_CUT 的格式要像 \"X4Y5 X4Y6\"（收到 $c）"; exit 1; }
done
case "$ADDA_W64" in 0|1) ;; *) echo "ADDA_W64 只能是 0 或 1"; exit 1;; esac
case "$W64_MORE" in 0|1) ;; *) echo "W64_MORE 只能是 0 或 1"; exit 1;; esac
OUT="build_hw_merged_mlp"
[ -n "${TAG:-}" ] && OUT="${OUT}_${TAG}"

# ---- 檢查輸入檔 ----
[ -d "$MLP_DIR" ] || { echo "ERROR: 找不到 MLP_DIR=$MLP_DIR（用 MLP_DIR= 指定）"; exit 1; }
MLP_ABS="$(cd "$MLP_DIR" && pwd)"
for f in mlp_ctrl.cpp mlp_mover.cpp mlp_engine.cpp mlp_collect.cpp pre_feedforward_layernorm_hls.cpp \
         post_feedforward_layernorm_hls.cpp mlp_link.cfg mlp_engine_compile.cfg rmsnorm_compile.cfg \
         mlp_blackbox.tcl rmsnorm_hls_pre.tcl mover_pblocks.tcl mlp_replicate.tcl mlp_dsp_mac.v mlp_dsp_mac.cpp; do
    [ -f "$MLP_ABS/$f" ] || { echo "ERROR: MLP 資料夾缺 $f"; exit 1; }
done
grep -q "ap_int<32>" "$MLP_ABS/post_feedforward_layernorm_hls.cpp" \
    || { echo "ERROR: $MLP_ABS/post_feedforward_layernorm_hls.cpp 不是 sx32 版（y_out 不是 ap_int<32>）"; exit 1; }
PLE_XOS="ple_proj_top.xo g1.xo ple_add_top.xo ple_inject_hls.xo post_ple_norm.xo residual_addB.xo"
[ "$ADDA_W64" = 0 ] && PLE_XOS="$PLE_XOS residual_addA.xo"
for x in $PLE_XOS; do [ -f "$PLE_XO/$x" ] || { echo "ERROR: 找不到 $PLE_XO/$x（用 PLE_XO= 指定）"; exit 1; }; done
if [ "$ADDA_W64" = 1 ]; then
    [ -f "$BR_SRC/src/residual/residual_addA_hls.cpp" ] || { echo "ERROR: 找不到 $BR_SRC/src/residual/residual_addA_hls.cpp"; exit 1; }
fi
if [ "$W64_MORE" = 1 ]; then
    for f in "$ADD_SRC/ple_add.cpp" "$BR_SRC/src/residual/residual_addB_hls.cpp" "$BR_SRC/src/rmsnorm/post_per_layer_input_norm_hls.cpp"; do
        [ -f "$f" ] || { echo "ERROR: 找不到 $f（W64_MORE=1 需要；用 ADD_SRC= / BR_SRC= 指定）"; exit 1; }
    done
fi
if [ -e "$OUT/merged.xclbin" ]; then echo "ERROR: $OUT/merged.xclbin 已經存在，不覆蓋（換 TAG= 或先自己移走）"; exit 1; fi

mkdir -p "$OUT/cfg"
OUT_ABS="$(cd "$OUT" && pwd)"
echo "== stage=$STAGE platform=$PLATFORM out=$OUT =="
echo "   MLP_DIR=$MLP_ABS"
echo "   PLE_XO=$PLE_XO  ADDA_W64=$ADDA_W64  W64_MORE=$W64_MORE  BR_SRC=$BR_SRC  OUR_SLR=$OUR_SLR  INNER_MEM=$INNER_MEM  HOST_MEM=$HOST_MEM  INJ_SLR=$INJ_SLR  PROJ_SLR=$PROJ_SLR"
echo "   K2K_MEM=$K2K_MEM  ENG2_CUT=${ENG2_CUT:-（不挖）}"

# ---------------------------------------------------------------------
# [0] 設定檔：MLP 的 3 個 cfg 複製一份、把絕對路徑改成 MLP_DIR（原檔不動）+ 我們的 connectivity
# ---------------------------------------------------------------------
C="$OUT/cfg"
sed -e 's/\r$//' -e "s|^pre_tcl=.*|pre_tcl=$MLP_ABS/mlp_blackbox.tcl|"    "$MLP_ABS/mlp_engine_compile.cfg" > "$C/mlp_engine_compile.cfg"
sed -e 's/\r$//' -e "s|^pre_tcl=.*|pre_tcl=$MLP_ABS/rmsnorm_hls_pre.tcl|" "$MLP_ABS/rmsnorm_compile.cfg"    > "$C/rmsnorm_compile.cfg"
PRE_HOOK="$MLP_ABS/mover_pblocks.tcl"
if [ -n "$ENG2_CUT" ]; then
    PRE_HOOK="$OUT_ABS/cfg/merged_pre_place.tcl"
    {
        echo "# merged_pre_place.tcl -- generated by build_merged.sh (do not edit; edit ENG2_CUT instead)"
        echo "# 1) runs the MLP pre-place hook unchanged, 2) cuts clock regions out of pb_mlp_engine_2."
        echo "set MERGED_MLP_HOOK \"$MLP_ABS/mover_pblocks.tcl\""
        echo "set MERGED_ENG2_CUT {$ENG2_CUT}"
        cat <<'TCL'
puts "MERGED-PBLOCK: merged_pre_place.tcl, cut from pb_mlp_engine_2: $MERGED_ENG2_CUT"
if {![info exists MERGED_SKIP_MLP]} {
    source $MERGED_MLP_HOOK
}
proc merged_cut_pblock {pbname cuts need_dsp} {
    set pb [get_pblocks -quiet $pbname]
    if {[llength $pb] != 1} { error "MERGED-PBLOCK: $pbname not found (MLP hook did not create it)" }
    set before [get_property GRID_RANGES $pb]
    puts "MERGED-PBLOCK: $pbname before: $before"
    set crs {}
    set crent {}
    foreach r $before {
        if {[regexp {^CLOCKREGION_X(\d+)Y(\d+):CLOCKREGION_X(\d+)Y(\d+)$} $r -> xa ya xb yb]} {
        } elseif {[regexp {^CLOCKREGION_X(\d+)Y(\d+)$} $r -> xa ya]} {
            set xb $xa; set yb $ya
        } else { continue }
        lappend crent $r
        if {$xa > $xb} { set t $xa; set xa $xb; set xb $t }
        if {$ya > $yb} { set t $ya; set ya $yb; set yb $t }
        for {set x $xa} {$x <= $xb} {incr x} {
            for {set y $ya} {$y <= $yb} {incr y} { lappend crs [list $x $y] }
        }
    }
    if {[llength $crent] == 0} { error "MERGED-PBLOCK: $pbname has no CLOCKREGION ranges: $before" }
    foreach c $cuts {
        if {![regexp {^X(\d+)Y(\d+)$} $c -> cx cy]} { error "MERGED-PBLOCK: bad cut '$c'" }
        set i [lsearch -exact $crs [list $cx $cy]]
        if {$i < 0} { error "MERGED-PBLOCK: $c is not inside $pbname ($before)" }
        set crs [lreplace $crs $i $i]
    }
    set cols {}
    foreach e $crs { lappend cols [lindex $e 0] }
    set ranges {}
    foreach x [lsort -integer -unique $cols] {
        set ys {}
        foreach e $crs { if {[lindex $e 0] == $x} { lappend ys [lindex $e 1] } }
        set start ""; set prev ""
        foreach y [lsort -integer -unique $ys] {
            if {$start eq ""} {
                set start $y
            } elseif {$y != $prev + 1} {
                lappend ranges "CLOCKREGION_X${x}Y${start}:CLOCKREGION_X${x}Y${prev}"
                set start $y
            }
            set prev $y
        }
        lappend ranges "CLOCKREGION_X${x}Y${start}:CLOCKREGION_X${x}Y${prev}"
    }
    resize_pblock $pb -remove $crent
    resize_pblock $pb -add $ranges
    puts "MERGED-PBLOCK: $pbname after:  [get_property GRID_RANGES $pb]"
    set objs {}
    foreach e $crs { lappend objs [get_clock_regions "X[lindex $e 0]Y[lindex $e 1]"] }
    set n_dsp [llength [get_sites -quiet -of_objects $objs -filter {NAME =~ DSP48E2_*}]]
    if {$n_dsp > 0} {
        puts [format "MERGED-PBLOCK:   DSP %d needed / %d sites = %.1f %%" $need_dsp $n_dsp [expr {100.0 * $need_dsp / $n_dsp}]]
    }
}
if {[llength $MERGED_ENG2_CUT] > 0} {
    merged_cut_pblock pb_mlp_engine_2 $MERGED_ENG2_CUT 1543
}
puts "MERGED-PBLOCK: done"
TCL
    } > "$C/merged_pre_place.tcl"
fi
sed -e 's/\r$//' -e "s|^\(prop=run.impl_1.STEPS.PLACE_DESIGN.TCL.PRE=\).*|\1$PRE_HOOK|" \
    "$MLP_ABS/mlp_link.cfg" > "$C/mlp_link.cfg"

# addA 的 m_axi 限制 64 bit（和 rmsnorm_hls_pre.tcl 同一行指令；不改原始碼）
cat > "$C/addA_w64.tcl" <<'EOF'
config_interface -m_axi_max_widen_bitwidth 64
puts "addA_w64.tcl: m_axi_max_widen_bitwidth = 64 (kernel in SLR2 whose m_axi crosses to SLR1/SLR0)"
EOF
printf '[hls]\npre_tcl=%s/cfg/addA_w64.tcl\n' "$OUT_ABS" > "$C/addA_compile.cfg"

{
    echo "# 我們這邊的 connectivity（build_merged.sh 產生）。MLP 的部分在 mlp_link.cfg，兩個檔一起給 v++ -l"
    echo "[connectivity]"
    echo "nk=ple_proj_top:1:ple_proj_top_1"
    echo "nk=per_layer_projection_norm_hls:1:g1_1"
    echo "nk=ple_add_top:1:ple_add_top_1"
    echo "nk=ple_inject_hls:1:ple_inject_hls_1"
    echo "nk=residual_addA:2:residual_addA_1.residual_addA_2"
    echo "nk=residual_addB:1:residual_addB_1"
    echo "nk=post_per_layer_input_norm_hls:1:post_per_layer_input_norm_hls_1"
    echo "# PLE（和 PLR 版相同）"
    echo "sp=ple_proj_top_1.w0:DDR[1]"
    echo "sp=ple_proj_top_1.w1:DDR[1]"
    for a in ple_proj_top_1.codes_in ple_proj_top_1.acc_out g1_1.acc g1_1.y_out ple_add_top_1.norm; do echo "sp=$a:$INNER_MEM"; done
    echo "sp=ple_add_top_1.ple:$HOST_MEM"
    echo "# kernel 之間共用的 buffer → $K2K_MEM：out_b（後段 out = 注入 pli）、acc2_b（addA_2.tap_out = 注入 h = addB.acc2）、"
    echo "#   accp_b（注入 acc_p = #8 mac_out）、ple_b（#8 y_out = addB.ple）"
    echo "sp=ple_add_top_1.out:$K2K_MEM"
    echo "# 注入（9 個參數、5 個 bundle）：權重 gmem_w0 / gmem_w1 → DDR[1]；h / pli / acc_p → $K2K_MEM"
    for a in gate_w0 proj_w0 gate_msh0 gate_w1 proj_w1 gate_msh1; do echo "sp=ple_inject_hls_1.$a:DDR[1]"; done
    for a in pli h acc_p; do echo "sp=ple_inject_hls_1.$a:$K2K_MEM"; done
    echo "# addA_1（has_mlp=0）：acc1 → PLRAM[0]（pre_ffn.acc1_in 同一塊）；addA_2（has_mlp=1）：acc2 → $K2K_MEM（注入.h）"
    for cu in residual_addA_1 residual_addA_2; do
        echo "sp=$cu.r_in:$HOST_MEM"
        echo "sp=$cu.attn:$HOST_MEM"
        echo "sp=$cu.mlp:PLRAM[1]"
    done
    echo "sp=residual_addA_1.tap_out:PLRAM[0]"
    echo "sp=residual_addA_2.tap_out:$K2K_MEM"
    echo "# addB、#8"
    echo "sp=residual_addB_1.acc2:$K2K_MEM"
    echo "sp=residual_addB_1.ple:$K2K_MEM"
    echo "sp=residual_addB_1.r_out:$HOST_MEM"
    echo "sp=post_per_layer_input_norm_hls_1.per_layer_proj_mac_out:$K2K_MEM"
    echo "sp=post_per_layer_input_norm_hls_1.y_out:$K2K_MEM"
    echo "# 我們的 CU 放 $OUR_SLR，前段放 $PROJ_SLR，注入放 $INJ_SLR"
    echo "slr=ple_proj_top_1:$PROJ_SLR"
    for cu in g1_1 ple_add_top_1 residual_addA_1 residual_addA_2 \
              residual_addB_1 post_per_layer_input_norm_hls_1; do echo "slr=$cu:$OUR_SLR"; done
    echo "slr=ple_inject_hls_1:$INJ_SLR"
} > "$C/ple_link.cfg"

echo "-- 路徑改寫結果（應該都是 $MLP_ABS/...）--"
grep -n "pre_tcl=\|TCL.PRE=" "$C/mlp_engine_compile.cfg" "$C/rmsnorm_compile.cfg" "$C/mlp_link.cfg" "$C/addA_compile.cfg"
if [ -n "$ENG2_CUT" ]; then
    echo "-- place 前的 hook：$C/merged_pre_place.tcl（先跑 MLP 的 mover_pblocks.tcl，再從 pb_mlp_engine_2 挖掉 $ENG2_CUT）--"
    grep -n "^set MERGED_" "$C/merged_pre_place.tcl"
fi
cnt() { grep -c "^sp=.*$1" "$C/ple_link.cfg" || true; }
echo "-- 各 bank 的 sp= 行數（我們這邊）：DDR[0] $(cnt 'DDR\[0\]')、DDR[1] $(cnt 'DDR\[1\]')、PLRAM[0] $(cnt 'PLRAM\[0\]')、PLRAM[1] $(cnt 'PLRAM\[1\]')、PLRAM[2] $(cnt 'PLRAM\[2\]')、PLRAM[3] $(cnt 'PLRAM\[3\]')、PLRAM[4] $(cnt 'PLRAM\[4\]')、PLRAM[5] $(cnt 'PLRAM\[5\]')"
echo "   （預設 K2K_MEM=PLRAM[5] 預期 0 / 8 / 1 / 2 / 0 / 6 / 5 / 9：DDR[1] 8 行 = 4 個 master（proj w0/w1、注入 gmem_w0/w1）；"
echo "     K2K_MEM=DDR[1] 時是 v4 的 0 / 17 / 1 / 2 / 0 / 6 / 5 / 0）；slr=：$(grep '^slr=' "$C/ple_link.cfg" | cut -d: -f2 | sort | uniq -c | tr '
' ' ')"
echo "-- 磁碟空間（hw link 約需 50 GB 以上）--"
df -h . | tail -1
if [ "$STAGE" = cfg ]; then echo "== 完成（cfg，沒有跑 v++）=="; exit 0; fi

command -v v++ >/dev/null || { echo "ERROR: 找不到 v++，請先 source /tools/Xilinx/Vitis/2023.2/settings64.sh"; exit 1; }
VPP="v++ -t hw --platform $PLATFORM --save-temps"

# ---------------------------------------------------------------------
# [1] v++ -c MLP 的 6 個 kernel（照 MLP README 6.1，同時跑，約 6 分鐘）
# ---------------------------------------------------------------------
echo "-- [1/3] v++ -c MLP 6 個 kernel（$(date +%H:%M)）--"
pids=""
for k in mlp_ctrl mlp_mover mlp_collect; do
    $VPP -c -k $k -I"$MLP_ABS" --temp_dir "$OUT/_x/$k" -o "$OUT/$k.xo" "$MLP_ABS/$k.cpp" > "$OUT/compile_$k.log" 2>&1 &
    pids="$pids $!"
done
$VPP -c -k mlp_engine -I"$MLP_ABS" --temp_dir "$OUT/_x/mlp_engine" --config "$C/mlp_engine_compile.cfg" \
     -o "$OUT/mlp_engine.xo" "$MLP_ABS/mlp_engine.cpp" > "$OUT/compile_mlp_engine.log" 2>&1 &
pids="$pids $!"
for k in pre_feedforward_layernorm_hls post_feedforward_layernorm_hls; do
    $VPP -c -k $k -I"$MLP_ABS" --temp_dir "$OUT/_x/$k" --config "$C/rmsnorm_compile.cfg" \
         -o "$OUT/$k.xo" "$MLP_ABS/$k.cpp" > "$OUT/compile_$k.log" 2>&1 &
    pids="$pids $!"
done
fail=0; for p in $pids; do wait $p || fail=1; done
[ "$fail" = 0 ] || { echo "ERROR: MLP kernel 編譯失敗，看 $OUT/compile_*.log"; exit 1; }
ls -l "$OUT"/*.xo
# MLP README 6.1：任何一項不符都不要 link
chk() { if grep -rq "$2" "$OUT/_x/$1"; then echo "   OK  $1：$2"; else echo "ERROR: $1 找不到「$2」（MLP README 6.1，不要 link）"; exit 1; fi; }
chk mlp_engine "registered the mlp_dsp_mac RTL blackbox"
grep -r "Final II = 1" "$OUT/_x/mlp_engine" | grep -q slot_cycle \
    && echo "   OK  mlp_engine：slot_cycle Final II = 1" \
    || { echo "ERROR: mlp_engine 的 slot_cycle II 不是 1（計算會錯，不要 link）"; exit 1; }
chk pre_feedforward_layernorm_hls  "m_axi_max_widen_bitwidth = 64"
chk post_feedforward_layernorm_hls "m_axi_max_widen_bitwidth = 64"

# ---------------------------------------------------------------------
# [2] addA：重新 v++ -c（m_axi 64 bit），或沿用 PLE_XO 的 .xo
# ---------------------------------------------------------------------
if [ "$ADDA_W64" = 1 ]; then
    echo "-- [2/3] v++ -c residual_addA（64-bit m_axi，$BR_SRC，原始檔不改）（$(date +%H:%M)）--"
    BR_INC="-I$BR_SRC/src/common -I$BR_SRC/src/rmsnorm -I$BR_SRC/src/residual"
    $VPP -c -k residual_addA --hls.clock 200000000:residual_addA --config "$C/addA_compile.cfg" $BR_INC \
         "$BR_SRC/src/residual/residual_addA_hls.cpp" \
         --temp_dir "$OUT/_x/residual_addA" -o "$OUT/residual_addA.xo" > "$OUT/compile_residual_addA.log" 2>&1 \
        || { echo "ERROR: addA 編譯失敗，看 $OUT/compile_residual_addA.log"; exit 1; }
    chk residual_addA "m_axi_max_widen_bitwidth = 64"
    ADDA_XO="$OUT/residual_addA.xo"
else
    echo "-- [2/3] addA 沿用 $PLE_XO/residual_addA.xo --"
    ADDA_XO="$PLE_XO/residual_addA.xo"
fi

# [2b] ple_add_top、addB、#8：同一個 pre_tcl（m_axi 64 bit），原始檔不改；RMSNorm 同學要求的三項 burst 檢查
ADD_XO="$PLE_XO/ple_add_top.xo"; N8_XO="$PLE_XO/post_ple_norm.xo"; ADDB_XO="$PLE_XO/residual_addB.xo"
if [ "$W64_MORE" = 1 ]; then
    echo "-- [2b/3] v++ -c ple_add_top / residual_addB / #8（64-bit m_axi，原始檔不改）（$(date +%H:%M)）--"
    BR_INC="-I$BR_SRC/src/common -I$BR_SRC/src/rmsnorm -I$BR_SRC/src/residual"
    pids=""
    $VPP -c -k ple_add_top --hls.clock 200000000:ple_add_top --config "$C/addA_compile.cfg" -I"$ADD_SRC" \
         "$ADD_SRC/ple_add.cpp" --temp_dir "$OUT/_x/ple_add_top" -o "$OUT/ple_add_top.xo" \
         > "$OUT/compile_ple_add_top.log" 2>&1 &
    pids="$pids $!"
    $VPP -c -k residual_addB --hls.clock 200000000:residual_addB --config "$C/addA_compile.cfg" $BR_INC \
         "$BR_SRC/src/residual/residual_addB_hls.cpp" --temp_dir "$OUT/_x/residual_addB" -o "$OUT/residual_addB.xo" \
         > "$OUT/compile_residual_addB.log" 2>&1 &
    pids="$pids $!"
    $VPP -c -k post_per_layer_input_norm_hls --hls.clock 200000000:post_per_layer_input_norm_hls \
         --config "$C/addA_compile.cfg" $BR_INC "$BR_SRC/src/rmsnorm/post_per_layer_input_norm_hls.cpp" \
         --temp_dir "$OUT/_x/post_per_layer_input_norm_hls" -o "$OUT/post_ple_norm.xo" \
         > "$OUT/compile_post_ple_norm.log" 2>&1 &
    pids="$pids $!"
    fail=0; for p in $pids; do wait $p || fail=1; done
    [ "$fail" = 0 ] || { echo "ERROR: ple_add_top / addB / #8 編譯失敗，看 $OUT/compile_{ple_add_top,residual_addB,post_ple_norm}.log"; exit 1; }
    for k in ple_add_top residual_addB post_per_layer_input_norm_hls; do
        chk $k "m_axi_max_widen_bitwidth = 64"
        # 214-120 分兩種：BURST_VERBOSE_WIDEN_MISSED（i24 讀取不能加寬，512 bit 版就有、上板 PASS，CLAUDE.md §16 第 3 點）
        # 只記 NOTE；其他種類（例如 #8 以前寫出 burst 被取消）和 Inferred burst reverted 才擋。判斷依據是 burst.xml 的 group。
        if grep -rqi "Inferred burst reverted" "$OUT/_x/$k"; then echo "ERROR: $k 出現 Inferred burst reverted，不要 link"; exit 1; fi
        bx=$(find "$OUT/_x/$k" -name "*burst*.xml" 2>/dev/null | head -5)
        if [ -z "$bx" ]; then
            if grep -rq "214-120" "$OUT/_x/$k"; then echo "ERROR: $k 出現 HLS 214-120 但找不到 burst.xml 判斷種類，不要 link"; exit 1; fi
            echo "   WARN $k：找不到 burst.xml，請手動確認 burst（csynth log）"
        else
            bad=$(grep -ho 'group="[A-Z_]*MISSED[A-Z_]*"' $bx | grep -v '"BURST_VERBOSE_WIDEN_MISSED"' | sort -u | tr '\n' ' ')
            [ -z "$bad" ] || { echo "ERROR: $k 的 burst.xml 有 $bad，不要 link（$bx）"; exit 1; }
            nw=$(grep -ho 'group="BURST_VERBOSE_WIDEN_MISSED"[^>]*src_info="[^"]*"' $bx | grep -o '[^/]*:[0-9]*:[0-9]*"' | tr -d '"' | sort -u | tr '\n' ' ')
            [ -z "$nw" ] || echo "   NOTE $k：214-120 WIDEN_MISSED（讀取不能加寬，已知、不影響正確性）於 $nw"
            echo "   OK  $k：沒有 burst reverted、沒有其他 MISSED（$(echo $bx | wc -w) 個 burst.xml）"
        fi
    done
    ADD_XO="$OUT/ple_add_top.xo"; N8_XO="$OUT/post_ple_norm.xo"; ADDB_XO="$OUT/residual_addB.xo"
fi
for x in "$ADD_XO" "$N8_XO" "$ADDB_XO"; do
    w=$(unzip -p "$x" '*kernel.xml' | grep -i 'mode="master"' | grep -o 'dataWidth="[0-9]*"' | tr -d 'dataWidth="' | tr '\n' ' ')
    echo "   $(basename $x) m_axi 寬度：$w"
done

# ---------------------------------------------------------------------
# [3] v++ -l（MLP 的 mlp_link.cfg + 我們的 ple_link.cfg；MLP 單獨約 4 小時，合併後會更久）
# ---------------------------------------------------------------------
echo "-- [3/3] v++ -l（$(date +%H:%M) 開始）--"
$VPP -l --config "$C/mlp_link.cfg" --config "$C/ple_link.cfg" \
     --connectivity.nk mlp_ctrl:1:mlp_ctrl_1 \
     --connectivity.nk mlp_mover:4:mlp_mover_1.mlp_mover_2.mlp_mover_3.mlp_mover_4 \
     --connectivity.nk mlp_engine:3:mlp_engine_1.mlp_engine_2.mlp_engine_3 \
     --connectivity.nk mlp_collect:1:mlp_collect_1 \
     --connectivity.nk pre_feedforward_layernorm_hls:1:pre_feedforward_layernorm_hls_1 \
     --connectivity.nk post_feedforward_layernorm_hls:1:post_feedforward_layernorm_hls_1 \
     --temp_dir "$OUT/_x/link" --log_dir "$OUT/log_link" -o "$OUT/merged.xclbin" \
     "$OUT/mlp_ctrl.xo" "$OUT/mlp_mover.xo" "$OUT/mlp_engine.xo" "$OUT/mlp_collect.xo" \
     "$OUT/pre_feedforward_layernorm_hls.xo" "$OUT/post_feedforward_layernorm_hls.xo" \
     "$PLE_XO/ple_proj_top.xo" "$PLE_XO/g1.xo" "$ADD_XO" "$PLE_XO/ple_inject_hls.xo" \
     "$ADDA_XO" "$N8_XO" "$ADDB_XO"
ls -la "$OUT/merged.xclbin"
echo "== 完成（all，$(date +%H:%M)）=="
