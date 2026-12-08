#!/usr/bin/env bash
# =====================================================================
# build_xclbin.sh — 三個 kernel（D1）編成一個 xclbin。⚠️ 只能在 Linux + 已安裝 U280 平台的機器上跑
# =====================================================================
# 用法：bash build_xclbin.sh <target> [stage]
#   target：sw_emu | hw_emu | hw          （必填）
#   stage ：all（預設）| kernels | host | emconfig
#     kernels  = 三個 kernel 各自 v++ -c，再 v++ -l 成 ple.xclbin
#     host     = 編 Host：host_ple（OpenCL 版）與 host_ple_xrt（XRT native 版）
#     emconfig = 產生 emconfig.json（sw_emu / hw_emu 才需要）
#   NPC=16 bash build_xclbin.sh hw     前段改用 16 個 PC（D7；權重要用 --npc 16 重新打包）
#   PROFILE=1 bash build_xclbin.sh hw_emu   link 時插入量測電路，產出放 build_<target>_npc<N>_prof/，並複製 xrt.ini
#   MEM=DDR NPC=2 bash build_xclbin.sh hw_emu   所有 buffer 改放 DDR[1]（不佔 HBM 連接口），產出放 build_<target>_npc<N>_ddr/
#     DDR_BANK=0|1（預設 1；DDR[0] 在 SLR0，會和 MLP 搶位置）、SLR=SLR0|SLR1|SLR2|none（預設 SLR<DDR_BANK>，none = 不指定）
#   INJ=1 MEM=DDR NPC=2 bash build_xclbin.sh hw_emu   另外加入 RMSNorm 同學的注入 kernel ple_inject_hls（9 個 m_axi 全接 DDR[1]，
#     不指定 slr=），多編 host_ple_inject；產出放 build_<target>_npc<N>_ddr_inj/。原始碼預設讀 ../../handoff_tingci/stage1_inject（INJ_SRC 可改）
#   BR=1 INJ=1 MEM=DDR NPC=2 bash build_xclbin.sh hw_emu   再加入第二包 residual_addA / post_per_layer_input_norm_hls(#8) / residual_addB
#     （同學的原始檔，不改；全接 DDR[1]，不指定 slr=），多編 host_ple_branch；產出放 build_<target>_npc<N>_ddr_inj_br/（不覆蓋 _inj）。
#     原始碼預設讀 ../../handoff_tingci/stage2_ple_branch（BR_SRC 可改）
#   TAG=v2 BR_SRC=../../handoff_tingci/stage2_ple_branch_v2 BR=1 INJ=1 MEM=DDR NPC=2 bash build_xclbin.sh hw_emu
#     輸出資料夾多加 _v2（例如 build_hw_emu_npc2_ddr_inj_br_v2/），不覆蓋舊版
#   PLR=1（需 BR=1）：不用 DDR[0]、DDR[1] 讓出 3 個 master；PLE 內部 buffer → PLRAM[2]、5 個 Host port → PLRAM[3]；輸出資料夾加 _plr
#   PLATFORM=<名稱或 .xpfm 路徑>        預設 xilinx_u280_gen3x16_xdma_1_202211_1
# 需要先：source <Vitis>/settings64.sh 與 source /opt/xilinx/xrt/setup.sh
# 產出：build_<target>_npc<N>[_ddr][_prof]/{ple.xclbin, host_ple, host_ple_xrt, emconfig.json, connectivity.cfg, *.log}
#
# kernel：
#   ple_proj_top                   前段（proj_hls/ple_proj.cpp）
#   per_layer_projection_norm_hls  G1（rmsnorm/G1_package，同學的原始檔，不改）
#   ple_add_top                    後段（add_hls/ple_add.cpp）
# 時脈 200 MHz（hw / hw_emu 才加）。HBM 模式 SLR 不指定（D8，交給工具）；DDR 模式預設放在 DDR bank 所在的 SLR。
# =====================================================================
set -e
cd "$(dirname "$0")"
TARGET="${1:-}"
STAGE="${2:-all}"
case "$TARGET" in sw_emu|hw_emu|hw) ;; *) echo "用法：bash build_xclbin.sh <sw_emu|hw_emu|hw> [all|kernels|host|emconfig]"; exit 1;; esac
case "$STAGE" in all|kernels|host|emconfig) ;; *) echo "stage 只能是 all / kernels / host / emconfig"; exit 1;; esac
NPC="${NPC:-32}"
PLATFORM="${PLATFORM:-xilinx_u280_gen3x16_xdma_1_202211_1}"
FREQ_HZ=200000000
PROFILE="${PROFILE:-0}"
MEM="${MEM:-HBM}"
case "$MEM" in HBM|DDR) ;; *) echo "MEM 只能是 HBM 或 DDR"; exit 1;; esac
DDR_BANK="${DDR_BANK:-1}"
case "$DDR_BANK" in 0|1) ;; *) echo "DDR_BANK 只能是 0 或 1"; exit 1;; esac
SLR="${SLR:-SLR$DDR_BANK}"
INJ="${INJ:-0}"
case "$INJ" in 0|1) ;; *) echo "INJ 只能是 0 或 1"; exit 1;; esac
if [ "$INJ" = 1 ] && { [ "$MEM" != DDR ] || [ "$DDR_BANK" != 1 ]; }; then
    echo "INJ=1 需要 MEM=DDR 且 DDR_BANK=1（注入 kernel 的 pli 要和 ple_add_top_1.out 同一個 bank）"; exit 1
fi
BR="${BR:-0}"
case "$BR" in 0|1) ;; *) echo "BR 只能是 0 或 1"; exit 1;; esac
if [ "$BR" = 1 ] && [ "$INJ" != 1 ]; then echo "BR=1 需要 INJ=1（#8 讀注入的 acc_p、addB 讀 addA 的 acc2 = 注入的 h）"; exit 1; fi
# PLR=1（2026-12-05，她決定）：不用 DDR[0]、讓出 DDR[1] 3 個 master 給 LM Head
#   PLE 內部三段之間的 buffer（codes、acc、G1 輸出）→ PLRAM[2]；原本放 DDR[0] 的 5 個 Host port → PLRAM[3]
#   （PLRAM[2]、[3] 在 SLR1，和 DDR[1] 同一個 SLR；MLP 用的是 SLR0 的 PLRAM[0]、[1]）。DDR[1] 15 → 12 個 master
PLR="${PLR:-0}"
case "$PLR" in 0|1) ;; *) echo "PLR 只能是 0 或 1"; exit 1;; esac
if [ "$PLR" = 1 ] && [ "$BR" != 1 ]; then echo "PLR=1 需要 BR=1"; exit 1; fi
OUT="build_${TARGET}_npc${NPC}"
[ "$MEM" = DDR ] && OUT="${OUT}_ddr"
[ "$INJ" = 1 ] && OUT="${OUT}_inj"
[ "$BR" = 1 ] && OUT="${OUT}_br"
[ "$PLR" = 1 ] && OUT="${OUT}_plr"
[ "$PROFILE" = 1 ] && [ "$TARGET" != sw_emu ] && OUT="${OUT}_prof"
# TAG=v2 → 輸出資料夾加 _v2（換同學新版原始檔時用，不覆蓋舊版建置）
[ -n "${TAG:-}" ] && OUT="${OUT}_${TAG}"
SRC=..
G1=$SRC/rmsnorm/G1_package
INJ_SRC="${INJ_SRC:-$SRC/../handoff_tingci/stage1_inject}"
if [ "$INJ" = 1 ] && [ ! -f "$INJ_SRC/ple_inject_hls.cpp" ]; then echo "ERROR: 找不到 $INJ_SRC/ple_inject_hls.cpp（用 INJ_SRC= 指定資料夾）"; exit 1; fi
BR_SRC="${BR_SRC:-$SRC/../handoff_tingci/stage2_ple_branch}"
if [ "$BR" = 1 ]; then
    for f in src/residual/residual_addA_hls.cpp src/residual/residual_addB_hls.cpp src/rmsnorm/post_per_layer_input_norm_hls.cpp; do
        [ -f "$BR_SRC/$f" ] || { echo "ERROR: 找不到 $BR_SRC/$f（用 BR_SRC= 指定資料夾）"; exit 1; }
    done
fi
mkdir -p "$OUT"
echo "== target=$TARGET stage=$STAGE NPC=$NPC MEM=$MEM INJ=$INJ BR=$BR PLR=$PLR platform=$PLATFORM out=$OUT =="

# ---------------------------------------------------------------------
# kernels：v++ -c ×3 → v++ -l
# ---------------------------------------------------------------------
if [ "$STAGE" = all ] || [ "$STAGE" = kernels ]; then
    command -v v++ >/dev/null || { echo "ERROR: 找不到 v++，請先 source Vitis 的 settings64.sh"; exit 1; }
    # ---- HBM 連線設定（依 NPC 自動產生）----
    # ⚠️ 暫定：HBM PC 怎麼分給各 kernel 要等 kernel top 負責人回覆。
    #   前段權重 w0..w{NPC-1} → HBM[0..NPC-1]；kernel 之間的 buffer 全部放 IO_PC。
    #   同一塊 buffer 被兩個 kernel 用到時（acc、y），兩邊的 port 必須連到同一個 PC。
    #   MEM=DDR：權重和所有 buffer 都放 DDR[$DDR_BANK]，一個 HBM 連接口都不用（MLP 已用滿 HBM 的 32 個）。
    IO_PC="${IO_PC:-$((NPC < 32 ? NPC : 31))}"
    if [ "$MEM" = DDR ]; then WMEM() { echo "DDR[$DDR_BANK]"; }; IOMEM="DDR[$DDR_BANK]"
    else                      WMEM() { echo "HBM[$1]"; };       IOMEM="HBM[$IO_PC]"; fi
    CFG="$OUT/connectivity.cfg"
    {
        echo "[connectivity]"
        echo "nk=ple_proj_top:1:ple_proj_top_1"
        echo "nk=per_layer_projection_norm_hls:1:g1_1"
        echo "nk=ple_add_top:1:ple_add_top_1"
        for ((p = 0; p < NPC; p++)); do echo "sp=ple_proj_top_1.w$p:$(WMEM $p)"; done
        INNERMEM="$IOMEM"; [ "$PLR" = 1 ] && INNERMEM="PLRAM[2]"   # PLE 內部三段之間的 buffer
        echo "sp=ple_proj_top_1.codes_in:$INNERMEM"
        echo "sp=ple_proj_top_1.acc_out:$INNERMEM"
        echo "sp=g1_1.acc:$INNERMEM"
        echo "sp=g1_1.y_out:$INNERMEM"
        echo "sp=ple_add_top_1.norm:$INNERMEM"
        # BR=1：DDR[1] 最多 15 個 m_axi master（7 個 kernel 共 20 個）→ 只跟 Host 交換、不和別的 kernel 共用的 5 個 port 改放 DDR[0]
        #   （ple_add_top_1.ple、addA 的 r_in / attn / mlp、addB 的 r_out；2026-11-28 她決定）。共用的 buffer 全部留在 DDR[1]
        #   PLR=1：這 5 個改放 PLRAM[3]（不用 DDR[0]）
        HOSTMEM="$IOMEM"; [ "$BR" = 1 ] && HOSTMEM="DDR[0]"; [ "$PLR" = 1 ] && HOSTMEM="PLRAM[3]"
        echo "sp=ple_add_top_1.ple:$HOSTMEM"
        echo "sp=ple_add_top_1.out:$IOMEM"
        if [ "$MEM" = DDR ] && [ "$SLR" != none ] && [ "$TARGET" != sw_emu ]; then
            for cu in ple_proj_top_1 g1_1 ple_add_top_1; do echo "slr=$cu:$SLR"; done
        fi
        if [ "$INJ" = 1 ]; then
            # 注入 kernel（RMSNorm 同學，handoff_tingci/stage1_inject/ple_inject_link.cfg）：9 個 m_axi 全接 DDR[1]，不指定 slr=
            echo "nk=ple_inject_hls:1:ple_inject_hls_1"
            for a in gate_w0 proj_w0 gate_msh0 gate_w1 proj_w1 gate_msh1 pli h acc_p; do
                echo "sp=ple_inject_hls_1.$a:$IOMEM"
            done
        fi
        if [ "$BR" = 1 ]; then
            # 第二包（handoff_tingci/stage2_ple_branch/cfg/ple_branch_link.cfg）：全接 DDR[1]，不指定 slr=
            echo "nk=residual_addA:1:residual_addA_1"
            echo "nk=residual_addB:1:residual_addB_1"
            echo "nk=post_per_layer_input_norm_hls:1:post_per_layer_input_norm_hls_1"
            for a in r_in attn mlp; do echo "sp=residual_addA_1.$a:$HOSTMEM"; done
            echo "sp=residual_addA_1.tap_out:$IOMEM"
            for a in acc2 ple; do echo "sp=residual_addB_1.$a:$IOMEM"; done
            echo "sp=residual_addB_1.r_out:$HOSTMEM"
            for a in per_layer_proj_mac_out y_out; do echo "sp=post_per_layer_input_norm_hls_1.$a:$IOMEM"; done
        fi
    } > "$CFG"
    echo "-- connectivity.cfg（MEM=$MEM，I/O buffer → $IOMEM）--"; cat "$CFG"

    VPP="v++ -t $TARGET --platform $PLATFORM --save-temps"
    clk() { [ "$TARGET" = sw_emu ] || echo "--hls.clock $FREQ_HZ:$1"; }
    echo "-- [1/4] v++ -c 前段 --"
    $VPP -c -k ple_proj_top $(clk ple_proj_top) \
         -DPROJ_NPC=$NPC -I$SRC/proj_hls $SRC/proj_hls/ple_proj.cpp \
         --temp_dir "$OUT/tmp_front" --log_dir "$OUT/log_front" -o "$OUT/ple_proj_top.xo"
    echo "-- [2/4] v++ -c G1 --"
    $VPP -c -k per_layer_projection_norm_hls $(clk per_layer_projection_norm_hls) \
         -I$G1 $G1/per_layer_projection_norm_hls.cpp \
         --temp_dir "$OUT/tmp_g1" --log_dir "$OUT/log_g1" -o "$OUT/g1.xo"
    echo "-- [3/4] v++ -c 後段 --"
    $VPP -c -k ple_add_top $(clk ple_add_top) \
         -I$SRC/add_hls $SRC/add_hls/ple_add.cpp \
         --temp_dir "$OUT/tmp_add" --log_dir "$OUT/log_add" -o "$OUT/ple_add_top.xo"
    XO_INJ=""
    if [ "$INJ" = 1 ]; then
        echo "-- [3b/4] v++ -c 注入 kernel（$INJ_SRC，同學的原始檔，不改）--"
        $VPP -c -k ple_inject_hls $(clk ple_inject_hls) \
             -I$INJ_SRC $INJ_SRC/ple_inject_hls.cpp \
             --temp_dir "$OUT/tmp_inj" --log_dir "$OUT/log_inj" -o "$OUT/ple_inject_hls.xo"
        XO_INJ="$OUT/ple_inject_hls.xo"
    fi
    if [ "$BR" = 1 ]; then
        # 同學的原始檔，不改；不加 -DRESIDUAL_M_URAM、-DRMSNORM_POST_LEGACY_STEP0（README 規則）
        BR_INC="-I$BR_SRC/src/common -I$BR_SRC/src/rmsnorm -I$BR_SRC/src/residual"
        echo "-- [3c/4] v++ -c residual_addA（$BR_SRC）--"
        $VPP -c -k residual_addA $(clk residual_addA) $BR_INC $BR_SRC/src/residual/residual_addA_hls.cpp \
             --temp_dir "$OUT/tmp_addA" --log_dir "$OUT/log_addA" -o "$OUT/residual_addA.xo"
        echo "-- [3d/4] v++ -c post_per_layer_input_norm_hls（#8）--"
        $VPP -c -k post_per_layer_input_norm_hls $(clk post_per_layer_input_norm_hls) $BR_INC \
             $BR_SRC/src/rmsnorm/post_per_layer_input_norm_hls.cpp \
             --temp_dir "$OUT/tmp_n8" --log_dir "$OUT/log_n8" -o "$OUT/post_ple_norm.xo"
        echo "-- [3e/4] v++ -c residual_addB --"
        $VPP -c -k residual_addB $(clk residual_addB) $BR_INC $BR_SRC/src/residual/residual_addB_hls.cpp \
             --temp_dir "$OUT/tmp_addB" --log_dir "$OUT/log_addB" -o "$OUT/residual_addB.xo"
        XO_INJ="$XO_INJ $OUT/residual_addA.xo $OUT/post_ple_norm.xo $OUT/residual_addB.xo"
    fi
    echo "-- [4/4] v++ -l --"
    FREQ_LINK=""
    [ "$TARGET" = sw_emu ] || FREQ_LINK="--kernel_frequency 200"
    # PROFILE=1：在 kernel 旁邊插入量測電路（執行時間、HBM 讀寫量、stall），vitis_analyzer 才有資料
    if [ "$PROFILE" = 1 ] && [ "$TARGET" != sw_emu ]; then
        FREQ_LINK="$FREQ_LINK --profile.data all:all:all --profile.stall all:all:all --profile.exec all:all:all"
        echo "-- PROFILE=1：link 加上 --profile.data / --profile.stall / --profile.exec --"
    fi
    $VPP -l $FREQ_LINK --config "$CFG" \
         --temp_dir "$OUT/tmp_link" --log_dir "$OUT/log_link" -o "$OUT/ple.xclbin" \
         "$OUT/ple_proj_top.xo" "$OUT/g1.xo" "$OUT/ple_add_top.xo" $XO_INJ
    ls -la "$OUT/ple.xclbin"
fi

# ---------------------------------------------------------------------
# host：g++ + XRT
# ---------------------------------------------------------------------
if [ "$STAGE" = all ] || [ "$STAGE" = host ]; then
    [ -n "$XILINX_XRT" ] || { echo "ERROR: XILINX_XRT 沒有設定，請先 source /opt/xilinx/xrt/setup.sh"; exit 1; }
    # host_ple     = OpenCL 版（host_ple_ocl.cpp，和 G1、MLP 的 host 同一種寫法，之後整合用這個）
    # host_ple_xrt = XRT native 版（host_ple.cpp，2026-11-08 sw_emu 通過的那一版，留著對照）
    echo "-- host：g++（OpenCL 版 → host_ple）--"
    OCL_FLAGS="-std=c++17 -O2 -Wall -Wno-deprecated-declarations -DPROJ_NPC=$NPC -I$XILINX_XRT/include"
    if ! g++ $OCL_FLAGS host_ple_ocl.cpp -L"$XILINX_XRT/lib" -lOpenCL -pthread -o "$OUT/host_ple"; then
        echo "-- -lOpenCL 失敗，改用 XRT 的 -lxilinxopencl 再試一次 --"
        g++ $OCL_FLAGS host_ple_ocl.cpp -L"$XILINX_XRT/lib" -lxilinxopencl -pthread -o "$OUT/host_ple"
    fi
    echo "-- host：g++（XRT native 版 → host_ple_xrt）--"
    g++ -std=c++17 -O2 -Wall -DPROJ_NPC=$NPC -I"$XILINX_XRT/include" host_ple.cpp         -L"$XILINX_XRT/lib" -lxrt_coreutil -pthread -o "$OUT/host_ple_xrt"
    ls -la "$OUT/host_ple" "$OUT/host_ple_xrt"
    if [ "$INJ" = 1 ]; then
        echo "-- host：g++（注入驗證 → host_ple_inject）--"
        if ! g++ $OCL_FLAGS host_ple_inject_ocl.cpp -L"$XILINX_XRT/lib" -lOpenCL -pthread -o "$OUT/host_ple_inject"; then
            g++ $OCL_FLAGS host_ple_inject_ocl.cpp -L"$XILINX_XRT/lib" -lxilinxopencl -pthread -o "$OUT/host_ple_inject"
        fi
        ls -la "$OUT/host_ple_inject"
    fi
    if [ "$BR" = 1 ]; then
        echo "-- host：g++（第二包驗證 → host_ple_branch）--"
        if ! g++ $OCL_FLAGS host_ple_branch_ocl.cpp -L"$XILINX_XRT/lib" -lOpenCL -pthread -o "$OUT/host_ple_branch"; then
            g++ $OCL_FLAGS host_ple_branch_ocl.cpp -L"$XILINX_XRT/lib" -lxilinxopencl -pthread -o "$OUT/host_ple_branch"
        fi
        ls -la "$OUT/host_ple_branch"
    fi
fi

# ---------------------------------------------------------------------
# emconfig：模擬裝置的設定檔（必須和 host_ple 放在同一個資料夾）
# ---------------------------------------------------------------------
if [ "$TARGET" != hw ] && { [ "$STAGE" = all ] || [ "$STAGE" = emconfig ]; }; then
    command -v emconfigutil >/dev/null || { echo "ERROR: 找不到 emconfigutil，請先 source Vitis 的 settings64.sh"; exit 1; }
    echo "-- emconfigutil --"
    emconfigutil --platform "$PLATFORM" --od "$OUT"
    ls -la "$OUT/emconfig.json"
fi

if [ "$PROFILE" = 1 ] && [ "$TARGET" != sw_emu ] && [ ! -e "$OUT/xrt.ini" ]; then
    cp xrt.ini "$OUT/xrt.ini" && echo "-- 已複製 xrt.ini 到 $OUT（執行時開 trace）--"
fi
echo "== 完成（$STAGE）=="
if [ "$TARGET" = hw ]; then
    echo "上板執行：cd $OUT && ./host_ple Xilinx xilinx_u280_gen3x16_xdma_base_1 ple.xclbin ../.. 1000 100"
else
    echo "模擬執行：cd $OUT && XCL_EMULATION_MODE=$TARGET ./host_ple Xilinx $(basename "$PLATFORM" .xpfm) ple.xclbin ../.."
    if [ "$TARGET" = hw_emu ]; then echo "  hw_emu 很慢，可先 PLE_TOKENS=1 只跑 1 個 token"; fi
fi
if [ "$INJ" = 1 ]; then
    echo "注入驗證：cd $OUT && [XCL_EMULATION_MODE=$TARGET] ./host_ple_inject Xilinx <device 名稱> ple.xclbin ../../..（ple 根目錄，需有 inj_dump/ 與 ple_inject_bin_output_npc2/）"
fi
if [ "$BR" = 1 ]; then
    echo "第二包驗證：cd $OUT && [BR_MODE=vec|inj] [XCL_EMULATION_MODE=$TARGET] ./host_ple_branch Xilinx <device 名稱> ple.xclbin ../../..（ple 根目錄）"
fi
