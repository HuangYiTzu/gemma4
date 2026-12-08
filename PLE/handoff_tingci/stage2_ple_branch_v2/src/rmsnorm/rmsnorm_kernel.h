// =====================================================================
// rmsnorm_kernel.h ?? RMSNorm HLS ? ¸å¿ƒéª¨?¶
// =====================================================================
// å°æ?‰ï?šrmsnorm_golden_model.py ??? rmsnorm_core() / rmsnorm_call()
//       è·? rmsnorm_const_table_redesign.md ç¬?15~16ç¯?å®šæ?ˆç?„å¸¸?•¸è¡¨æ ¼å¼ã??
//
// ?™ä???ˆå?ˆè½?œ° D=1536 ??„å…©?‹å¯¦ä¾‹ï??
//     pre_feedforward_layernorm   -> rmsnorm_core<1536, false, true>
//     post_feedforward_layernorm  -> rmsnorm_core<1536, true,  true>
// q/k/v_normï¼ˆD=256/512ï¼‰å?…Attention?´INT8/INT16ä½å¯¬??æ¿ï¼ˆA1ï¼‰å?Œï??
// ?›´?¥å¤šå…©?‹templateå¯¦ä?‹ï?Œé?™ä»½éª¨æ¶ä¸é?è¦æ”¹??
//
// ä¾è³´??„å¸¸?•¸è¡¨ï?ˆç”±generate_rmsnorm_const_tables.py?”¢??Ÿï?Œé???‡æ­¤æª”æ??
// ä¸?ä½?#includeï¼‰ï??
//     rmsnorm_gamma_table.h       : RMSNORM_GAMMA_PRE[35][1536]
//                                    RMSNORM_GAMMA_POST[35][1536]
//     rmsnorm_layer_scale_table.h : RMSNORM_INV_GATE_UP_SCALE[35]
//                                    RMSNORM_INV_S_RES_SHIFT
//     rmsnorm_step0_table.h       : RMSNORM_STEP0_M_POST[35][1536]
//
// ä¾è³´??„kernel.h??‹åˆ¥ï¼ˆfast_inv_unit??„DT/RTï¼‰ï??
//     ms_t  = ap_ufixed<56, 32, AP_RND>   ï¼ˆStage1è¼¸å‡º?Stage2è¼¸å…¥ï¼?
//     rsq_t = ap_ufixed<32, 12>           ï¼ˆStage2è¼¸å‡ºï¼?
//
// ?? ï?? 2026-09-20 c-simulation?™¼?¾ï¼šRMSNORM_GAMMA_PRE/POSTè·?
// RMSNORM_STEP0_M_POST?™å¹¾å¼µå¤§å¸¸æ•¸è¡¨ï??35*1536?‹å?ƒç? ï??**??…æ?å®£??Šæ??
// ç´”C??„int16_t/int32_tï¼Œä?æ˜¯ap_int<16>/ap_int<32>**?‚å?Ÿæœ¬?ƒ³?›´?¥?”¨
// ap_intå­˜ROMè¡¨ï?Œå?‹åˆ¥è·Ÿruntimeä½¿ç”¨ç«¯å?Œå…¨å°é?Šæ?”è?ƒä¹¾æ·¨ï?Œä?†å¯¦æ¸¬ç™¼?¾
// ?™å°æ©Ÿå™¨??„g++ 8.1.0 (MinGW) ç·¨è­¯è¶…é?~31???*1536??„ap_int<16>??œæ??
// ?™£??—å?å?‹å?–æ?ƒç›´?¥crashï¼ˆå?Œæ¨£å¤§å?ç?„plain int16_tå®Œå…¨æ²’ä?‹ï?Œå·²?”¨
// äºŒå?†æ?œå?‹ç¢ºèªå´©æ½°é?æª»åœ¨30~32??—ä?‹é?“ï?Œä?æ˜¯??‘å?‘ç?„è¨­è¨ˆå?é?Œï?Œæ˜¯?™å??
// ??Šç?ˆç·¨è­¯å™¨??•ç?†Xilinx ap_intæ¨¡æ¿??„å·²?Ÿ¥é¡é?åˆ¶ï¼‰ã?‚æ”¹??å¸¸?•¸è¡¨ç”¨plain
// int16_t/int32_tå­˜ï?Œå‡½å¼ä?‹é¢(rmsnorm_step0/rmsnorm_stage3/
// rmsnorm_core)??„gamma_table/step0_m??ƒæ•¸å°æ?‰æ”¹??int16_t/int32_tï¼?
// è®???–å–®ä¸???ƒç? æ?‚æ?è?‰å?‹æ?ap_intï¼ˆscalarè½‰å?‹ä?æ?ƒè§¸?™¼?™å?‹crashï¼‰ã??
// ?™å…¶å¯¦ä?Ÿæ˜¯?›´å¸¸è?‹ç?„HLSå¯¦å?™ä?œæ?•ï?šROMè¡¨å?˜plain intï¼Œè???–ç«¯??è?‰å?‹ï??
// ä¸é?è¦ROM?œ¬èº«å°±?˜¯ap_int??‹åˆ¥??
// =====================================================================

#ifndef RMSNORM_KERNEL_H
#define RMSNORM_KERNEL_H

#include <cstdint>
#include <ap_fixed.h>
#include <ap_int.h>
#include "rmsnorm_types.h"                    // ms_t / rsq_t / hid_t typedef ä¾†æ??
#include "fast_inv_unit.h"             // fast_inv_unit?œ¬é«? + magic constant
#include "rmsnorm_gamma_table.h"
#include "rmsnorm_layer_scale_table.h"
#include "rmsnorm_step0_table.h"

// ---------------------------------------------------------------------
// fast_inv_unitï¼šå…¨ç³»çµ±?”¯ä¸?ä¸?ä»½ï?Œå?šç¾©?œ¨fast_inv_unit.hï¼ˆå?Ÿæœ¬å¾MLP.cpp
// ç¬?63~130è¡Œå?Ÿåœ°?¬?‡ºï¼‰ï?Œé?™è£¡ä¸å?è‡ªå·±å®£??Šï?Œç›´?¥??ƒä?Šé¢?‚£??#include??
// MLP.cpp?‚£??Šä?Ÿè?æ”¹???#include?™ä»½æª”æ?ˆã?åˆª??‰è‡ªå·±å?Ÿæœ¬?‚£ä»½å?šç¾©ï¼Œæ?èƒ½
// ç¢ºä?RMSNormè·ŸMLP??„epilogue??Ÿç?„å…±?”¨??Œä?é¡†ç‰©??†é›»è·¯ï?Œè?Œä?æ˜¯??„è‡ª
// synthesize?‡º?…©ä»½ï?ˆè?‹fast_inv_unit.h??‹é ­??„MLP.cpp??Œæ­¥ä¿®æ”¹èªªæ?ï?‰ã??
// ---------------------------------------------------------------------

// ---------------------------------------------------------------------
// Q-formatå¸¸æ•¸ï¼šå…¨?ƒ¨?”±generate_rmsnorm_const_tables.py?”¢??Ÿï?Œå?šç¾©?œ¨
// rmsnorm_gamma_table.h / rmsnorm_layer_scale_table.hè£¡ï?ˆè?‹é‚£?…©?‹æ?”æ??
// ??‹é ­??„RMSNORM_GAMMA_PRE_FRAC / RMSNORM_GAMMA_POST_FRAC /
// RMSNORM_INV_GATE_UP_SCALE_FRAC / RMSNORM_INV_RMS_SCALED_FRAC /
// RMSNORM_INV_S_RES_SHIFTï¼‰ï?Œé?™è£¡ä¸å?æ?‹å?•å?šç¾©?ä?Ÿä?å?å?„è‡ª?‚º?”¿?œ°?¸
// FRAC?”â?”é?™æ­£?˜¯ç¬¬ä???ˆç?„å?é?Œï?šæ?å¼µè¡¨å?„è‡ª?Œåœ¨?‡ªå·±å®¹?™¨è£¡å?æ?å¤?
// ç²¾åº¦?ï?Œå»æ²’äººå¾?ä¸‹æª¢?Ÿ¥Stage3 multiply chain??„ç¸½ä½å?ƒé?ç?—ï?Œå?›é?…ä??
// èµ·ä?†æ?å£æ?…æ?é? è?…é?ap_int<64>??
//
// 2026-09-20ç¬¬ä?Œç?ˆä¿®æ­?ï¼ˆæ–¹æ¡?1+?–¹æ¡?2æ··å?ˆï?‰ï??
//   ?–¹æ¡?1ï¼ˆé?æ–°??†é?FRAC??ç?—ï?‰å–®?¨ä¸å? æ?‘â?”â?”å¯¦??›æ?Šä?å?ƒç?—å?Œæ?ç™¼?¾ï¼?
//   rsq_t?‡ªå·±ç??20-bit fracï¼ˆkernel.h?…±?”¨??‹åˆ¥ï¼Œä?èƒ½??•ï?‰å·²ç¶“é?¼è??
//   ap_int<64>?ƒ½??›ç?„ä?Šé?ï?Œä?ç®¡INV_GATE_UP_SCALE??„FRACå£“å?šä?ï??
//   ?Œä?‰å?‹ä?˜æ?•é??çºŒç›¸ä¹˜ã?æ?å¾Œæ?ä?æ¬¡æ¨?…¥?é?™å?‹è?‡æ?™æ?ç?æ?‹æœ¬èº«å°±?˜¯
//   ä¸å¯è¡Œç?„â?”â?”æ?ä»¥é?„è?å? æ–¹æ¡?2ï¼ˆä¸­?”æ?’ä?æ¬¡æ¨?…¥çª„å?–ï?‰æ?å? ã??
//
// ?¾?œ¨??„è?‡æ?™æ?ï?ˆè?‹rmsnorm_stage3()ï¼‰ï??
//   Step A: inv_rms_scaled_wide = inv_rms(32-bit,frac=RSQ_T_FRAC=20)
//                                ?? inv_scale(16-bit,frac=æ¯å±¤??„è‡ª???
//                                  RMSNORM_INV_GATE_UP_SCALE_FRAC[layer])
//           -> å®‰å…¨?½?œ¨ap_int<64>?…§ï¼ˆå–®ä¸?ä¹˜æ?•ï?Œä?é?è¦å?ˆç?„å?–ï??
//   Step B: ä¸­é?”æ¨?…¥ï¼æ?ŠStep A??„ç?æ?œæ¨?²è?ƒç?„ç?„fracï¼Œæ?èƒ½ç¹¼ç?Œå?ä¸‹ä??
//           x_uniform?gamma?Œä?ç?†ä?å?ƒã??
//   Step C: prod = x_uniform ?? inv_rms_scaledï¼ˆç?„å?–å?Œï??
//   Step D: prod = prod ?? gamma
//   ??çµ‚shift = ä¸­é?”æ¨?…¥å¾Œç?™ä?‹ç?„frac + GAMMA_FRAC
//
// ?? ï?? 2026-09-20ç¬¬ä?‰ç?ˆä¿®æ­?ï¼ˆper-layer drop_bits/shiftï¼Œå?–ä»£ç¬¬ä?Œç?ˆç??
// ?–®ä¸?#defineï¼‰ï?šç¬¬äºŒç?ˆç”¨?Œå…¨35å±¤å…±?”¨??Œä?çµ„frac/drop_bits?ï?Œå¯¦æ¸?
// ?™¼?¾gate_up_input_scaleè·¨å±¤å·®ç•°???30?ä»¥ä¸Šï?ˆLayer 0??æ–°? ¡æº–å??0.70ï¼?
// Layer 13?ª???0.0083ï¼‰ï?Œå?—ç”¨?Œç…§é¡§æ?å£æ?…æ?ï?ˆinv_scale??å¤§ç?„å±¤ï¼‰ã??
// ç®—å‡ºä¾†ç?„drop_bits?ˆ°inv_scale?œ¬èº«å?ˆå?ç?„å±¤ï¼ˆä?‹å?‚Layer 0ï¼‰ï?ŒStage3
// ä¸­é?”æ¨?…¥?›´?¥underflow?”â?”cos_simå´©æ½°?ˆ°0.000000ï¼ˆä?æ˜¯ç²¾åº¦ä¸‹é?ï?Œæ˜¯
// è³‡è?Šæ•´?‹è¢«?¨??‰ï?‰ï?Œè?‹qat_verification/rmsnorm_verify_stage3_
// bitwidth.py??„å¯¦æ¸¬ç?æ?œã??
//
// ä¿®æ­£ï¼šRMSNORM_PRE_DROP_BITS[layer]è·ŸRMSNORM_STAGE3_SHIFT_PRE[layer]
// ?ƒ½?”¹???35?‹å?¼ç?„è¡¨ï¼ˆå?šç¾©?œ¨rmsnorm_layer_scale_table.hï¼‰ï?Œä?å?æ˜¯
// compile-timeå¸¸æ•¸?”â?”PREè·¯å?‘Stage3?¾?œ¨??è¦ä??‹per-layer??„shift???
// ï¼ˆruntimeå¾è¡¨?Ÿ¥?‡ºä¾†ï?Œä?æ˜¯?›ºå®šç?„ä?ç§»??ï?‰ï?ŒPOSTè·¯å?‘å? ç‚ºæ²’æ?‰è·¨å±?
// inv_scale??ç?šå·®30?ç?„å?é?Œï?Œç¹¼çºŒç¶­??å…¨??Ÿå…±?”¨ä¸??‹å?¼å³?¯ï¼ˆè??
// generate_rmsnorm_const_tables.py??„bit-widthæª¢æŸ¥çµæ?œï?‰ã??
#define RMSNORM_STEP0_M_FRAC     20    // STEP0_M??„å?æ•¸ä½å?ƒæ•¸ï¼ˆæœªè®Šå?•ï??

// POSTè·¯å?‘ï??2026-09-20ä¿®æ­£??ˆï?Œinv_rms_scaled = round(inv_rms <<
// RMSNORM_INV_S_RES_SHIFT)ï¼Œä?ç§»å¾Œfracä»å?RSQ_T_FRAC(20)ä¸­é?”æ¨?…¥?ˆ°
// RMSNORM_POST_INV_RMS_SCALED_FRACï¼ˆè?‹rmsnorm_stage3()è£¡ç?„post_drop_bits
// ?‚£æ®µï?‰ï?Œæ?çµ‚shift = ä¸­é?”æ¨?…¥å¾Œç?™ä?‹ç?„frac + gamma??„fracï¼Œè?ŸPREè·¯å??
// ??Œä?å¥—é?è¼¯ï¼Œä?å?æ˜¯??20 + GAMMA_FRAC?é?™ç¨®??‡è¨­ä½ç§»ä¸é?è¦ç?„å?–ç?„ç?—æ??
// ï¼ˆé‚£?˜¯ç¬¬ä???ˆç?„bugï¼šä?ç§»??–ç„¶ä¸æ?å¤±ç²¾åº¦ï¼Œä?†int_bitsè·Ÿç?è®Šå¤§ï¼Œæ•´é«?
// ä½å?ƒæ•¸??„æ˜¯??ƒæ?ç?†å?Œé¢??„ä?˜æ?•é?ˆï?Œå¯¦æ¸¬Step C'??è¦?76-bitï¼Œå·²ä¿®æ­£ï¼‰ã??
#define RSQ_T_FRAC 20   // å°æ?‰kernel.h??„rsq_t = ap_ufixed<32,12>ï¼Œfrac=32-12
#define RMSNORM_STAGE3_SHIFT_POST (RMSNORM_POST_INV_RMS_SCALED_FRAC + RMSNORM_GAMMA_POST_FRAC)

// ---------------------------------------------------------------------
// ä»»å‹™ Cï¼ˆ2026-11-03ï¼‰ï¼šSTEP0_MODE = 1ï¼ˆæ–¹æ¡ˆ Qï¼šStep0 æŠ˜é€² Linear çš„ INT8 SRQï¼‰
//   Step0 ï¼šq = clamp(round_half_even(acc * M >> M_FRAC), -128, 127)ï¼ŒM = round(s_in*ws/S_out*2^M_FRAC)
//           ï¼ˆèˆ‡ hls/qkv çš„ qkv_step0_srq åŒä¸€æ®µç¨‹å¼ï¼›M è¡¨èˆ‡ M_FRAC åœ¨ rmsnorm_srq_tables.hï¼‰
//   Stage1ï¼šssq = Î£qÂ²ï¼ˆ25 ä½ç„¡è™Ÿï¼Œ1536*128^2 < 2^25ï¼‰ï¼›mean_sq = (ms_t)(ssq * (ms_t)(1/D)) + eps/S_outÂ²ï¼Œ
//           ä¸‹é™ 2^-12ï¼ˆåªåœ¨ mode 1ï¼›èˆŠè¦å‰‡ mean_sq < 1 -> 1 ä¸ç”¨æ–¼ INT8 å–®ä½ï¼‰
//   Stage2ï¼šfast_inv_unit ä¸å‹•
//   Stage3ï¼šy = round(q * inv_raw * Î³ / 2^SHIFT)ï¼ŒSHIFT = RSQ_T_FRAC + GAMMA_POST_FRAC - F_OUT = 20 + 8 - 7 = 21
//           æ¨å°ï¼šy_real = q * inv_rms * Î³ï¼ˆS_out åœ¨ q / sqrt(mean(qÂ²)) ä¸­æ¶ˆæ‰ï¼‰ï¼Œè¼¸å‡º delta24 @ F=7ï¼Œ
//           inv_raw = inv_rms * 2^20ã€Î³_int = Î³ * 2^8 â†’ y_int = q * inv_raw * Î³_int / 2^(20+8-7)ã€‚
//           åªæœ‰ä¸€æ¬¡æ¨å…¥ï¼ˆä¸éœ€è¦ post_drop_bits / ä¸­é€”æ¨å…¥ï¼Œpost_drop_bits = 0ï¼‰ã€‚
//           ä½å¯¬ï¼š|q| â‰¤ 2^7ã€inv_raw < 64 * 2^20 = 2^26ï¼ˆmean_sq â‰¥ 2^-12ï¼‰ã€|Î³_int| < 2^15 â†’ |prod| < 2^48ï¼Œap_int<64> è¶³å¤ ï¼›
//           |y| â‰¤ sqrt(1536) * 128 * 2^7 â‰ˆ 6.4e5 < 2^23ï¼Œdelta24_t ä¸å¯èƒ½æº¢ä½ï¼ˆè¼¸å‡ºä¸é£½å’Œï¼‰ã€‚
// çªè®Šæ¸¬è©¦ï¼ˆé è¨­å…¨é—œï¼‰ï¼š-DRMSNORM_SRQ_MUT_{HALF_UP,NO_CLAMP,NO_EPS,OLD_FLOOR,NO_FLOOR}
// ---------------------------------------------------------------------
#define RMSNORM_POST_F_OUT        RMSNORM_INV_S_RES_SHIFT   // 7
#define RMSNORM_STAGE3_SHIFT_SRQ  (RSQ_T_FRAC + RMSNORM_GAMMA_POST_FRAC - RMSNORM_POST_F_OUT)
#define RMSNORM_SRQ_MS_FLOOR_LOG2 12

// ---------------------------------------------------------------------
// ??‹åˆ¥
// ---------------------------------------------------------------------
typedef ap_int<8>   act8_t;    // INT8 activationï¼ˆpre_lnè¼¸å‡º?matmulè¼¸å…¥ï¼?
typedef ap_int<16>  hid16_t;   // INT16 residual/gamma-tableæ¢ç›®
typedef ap_int<24>  step0_t;   // Step0ä¸­ç¹¼?¼ï?ˆæ?‡ä»¶7ç¯?è¨˜é?„ï??16-bit??ƒåœ¨
                                // Layer 0é£½å?Œï?Œå·²?”¹24-bitï¼Œè?‹redesign docç¬?7ç¯?ï¼?
typedef ap_int<24>  delta24_t; // v6.0 (2026-10-29): post-norm output / residual delta @ F=7 (RMSNORM_INV_S_RES_SHIFT)
typedef ap_int<32>  acc32_t;   // ä¸­é?“ç´¯ä¹˜æš«å­?

// =====================================================================
// Stage0ï¼ˆå?…Post-Norm?”¨ï¼‰ï?šper-channel requantize
// å°æ?‰golden model??„requantize_m_k() / Step0
// =====================================================================
template<int D>
void rmsnorm_step0(
    const acc32_t   matmul_raw[D],          // matmul MACå¾Œç?„å?Ÿå?‹æ•´?•¸
    const int32_t   step0_m[D],             // RMSNORM_STEP0_M_POST[layer]ï¼?
                                              // å­˜plain int32_tï¼ˆä?æ˜¯ap_intï¼‰ï??
                                              // è¦‹ä?‹æ–¹2026-09-20 c-sim?™¼?¾???
                                              // ç·¨è­¯?™¨??åˆ¶èªªæ??
    step0_t          x_uniform[D])
{
#pragma HLS INLINE off
    // 2026-10-18ï¼šRMSNORM_STEP0_M_POST?™å¼µå¸¸æ•¸è¡¨ï??35*1536ï¼‰è?æ ¼ä¸Šæ?“ç??
    // ?”¾URAMï¼Œä?æ˜¯BRAM?”â?”æ?’ä?‹é?™å?‹pragma??‚Vitis HLS??è¨­è¡Œç‚º?˜¯BRAMï¼?
    // ?š¨??—å…¶é¤?8?‹å‘¼?«é»é™¸çºŒå? å…¥ï¼ˆå°¤?…¶q_norm??„Step0è¡¨ç?„å?æ›´å¤§ï?‰ï?ŒBRAM
    // ?”¨??æ?ƒç?šæ?§å?ä¸Šè·³ï¼Œæ?ä»¥å¸¸?•¸è¡¨ä?å¾‹ç?URAMï¼ˆè?‹RMSNorm_Interface_
    // Spec.mdç¬?9.4ç¯???„å®¹??ç²¾ç®—ï??10?‹å‘¼?«é»å…¨?ƒ¨å¸¸æ•¸è¡¨å? ç¸½?ª?? U280
    // URAMç¸½é??2~2.7%ï¼‰ã?‚pragma?ª?ƒ½å¯«åœ¨?‡½å¼ä?œç”¨??Ÿå…§ï¼Œä?èƒ½?? åœ¨header
    // è£¡global const?™£??—å®£??Šå?Œé¢??
// ä»»å‹™ Eï¼ˆ2026-11-04ï¼‰ï¼šROM å¸¸æ•¸è¡¨ä¸å¯ç¶ URAMï¼ˆURAM æ²’æœ‰ bitstream åˆå§‹å€¼ï¼Œä¸Šæ¿æ™‚å…§å®¹ç‚º 0ï¼‰
#pragma HLS BIND_STORAGE variable=step0_m type=ROM_1P impl=BRAM
STEP0_LOOP:
    for (int i = 0; i < D; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS UNROLL factor=1        // ??ˆæ?‚æ­£ç¢ºï?Œä¸¦è¡Œåº¦??™çµ¦ä¹‹å?Œintegrationèª¿æ•´
        ap_int<64> prod = (ap_int<64>)matmul_raw[i] * (ap_int<64>)step0_m[i];
        ap_int<64> rounded = prod + (ap_int<64>)(1 << (RMSNORM_STEP0_M_FRAC - 1));
        ap_int<64> shifted = rounded >> RMSNORM_STEP0_M_FRAC;
        // é£½å?Œåˆ°step0_tç¯„å?ï?ˆæ?‡ä»¶2.1ç¯?ï¼šStep0è¼¸å‡ºä»é?clipï¼ŒStage3è¼¸å‡º
        // ??æ˜¯?Œä?å?šé£½??Œï?Œç?™çµ¦residual addä¹‹å?Œã?ï??
        const ap_int<64> qmax = (1 << (24 - 1)) - 1;
        const ap_int<64> qmin = -(1 << (24 - 1));
        if (shifted > qmax) shifted = qmax;
        if (shifted < qmin) shifted = qmin;
        x_uniform[i] = (step0_t)shifted;
    }
}

// =====================================================================
// rmsnorm_step0_dupï¼šè?Ÿrmsnorm_step0??è¼¯å®Œå…¨ä¸??‡´ï¼Œå·®?ˆ¥?ª?œ¨?–¼requantize
// ç®—å‡ºä¾†ç?„å?¼å?Œæ?‚å¯«?²å…©ä»½è¼¸?‡ºï¼ˆx_uniform_s1/x_uniform_s3ï¼‰ï?Œä?æ˜¯??ˆç?—å‡º
// tmp[]??è?‘ä?æ¬¡ç¨ç«‹ç?„è?‡è£½è¿´å?ˆâ?”â?”é¿??å…©??1536??ƒç? ç?„è¿´??ˆç?Šå? æ??2??
// latencyï¼ˆè??2026-09-22 code review??„æ?ˆèƒ½??†æ?ï?‰ã??
// =====================================================================
template<int D>
void rmsnorm_step0_dup(
    const acc32_t   matmul_raw[D],
    const int32_t   step0_m[D],
    step0_t          x_uniform_s1[D],
    step0_t          x_uniform_s3[D])
{
#pragma HLS INLINE off
    // 2026-10-18ï¼šè?‹rmsnorm_step0()??Œä?è¡Œpragma??„èªª??â?”â?”step0_m?™å¼µ
    // å¸¸æ•¸è¡¨è?æ ¼ä¸Šè?æ”¾URAMï¼Œä?æ˜¯??è¨­??„BRAM??
// ä»»å‹™ Eï¼ˆ2026-11-04ï¼‰ï¼šROM å¸¸æ•¸è¡¨ä¸å¯ç¶ URAMï¼ˆURAM æ²’æœ‰ bitstream åˆå§‹å€¼ï¼Œä¸Šæ¿æ™‚å…§å®¹ç‚º 0ï¼‰
#pragma HLS BIND_STORAGE variable=step0_m type=ROM_1P impl=BRAM
STEP0_DUP_LOOP:
    for (int i = 0; i < D; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS UNROLL factor=1
        ap_int<64> prod = (ap_int<64>)matmul_raw[i] * (ap_int<64>)step0_m[i];
        ap_int<64> rounded = prod + (ap_int<64>)(1 << (RMSNORM_STEP0_M_FRAC - 1));
        ap_int<64> shifted = rounded >> RMSNORM_STEP0_M_FRAC;
        const ap_int<64> qmax = (1 << (24 - 1)) - 1;
        const ap_int<64> qmin = -(1 << (24 - 1));
        if (shifted > qmax) shifted = qmax;
        if (shifted < qmin) shifted = qmin;
        step0_t v = (step0_t)shifted;
        x_uniform_s1[i] = v;
        x_uniform_s3[i] = v;
    }
}

// =====================================================================
// ä»»å‹™ Cï¼šStep0 SRQï¼ˆSTEP0_MODE = 1ï¼‰ã€‚èˆ‡ hls/qkv/rmsnorm_qkv_kernel.h çš„ qkv_step0_srq é€è¡Œç›¸åŒ
// ï¼ˆç„¡æ³•ç›´æ¥ includeï¼šqkv æ¨™é ­åå‘ä¾è³´æœ¬æª”ï¼‰ï¼›tb ç”¨ä»»å‹™ D çš„ tie å–®å…ƒå‘é‡ç¢ºèªå…©è€…é€ä½å…ƒç›¸åŒã€‚
// M è¡¨ç¶ ROM_1P + BRAM çš„ pragma å¯«åœ¨å„ top å…§ï¼ˆä½œç”¨åœ¨å…¨åŸŸè¡¨ä¸Šï¼›URAM æ²’æœ‰ bitstream åˆå§‹å€¼ï¼‰ã€‚
// =====================================================================
template <int M_FRAC>
static inline ap_int<8> rmsnorm_step0_srq_q(acc32_t mac, int32_t m)
{
#pragma HLS INLINE
    const ap_int<64> prod = (ap_int<64>)mac * (ap_int<64>)m;
    ap_int<64> fl = prod >> M_FRAC;                         // floor
    const ap_uint<M_FRAC> rem = prod.range(M_FRAC - 1, 0);
    const ap_uint<M_FRAC> half = ap_uint<M_FRAC>(1) << (M_FRAC - 1);
#ifdef RMSNORM_SRQ_MUT_HALF_UP
    const bool up = (rem >= half);
#else
    const bool up = (rem > half) || (rem == half && fl[0]);
#endif
    if (up) fl += 1;
#ifndef RMSNORM_SRQ_MUT_NO_CLAMP
    if (fl > 127)  fl = 127;
    if (fl < -128) fl = -128;
#endif
    return (ap_int<8>)fl;
}

template<int D, int M_FRAC>
void rmsnorm_step0_srq_dup(
    const acc32_t   matmul_raw[D],
    const int32_t   step0_m[D],
    step0_t          x_uniform_s1[D],
    step0_t          x_uniform_s3[D])
{
#pragma HLS INLINE off
    static_assert(M_FRAC >= 1 && M_FRAC <= 40, "SRQ M_FRAC out of range");
STEP0_SRQ_LOOP:
    for (int i = 0; i < D; i++) {
#pragma HLS PIPELINE II=1
        const step0_t v = (step0_t)rmsnorm_step0_srq_q<M_FRAC>(matmul_raw[i], step0_m[i]);
        x_uniform_s1[i] = v;
        x_uniform_s3[i] = v;
    }
}

// =====================================================================
// Stage1ï¼šsum of squares
// =====================================================================
// ä»»å‹™ Cï¼šStage1 mode 1ï¼ˆè¼¸å…¥ç‚º INT8 qï¼Œå­˜åœ¨ step0_t è£¡ï¼‰
template<int D, typename IN_T>
ms_t rmsnorm_stage1_srq(const IN_T x[D], uint32_t eps_raw)
{
#pragma HLS INLINE
    ap_uint<25> ssq = 0;                                   // 1536 * 128^2 = 2^24.6
STAGE1_SRQ_LOOP:
    for (int i = 0; i < D; i++) {
#pragma HLS PIPELINE II=1
        const ap_int<8> q = (ap_int<8>)x[i];
        ssq += (ap_uint<15>)(q * q);                       // (-128)^2 = 2^14
    }
    const ms_t inv_d = (ms_t)(1.0 / D);                    // èˆ‡ mode 0 åŒä¸€å€‹ inv_d
    ms_t mean_sq = (ms_t)((ssq_t)ssq * inv_d);
#ifndef RMSNORM_SRQ_MUT_NO_EPS
    ms_t eps_c = 0;
    eps_c.range(31, 0) = eps_raw;
    mean_sq += eps_c;
#endif
#if defined(RMSNORM_SRQ_MUT_OLD_FLOOR)
    if (mean_sq < (ms_t)1.0) mean_sq = (ms_t)1.0;
#elif !defined(RMSNORM_SRQ_MUT_NO_FLOOR)
    const ms_t MS_FLOOR = (ms_t)(1.0 / (1 << RMSNORM_SRQ_MS_FLOOR_LOG2));
    if (mean_sq < MS_FLOOR) mean_sq = MS_FLOOR;
#endif
    return mean_sq;
}

template<int D, typename IN_T, int STEP0_MODE = 0>
ms_t rmsnorm_stage1(const IN_T x[D], uint32_t eps_raw = 0)
{
#pragma HLS INLINE off
    if (STEP0_MODE == 1) return rmsnorm_stage1_srq<D, IN_T>(x, eps_raw);
    ssq_t ssq = 0;   // ap_ufixed<64,42>ï¼Œè?‹kernel.h
STAGE1_LOOP:
    for (int i = 0; i < D; i++) {
#pragma HLS PIPELINE II=1
        ap_int<48> sq = (ap_int<48>)x[i] * (ap_int<48>)x[i];
        ssq += (ssq_t)sq;
    }
    // mean(x^2) = ssq / Dï¼›D?˜¯compile-timeå¸¸æ•¸ï¼Œé™¤æ³•åœ¨ç¶œå?ˆæ?Ÿå°±?˜¯ä¹˜ä??
    // 1/D?™å?‹å¸¸?•¸ï¼ˆä?æ˜¯runtime?™¤æ³•å™¨ï¼‰ï?ŒHLSå°ã?Œé™¤ä»¥compile-timeå¸¸æ•¸??
    // ?šå¸¸?ƒ½?‡ª??•å„ª??–æ?ä?˜æ?•ï?Œä?†ä?éšªèµ·è?‹é?™è£¡??å¯«??ä?˜æ?•ï?Œä?ä?è³´å·¥å…·?„ª???
    const ms_t inv_d = (ms_t)(1.0 / D);
    ms_t mean_sq = (ms_t)(ssq * inv_d);
    // epsilonç°¡å?–ï?šclampä¸‹é?ï?ˆæ?‡ä»¶2.1ç¯?ï¼‰ï?Œé¿??é™¤ä»¥é›¶
    if (mean_sq < (ms_t)1.0) mean_sq = (ms_t)1.0;
    return mean_sq;
}

// =====================================================================
// Stage2ï¼šrsqrtï¼Œå‘¼?«?…¨ç³»çµ±?…±?”¨??„fast_inv_unit
// =====================================================================
inline rsq_t rmsnorm_stage2(ms_t mean_sq)
{
#pragma HLS INLINE off
    return fast_inv_unit<ms_t, rsq_t>(mean_sq, /*mode_recip=*/false);
}

// =====================================================================
// Stage3ï¼šä?˜gamma?å?é?Šè¼¸?‡ºscale
// ä¾is_post_norm??†å…©æ¢è·¯å¾‘ï?ˆå?æ?‰golden model rmsnorm_call()??„åˆ¤æº–ï?‰ï??
//   Pre-Norm ï¼šinv_rms_scaled = round(inv_rms * INV_GATE_UP_SCALE[layer])
//              ï¼ˆä?˜æ?? + ä¸­é?”æ¨?…¥çª„å?–ï?Œè?‹ä?‹æ–¹è©³ç´°è¨»è§£?”â?”é?™æ˜¯?–¹æ¡?2?–°å¢?
//              ??„æ­¥é©Ÿï?Œç”¨ä¾†é¿??Stage3å¾Œç?Œä?˜æ?•é?ˆç?†ä?å?ƒï??
//   Post-Normï¼šinv_rms_scaled = round(inv_rms << RMSNORM_INV_S_RES_SHIFT)
//              ï¼ˆä?ç§» + ä¸­é?”æ¨?…¥çª„å?–ï??
//              ?? ï?? 2026-09-20ä¿®æ­£ï¼šç¬¬ä¸???ˆä»¥?‚º?Œä?ç§»ä¸æ”¹è®Šfracï¼Œä?é?è¦?
//              ä¸­é?”æ¨?…¥?ï?Œä?†å¯¦æ¸¬Step C'ï¼ˆx_uniform x inv_rms_scaled x
//              gamma_postï¼‰é?è¦?76-bitï¼Œè?…é?ap_int<64>?”â?”ä?ç§»??–ç„¶ä¸æ?å¤±
//              ç²¾åº¦ï¼Œä?†æ?ƒæ?Šinv_rms_scaled??„ç¸½ä½å?ƒæ•¸ï¼ˆint_bits+fracï¼?
//              è¶Šæ?è?Šå¤§ï¼Œå?Œé¢ä¹˜æ?•é?ˆä?æ¨???ƒç?†ã?‚Post-Normä¹Ÿé?è¦è?ŸPre-Norm
//              å°ç¨±?œ°??’å…¥ä¸­é?”æ¨?…¥ï¼Œæ?Šfracå¾RSQ_T_FRAC(20)??åˆ°
//              RMSNORM_POST_INV_RMS_SCALED_FRACï¼Œæ?èƒ½?½?œ¨ap_int<64>?…§
//              ï¼ˆè?‹generate_rmsnorm_const_tables.py??„ä?å?ƒå¯¬åº¦æª¢?Ÿ¥ï¼‰ã??
//
// ?? ï?? inv_rmsï¼ˆap_ufixedé¡å?‹ï?‰è?‰æ?ap_int??‚ï?ŒVitis HLS??„è?‰æ?›æ˜¯?Œæ•¸??
// ä¿ç?™ã?ï?ˆvalue-preservingï¼‰ï?Œä?æ˜¯bit pattern reinterpret?”â?”ç›´?¥
// (ap_int<N>)ä¸??‹å?æ•¸?¼ç?„ap_ufixed??ƒæ?Šå?æ•¸?ƒ¨??†æ¨?»??æ•´?•¸ï¼Œç?‰æ–¼???
// ç²¾åº¦ä¸Ÿå?‰ã?‚ä?‹é¢?”¨.range()??ç¢º??–å‡ºåº•å±¤bit patternï¼Œç•¶??ã?Œå·²ç¶“éš±?«
// RSQ_T_FRAC?‹å?æ•¸ä½å?ƒç?„scaled integer?ä?†è?•ç?†ï?Œé?™æ˜¯?™æ¬¡ä¿®æ­£???
// ?¦ä¸??‹é?œéµé»ï?ˆä?æ˜¯?ª??‰ä?å?ƒé?ç?—ä?å? ï?Œcastèªæ?æœ¬èº«ä?Ÿè?ä¿®å°ï?‰ã??
// =====================================================================
template<int D, bool IS_POST_NORM, bool HAS_GAMMA, typename OUT_T, int STEP0_MODE = 0,
         typename STORE_T = OUT_T>   // 2026-11-28: y_out storage type (#8 uses ap_int<32> sign-extended; default = OUT_T)
void rmsnorm_stage3(
    const step0_t x_uniform[D],      // Stage1??„è¼¸?…¥ä¾†æ?ï?ˆPost-Norm: Step0
                                       // è¼¸å‡ºï¼›Pre-Norm: residual?›´?¥?²ä?†ï??
                                       // ?‘¼?«ç«¯è? è²¬å¡é?²å?Œä??‹buffer??‹åˆ¥ï¼?
    rsq_t         inv_rms,
    int           layer_idx,
    const int16_t gamma_table[35][D],       // GAMMA_PRE ??? GAMMA_POSTï¼?
                                              // å­˜plain int16_tï¼ˆä?æ˜¯
                                              // ap_intï¼‰ï?Œè?‹ä?‹æ–¹2026-09-20
                                              // c-sim?™¼?¾??„ç·¨è­¯å™¨??åˆ¶èªªæ??
    STORE_T       y_out[D])
{
#pragma HLS INLINE off
#pragma HLS ARRAY_PARTITION variable=gamma_table cyclic factor=1 dim=2
    // 2026-10-18ï¼šgamma_tableï¼ˆRMSNORM_GAMMA_PRE/POSTï¼?35*1536ï¼‰å?Œæ¨£
    // è¦æ ¼ä¸Šè?æ”¾URAM?”â?”è?‹rmsnorm_step0()??Œä?ä¸»é?Œç?„èªª??ã??
// ä»»å‹™ Eï¼ˆ2026-11-04ï¼‰ï¼šÎ³ æ˜¯ ROM å¸¸æ•¸è¡¨ï¼Œä¸å¯ç¶ URAMã€‚é è¨­ BRAMï¼›-DRMSNORM_GAMMA_LUTROM æ”¹ç¶ LUTï¼ˆåªä½œæ¯”è¼ƒï¼‰
#ifdef RMSNORM_GAMMA_LUTROM
#pragma HLS BIND_STORAGE variable=gamma_table type=ROM_1P impl=LUTRAM
#else
#pragma HLS BIND_STORAGE variable=gamma_table type=ROM_1P impl=BRAM
#endif

    // inv_rms??„raw bit patternï¼ˆfrac=RSQ_T_FRAC=20??„scaled integerï¼‰ï??
    // ?”¨.range()??æ–°è§?è®?bit patternï¼Œä?æ˜¯C-style?•¸?¼è?‰å??
    ap_uint<32> inv_rms_raw = inv_rms.range(31, 0);

    ap_int<64> inv_rms_scaled;
    if (STEP0_MODE == 1) {
        inv_rms_scaled = (ap_int<64>)inv_rms_raw;   // ä»»å‹™ C mode 1ï¼šä¸åšä¸­é€”æ¨å…¥ï¼ˆè¦‹ RMSNORM_STAGE3_SHIFT_SRQï¼‰
    } else if (IS_POST_NORM) {
        // post_feedforward_layernormï¼šs_res?˜¯2??„å†ªæ¬¡ï?Œå·¦ç§»å?é?Šã?ä?é?è¦?
        // ä¹˜æ?•å™¨ï¼Œä?†å·¦ç§»å?Œfracä»æ˜¯RSQ_T_FRAC(20)?int_bitsè®Šå¤§ï¼?
        // ?•´é«”ä?å?ƒæ•¸ä¸?æ¨?è¦ç?„å?–æ?å?å?—é?²å?Œé¢??„ä?˜æ?•é?ˆï?ˆè?‹ä?Šæ–¹2026-09-20
        // ä¿®æ­£èªªæ?ï?‰ã??
        ap_int<64> inv_rms_shifted =
            (ap_int<64>)inv_rms_raw << RMSNORM_INV_S_RES_SHIFT;

        const int post_drop_bits = RSQ_T_FRAC - RMSNORM_POST_INV_RMS_SCALED_FRAC;
        ap_int<64> post_rounded = inv_rms_shifted
                                 + ((ap_int<64>)1 << (post_drop_bits - 1));
        inv_rms_scaled = post_rounded >> post_drop_bits;
    } else {
        // Step Aï¼šinv_rms(frac=RSQ_T_FRAC=20) x inv_scaleï¼ˆfrac=æ¯å±¤
        //         ??„è‡ª??„RMSNORM_INV_GATE_UP_SCALE_FRAC[layer]ï¼Œä?æ˜¯
        //         ?…¨??Ÿå…±?”¨?¼ï?‰ï?Œç”¨64-bitç®—ï?Œé?™ä?æ­¥æœ¬èº«å?‰å…¨ï¼ˆè??
        //         generate_rmsnorm_const_tables.py?°?‡º??„Step A
        //         ä½å?ƒå¯¬åº¦æª¢?Ÿ¥ï¼Œå?–å…¨?ƒ¨35å±¤è£¡??å£ç?„ç?„å?ˆä?åœ¨ap_int<64>?…§ï¼?
        ap_int<16> inv_scale = RMSNORM_INV_GATE_UP_SCALE[layer_idx];
        ap_int<64> inv_rms_scaled_wide =
            (ap_int<64>)inv_rms_raw * (ap_int<64>)inv_scale;

        // Step Bï¼šä¸­?”æ¨?…¥ï¼?2026-09-20ç¬¬ä?‰ç?ˆä¿®æ­?ï¼šdrop_bits?”¹???
        // per-layer?Ÿ¥è¡¨ï?ˆRMSNORM_PRE_DROP_BITS[layer]ï¼‰ï?Œä?æ˜¯compile-
        // timeå¸¸æ•¸?”â?”ç¬¬äºŒç?ˆç”¨?…¨??Ÿå…±?”¨??„drop_bitsï¼Œå?inv_scale?? å?æ–¼
        // ?…¨??Ÿæ?å¤§å?¼ç?„å±¤ï¼ˆä?‹å?‚Layer 0ï¼‰æ?ƒç›´?¥underflow?ˆ°è¼¸å‡º?…¨?ƒ¨
        // ?˜¯0ï¼ˆcos_sim=0.000000ï¼Œä?æ˜¯ç²¾åº¦ä¸‹é?ï?‰ï?Œå·²?”¨golden model
        // å¯¦æ¸¬é©—è?‰é?ï?Œè©³è¦‹rmsnorm_layer_scale_table.h??‹é ­??„èªª??ã??
        const int drop_bits = RMSNORM_PRE_DROP_BITS[layer_idx];
        ap_int<64> rounded = inv_rms_scaled_wide
                            + ((ap_int<64>)1 << (drop_bits - 1));
        inv_rms_scaled = rounded >> drop_bits;
    }

    // 2026-09-20ç¬¬ä?‰ç?ˆä¿®æ­?ï¼šPREè·¯å?‘ç?„æ?çµ‚shift??æ”¹??per-layer?Ÿ¥è¡?
    // ï¼ˆRMSNORM_STAGE3_SHIFT_PRE[layer]ï¼?35?‹å?¼ç?„é™£??—ï?‰ï?Œä?å?æ˜¯?–®ä¸?
    // compile-time #define?”â?”ç?†ç”±è·Ÿä?Šé¢drop_bitsä¸??‡´ï¼Œæ?å±¤???
    // INV_GATE_UP_SCALE_FRACä¸å?Œï?Œæ¨?…¥å¾Œç?™ä?‹ç?„frac?‡ª?„¶ä¹Ÿä?å?Œã??
    // POSTè·¯å?‘ç¶­??compile-timeå¸¸æ•¸ï¼ˆRMSNORM_STAGE3_SHIFT_POSTï¼‰ï??
    // ?? ç‚ºPOSTè·¯å?‘æ?’æ?‰è·¨å±¤inv_scale??ç?šå·®30?ç?„å?é?Œã??
    const int shift = (STEP0_MODE == 1) ? RMSNORM_STAGE3_SHIFT_SRQ :
                      IS_POST_NORM ? RMSNORM_STAGE3_SHIFT_POST
                                     : RMSNORM_STAGE3_SHIFT_PRE[layer_idx];
    // qmax/qmin?›®??æ?’æ?‰å¯¦??›å?—ç”¨?œ¨è¼¸å‡ºä¸Šï?ˆè?‹ä?‹æ–¹è¿´å?ˆè¨»è§?ï¼šStage3ä¾è?æ ¼
    // ?ˆ»??ä?å?šé£½??Œï?‰ï?Œä?ç?™é?™å…©?‹è?Šæ•¸?ª?˜¯?–¹ä¾¿ä?‹å?Œdebug??‚å? assertion?”¨ï¼?
    // ?›®??è‹¥ç·¨è­¯?™¨å°æœªä½¿ç”¨è®Šæ•¸??å‡ºwarningï¼Œå±¬??æ?Ÿè?Œç‚ºï¼Œå¯ä»¥å?ˆæ‹¿??‰æ??
    // ??…é??#ifdef RMSNORM_DEBUG
    const ap_int<64> qmax = ((ap_int<64>)1 << (OUT_T::width - 1)) - 1;
    const ap_int<64> qmin = -((ap_int<64>)1 << (OUT_T::width - 1));

STAGE3_LOOP:
    for (int i = 0; i < D; i++) {
#pragma HLS PIPELINE II=1
        ap_int<64> prod = (ap_int<64>)x_uniform[i] * (ap_int<64>)inv_rms_scaled;
        if (HAS_GAMMA) {
            // v_norm??„ç„¡gamma?‰¹ä¾‹ï?ˆè?‹å ´??ˆCï¼‰åœ¨?™å?‹D=1536??„å¯¦ä¾‹ç”¨ä¸åˆ°ï¼?
            // ä½†HAS_GAMMA??šæ?template boolï¼Œè?“HLS?œ¨ç¶œå?ˆæ?Ÿå°±??Šé?™å?‹ä?˜æ??
            // ????Œgamma_table??„è???–ä?èµ·å‰ª??‰ï?Œä?ç?™ä?‹runtime mux
            prod = prod * (ap_int<64>)gamma_table[layer_idx][i];
        }
        ap_int<64> rounded = prod + ((ap_int<64>)1 << (shift - 1));
        ap_int<64> shifted = rounded >> shift;
        // ??‡ä»¶6ç¯?ï¼šStage3è¼¸å‡º?Œä?å?šé£½??Œï?Œé£½??Œç?™çµ¦residual addä¹‹å?Œã?â?”â??
        // ?™è£¡?ˆ»??ä?clipï¼Œè?“ä?‹æ¸¸residual_add()??„é£½??Œé?è¼¯?˜¯?•´æ¢pipeline
        // ?”¯ä¸???„é£½??Œé?ï?Œé¿??å…©??•éƒ½??šé£½??Œå?è‡´è¡Œç‚ºä¸ä??‡´
        y_out[i] = (STORE_T)(OUT_T)shifted;   // 2026-11-28: truncate to OUT_T (unchanged), then sign-extend to STORE_T
    }
}

// =====================================================================
// Stage0??ç½®ï¼šDATAFLOW canonicalæª¢æŸ¥è¦æ?‚å???Ÿå…§?ª?ƒ½?˜¯?Œå®£??? + ?‡½å¼å‘¼?«?ï??
// ä¸èƒ½?›´?¥?‡º?¾if/forèªå¥?œ¬é«”ï?Œå³ä½¿æ˜¯template bool??†æ”¯?ç?œå?ˆæ?Ÿå°±??ƒè¢«
// æ¶ˆæ?‰â?”â?”æ?Šif/for??è¼¯??…é?²ç¨ç«‹å‡½å¼ï?Œè?“rmsnorm_core??„DATAFLOW????Ÿå…§?ª???
// ?‡½å¼å‘¼?«ï¼ˆè??2026-09-22 code reviewï¼‰ã??
//
// x_uniformè¼¸å‡º??å…©ä»½ï?ˆx_uniform_s1/x_uniform_s3ï¼‰ï?šcanonical DATAFLOW
// è¦å?šå???Ÿå…§æ¯å?‹é™£??—åª?ƒ½??‰ä??‹readerï¼Œä?†x_uniform??Œæ?‚è?é¤µrmsnorm_stage1
// ï¼ˆç?—å¹³?–¹??Œï?‰è?Ÿrmsnorm_stage3ï¼ˆä?˜gamma/inv_rmsï¼‰é?™å…©?‹consumerï¼Œæ˜¯
// fan-outï¼Œæ?ä»¥åœ¨producerç«¯å°±??Šå…§å®¹è?‡è£½?…©ä»½ï?Œå?‹åˆ¥å°æ?‰ä??‹consumer
// ï¼ˆè??2026-09-22 code reviewï¼?"single reader and a single writer"ï¼‰ã??
// =====================================================================
template<int D, bool IS_POST_NORM, typename IN_RAW_T, int STEP0_MODE = 0, int SRQ_M_FRAC = 0>
void rmsnorm_step0_or_copy(
    const IN_RAW_T x_in[D],
    const int32_t  step0_m[D],
    step0_t        x_uniform_s1[D],
    step0_t        x_uniform_s3[D])
{
#pragma HLS INLINE off
    if (IS_POST_NORM) {
        // matmul MAC??Ÿå?‹æ•´?•¸?˜¯acc32_tï¼Œé?™è£¡??‡è¨­x_inå·²ç?“æ˜¯?™å?‹å?‹åˆ¥ï¼?
        // ?‘¼?«ç«?(pre_feedforward_layernorm?‚£æ¢è·¯å¾?)ä¸æ?ƒç”¨?ˆ°?™å?‹å?†æ”¯??
        // ?”¨rmsnorm_step0_dup?œ¨?–®ä¸?è¿´å?ˆè£¡??Œæ?‚ç?—requantize?å¯«?…©ä»½è¼¸?‡ºï¼?
        // ä¸è?å?ˆç?—tmp[]??è?‘ä?æ¬¡ç¨ç«‹è?‡è£½è¿´å?ˆï?ˆé‚£æ¨£latency??ƒç?Šå? æ??2?ï??
        // è¦?2026-09-22 code reviewï¼‰ã??
        if (STEP0_MODE == 1)   // ä»»å‹™ C
            rmsnorm_step0_srq_dup<D, (SRQ_M_FRAC > 0 ? SRQ_M_FRAC : 1)>((const acc32_t*)x_in, step0_m, x_uniform_s1, x_uniform_s3);
        else
        rmsnorm_step0_dup<D>((const acc32_t*)x_in, step0_m, x_uniform_s1, x_uniform_s3);
    } else {
        // Pre-Normï¼šresidual?œ¬èº«å·²?˜¯?–®ä¸?scaleï¼Œä?é?è¦Step0ï¼Œç›´?¥è¤‡è£½
        // ï¼ˆHLS??„if(IS_POST_NORM)?œ¨template boolä¸‹æ˜¯ç¶œå?ˆæ?Ÿå¸¸?•¸??†æ”¯ï¼?
        // ?…©æ¢è·¯å¾‘åª??ƒæ?‰ä?æ¢ç?Ÿç?„è¢«å¯¦ç¾ï¼Œä?æ˜¯runtime ifï¼?
    COPY_LOOP:
        for (int i = 0; i < D; i++) {
#pragma HLS PIPELINE II=1
            step0_t v = (step0_t)x_in[i];
            x_uniform_s1[i] = v;
            x_uniform_s3[i] = v;
        }
    }
}

// =====================================================================
// ??‚å±¤ï¼šrmsnorm_core<D, IS_POST_NORM, HAS_GAMMA>
// å°æ?‰golden model??„rmsnorm_call()ï¼Œæ?ŠStep0/Stage1/2/3ä¸²èµ·ä¾?
// =====================================================================
template<int D, bool IS_POST_NORM, bool HAS_GAMMA, typename IN_RAW_T, typename OUT_T,
         int STEP0_MODE = 0, int SRQ_M_FRAC = 0,   // ä»»å‹™ Cï¼šmode 1 = SRQï¼›é è¨­ 0 = èˆŠè¡Œç‚º
         typename STORE_T = OUT_T>                  // 2026-11-28ï¼šy_out å­˜æ”¾å‹åˆ¥ï¼Œè¦‹ rmsnorm_stage3
void rmsnorm_core(
    const IN_RAW_T   x_in[D],               // Pre-Norm: residual INT16
                                              // Post-Norm: matmul MAC??Ÿå?‹æ•´?•¸
    const int32_t    step0_m[D],            // ??…Post-Norm?”¨ï¼ŒPre-Norm?‚³nullptr
    int              layer_idx,
    const int16_t    gamma_table[35][D],
    STORE_T          y_out[D],
    uint32_t         eps_raw = 0)          // ä»»å‹™ Cï¼šmode 1 çš„ eps/S_out^2ï¼ˆms_t åŸå§‹æ•´æ•¸ï¼ŒF=24ï¼‰
{
#pragma HLS DATAFLOW

    step0_t x_uniform_s1[D];
    step0_t x_uniform_s3[D];
#pragma HLS ARRAY_PARTITION variable=x_uniform_s1 cyclic factor=1 dim=1
#pragma HLS ARRAY_PARTITION variable=x_uniform_s3 cyclic factor=1 dim=1
#pragma HLS BIND_STORAGE variable=x_uniform_s1 type=RAM_2P impl=BRAM
#pragma HLS BIND_STORAGE variable=x_uniform_s3 type=RAM_2P impl=BRAM

    rmsnorm_step0_or_copy<D, IS_POST_NORM, IN_RAW_T, STEP0_MODE, SRQ_M_FRAC>(x_in, step0_m, x_uniform_s1, x_uniform_s3);

    ms_t mean_sq = rmsnorm_stage1<D, step0_t, STEP0_MODE>(x_uniform_s1, eps_raw);
    rsq_t inv_rms = rmsnorm_stage2(mean_sq);
    rmsnorm_stage3<D, IS_POST_NORM, HAS_GAMMA, OUT_T, STEP0_MODE, STORE_T>(
        x_uniform_s3, inv_rms, layer_idx, gamma_table, y_out);
}

// =====================================================================
// ?…©?‹å…·??å¯¦ä¾‹ï?ˆçµ¦MLP.cpp/top function?‘¼?«ï¼Œä?è?ç›´?¥?‘¼?«ä¸Šé¢??„templateï¼?
//
// ?™è£¡?ª??™å®£??Šï?Œæœ¬é«”æ¬?ˆ°rmsnorm_hls.cpp?”â?”å? ç‚º?™å…©?‹å‡½å¼å·²ç¶“æ‹¿??‰inline
// ï¼ˆè?‹synthesis??æ®µ"Top function not found"??„ä¿®æ³•ï?‰ï?Œheader?‹¥??Œæ?‚è¢«
// rmsnorm_hls.cppï¼ˆdesign fileï¼‰è?Ÿtb_rmsnorm.cppï¼ˆtestbenchï¼Œä??
// #include?™ä»½headerä¾†å‘¼?«å®ƒå?‘ï?‰å?„è‡ªincludeï¼Œå°±??ƒå?„ç·¨?‡ºä¸?ä»½é?inline
// ?‡½å¼æœ¬é«”ï?Œco-simulation??çµdesign/testbench?…©??Šobjectæª”æ?‚å°±??ƒæ?æ??
// multiple definition?‚åª??™å®£??Šã?æœ¬é«”åª?œ¨rmsnorm_hls.cppå®šç¾©ä¸?æ¬¡ï?Œæ??
// ä¸æ?ƒé?è?‡ï?ˆè??2026-10-13 code reviewï¼‰ã??
// =====================================================================

// extern "C"ï¼šv++/XRT?”¨ç¬¦è?Ÿå?ç¨±?‰¾kernelï¼ŒC++??è¨­name mangling??ƒæ??
// ?™å…©?‹top function??„ç¬¦??Ÿæ”¹??ï?Œå?è?æ?XCLBIN kernel??‚å?ä?èµ·ä¾†ï?Œè??
// MLP.cpp??„top function?…£ä¾‹ä??‡´ï¼Œçµ±ä¸??”¨extern "C" linkage??
extern "C" {
void pre_feedforward_layernorm_hls(
    const hid16_t residual_in[1536],
    int           layer_idx,
    act8_t        y_out[1536]);

void post_feedforward_layernorm_hls(
    const acc32_t down_proj_mac_out[1536],
    int           layer_idx,
    delta24_t     y_out[1536]);

// v6.0 skeleton (2026-10-29): same rmsnorm_core, tables in rmsnorm_post_attn_ple_table.h
void post_attention_layernorm_hls(
    const acc32_t o_proj_mac_out[1536],
    int           layer_idx,
    delta24_t     y_out[1536]);

// 2026-11-28ï¼š#8 çš„ y_out port æ”¹ ap_int<32>ï¼ˆdelta24 å€¼ç¬¦è™Ÿæ“´å±•æˆ int32ï¼›m_axi å° ap_int<24> ä¸ä¿è­‰é«˜ä½ç¬¦è™Ÿæ“´å±•ï¼‰
typedef ap_int<32> delta24_sx32_t;
void post_per_layer_input_norm_hls(
    const acc32_t   per_layer_proj_mac_out[1536],
    int             layer_idx,
    delta24_sx32_t  y_out[1536]);
}

#endif // RMSNORM_KERNEL_H
