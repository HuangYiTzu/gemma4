// =====================================================================
// rmsnorm_types.h — RMSNorm 共用型別（原 hls/common/kernel.h stub，2026-11-03 改名）
// =====================================================================
// RMSNorm 相關檔案（rmsnorm_kernel.h、G1、q/k/v_norm）只需要 ms_t / ssq_t / rsq_t
// 這三個型別，不再 include MLP 的 kernel.h。型別名稱與位寬與改名前完全相同
// （已和 MLP 端 kernel.h 的同名 typedef 對齊，見 hls/rmsnorm/stage3_bitwidth_review.md）。
// 刪除了未使用且過時的 hid_t（Q7.8；實際 residual 寬度以 rmsnorm_kernel.h 的 hid16_t / delta24_t 為準）。
// 改名前的原檔備份：hls/rmsnorm/legacy_20261103/kernel.h（SHA256 見同資料夾 SHA256SUMS）。
// =====================================================================

#ifndef RMSNORM_TYPES_H
#define RMSNORM_TYPES_H

#include <ap_fixed.h>

// Stage1輸出、Stage2輸入：mean(x^2)
typedef ap_ufixed<56, 32, AP_RND> ms_t;

// Stage1內部的平方和累加器
typedef ap_ufixed<64, 42> ssq_t;

// Stage2輸出：1/sqrt(mean_sq)
typedef ap_ufixed<32, 12> rsq_t;


#endif // RMSNORM_TYPES_H
