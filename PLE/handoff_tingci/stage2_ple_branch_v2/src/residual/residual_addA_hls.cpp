#include "residual_kernel.h"

// 兩段式residual的A段（2026-11-03）：acc2 = r_in + attn + mlp（Add①②），輸出寬tap。
// 任務 K（2026-11-10）：has_mlp = 0 時 mlp 不計入，tap_out = acc1 = r_in + attn（Add①，給 pre_feedforward）；
// has_mlp = 1 與加旗標前逐位元相同。has_mlp = 0 時 mlp 仍會被讀（維持 burst），指標必須是合法位址，內容不影響結果。
// tap_out同時是PLE gate的輸入（INT8 requantize與夾位由PLE側做）與B段的acc2輸入；
// 緩衝在外部，本kernel無狀態。沒有乘法、沒有M表。
// tap_out：值為acc2_t（26-bit），port 型別為 tap32_t（ap_int<32>，符號擴展的 int32，2026-11-28）。
extern "C" {

void residual_addA(
    const hid16_t   r_in[1536],
    const delta24_t attn[1536],
    const delta24_t mlp[1536],
    int             has_mlp,
    tap32_t         tap_out[1536])
{
#pragma HLS INTERFACE m_axi port=r_in    offset=slave bundle=gmemA0 depth=1536
#pragma HLS INTERFACE m_axi port=attn    offset=slave bundle=gmemA1 depth=1536
#pragma HLS INTERFACE m_axi port=mlp     offset=slave bundle=gmemA2 depth=1536
#pragma HLS INTERFACE m_axi port=tap_out offset=slave bundle=gmemA3 depth=1536
#pragma HLS INTERFACE s_axilite port=return

    // 2026-11-28：tap_out port 改 ap_int<32>（tap32_t），由 acc2_t 明確符號擴展後寫出。
    // 原因：m_axi 對非 2 的冪位寬（ap_int<26>）的 32-bit 欄位，RTL 不保證高位符號擴展（hw_emu 發現，C-sim 看不到）。
    residual_addA_core<1536, tap32_t>(r_in, attn, mlp, has_mlp != 0, tap_out);
}

}  // extern "C"
