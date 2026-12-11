#!/usr/bin/env bash
# 把 large_parts/ 裡切成 45 MB 的大檔合併回原本的位置，並核對 SHA256。
# 用法（在 PLE/ 底下）：bash join_large_files.sh
#   還原 ple_lut/lut_bin/ple_quantized.bin（1,174,405,120 B，PLE LUT）
#        embedding_bin/embed_quantized.bin（100,663,296 B，embedding 的 INT2 碼）
#        ple_fusion/system/merged_v8/merged_pub.xclbin（85,844,377 B，MLP + PLE 合併版 xclbin，v8）
# 已經存在的檔案不會覆蓋（只核對 SHA256）。
set -e
cd "$(dirname "$0")"
while read -r sum path; do
    [ -n "$path" ] || continue
    tag=$(echo "$path" | tr '/' '_')
    if [ -e "$path" ]; then
        echo "已存在，不覆蓋：$path"
    else
        mkdir -p "$(dirname "$path")"
        cat large_parts/"$tag".part?? > "$path.tmp" && mv "$path.tmp" "$path"
        echo "已合併：$path（$(ls large_parts/"$tag".part?? | wc -l) 塊）"
    fi
    got=$(sha256sum "$path" | cut -d' ' -f1)
    if [ "$got" = "$sum" ]; then echo "  SHA256 OK"; else echo "  SHA256 不符！（$got）"; exit 1; fi
done < large_parts/LARGE_FILES.sha256
echo "完成。其他檔案可用 sha256sum -c SHA256SUMS 核對。"
