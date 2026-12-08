"""Keep the consolidated report focused on methods; workbook owns results."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / 'reports/topk_variants/BAO_CAO_TONG_HOP_PHUONG_PHAP_TOPK_P100_T4_2026-09-24.md'
EXCEL = 'KET_QUA_TOPK_P100_T4_2026-09-24.xlsx'

def methods_only(text):
    sections = re.split(r'(?=^## )', text, flags=re.M)
    kept = [s for s in sections if re.match(r'## (?:[2-6]|9|10|11)\.', s)]
    mapping = {2:1,3:2,4:3,5:4,6:5,9:6,10:7,11:8}
    body = '\n'.join(kept)
    body = re.sub(r'^(##{1,2}) (\d+)\.', lambda m: f'{m[1]} {mapping[int(m[2])]}.', body, flags=re.M)
    body = body.replace('Luồng đầy đủ của phương pháp A đang tốt nhất trên T4', 'Luồng kết hợp Conv1D + segment + TV trên A')
    body = body.replace('Run 88,1147% dùng TV đồng đều, không phải weighted TV.', 'Cấu hình kết hợp hiện tại dùng TV đồng đều; weighted TV chưa được triển khai trong cấu hình này.')
    body = body.replace('Giữ cấu hình A đạt 88,1147% làm mốc R;', 'Giữ cấu hình Conv1D + segment + TV trên A làm mốc R;')
    body = body.replace('Chưa sửa thuật toán, chưa chạy training và chưa xuất workbook.', 'Chưa sửa thuật toán và chưa chạy training trong lần tổng hợp này.')
    body = body.replace('**Dual-K/prototype:** ghi riêng ở phụ lục.', '**Dual-K/prototype:** số liệu được ghi riêng trong workbook, không ghép vào các cặp rerun Top-K chính.')
    refs = text.split('Tài liệu đầu vào:\n\n', 1)[1].split('\n\nCác số trong báo cáo cũ', 1)[0]
    intro = f'''# Báo cáo tổng hợp phương pháp Top-K

**Ngày tổng hợp: 24/09/2026 · Bộ dữ liệu: UCF-Crime · Phạm vi: phương pháp, cấu hình và ánh xạ code trong repository.**

Tài liệu trình bày baseline, các biến thể Top-K và tổ hợp Conv1D, đoạn liên tiếp, loss làm trơn. Các ví dụ số chỉ minh họa phép tính.

**Kết quả thực nghiệm đã chuyển sang [file Excel đối chiếu P100–T4]({EXCEL})**, gồm kết quả từng run, chênh lệch trước/sau rerun, ghi chú thay đổi, cấu hình và truy vết log. Xem sheet `Doi_chieu` và `Ghi_chu_rerun` để đối chiếu; `Cau_hinh_chung` và `Cau_hinh_run` ghi nguồn và mức độ xác nhận cấu hình.

'''
    return intro + body.rstrip() + '\n\n## 9. Tài liệu tham khảo\n\n' + refs.rstrip() + '\n'

if __name__ == '__main__':
    text = TARGET.read_text(encoding='utf-8')
    if '## 1. Kết quả chính' in text:
        text = methods_only(text)
        TARGET.write_text(text, encoding='utf-8')
    assert '88,1147%' not in text and '87,3506%' not in text
    assert EXCEL in text and '## 9. Tài liệu tham khảo' in text
    assert len(re.findall(r'^## ',text,re.M)) == 9
    for url in re.findall(r'\]\(([^)]+)\)',text):
        if not url.startswith(('http://','https://','#')):
            assert (TARGET.parent/url).exists(), url
    index = ROOT/'reports/README.md'
    t = index.read_text(encoding='utf-8')
    t = t.replace('Báo cáo tổng hợp phương pháp Top-K và đối chiếu P100–T4 (24/09/2026)', 'Báo cáo phương pháp Top-K (24/09/2026)')
    if EXCEL not in t:
        lines = t.splitlines()
        k = next(i for i,s in enumerate(lines) if TARGET.name in s)
        lines.insert(k+1,f'- [Excel kết quả và ghi chú thay đổi P100–T4 (24/09/2026)](topk_variants/{EXCEL})')
        t = '\n'.join(lines)+'\n'
    index.write_text(t,encoding='utf-8')
    print('PASS: methods-only Markdown, workbook link, 9 sections, all links exist')
