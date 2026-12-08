# AUC1 tại epoch đạt đỉnh và hai epoch liền kề

Các đường dẫn code và lệnh chạy trong tài liệu được tính từ gốc repository. Log đã lưu nằm trong [logs/](../../logs/); xem [mục lục báo cáo](../README.md).

Cập nhật từ log local ngày 2026-09-09. Không gồm Dual-K.

## Quy ước

- Mỗi hàng là một lần train; không lấy số của phương pháp khác để so chéo.
- e là epoch chứa AUC1 lớn nhất của lần train. Nếu bằng nhau, lấy epoch đầu tiên.
- Điểm của mỗi epoch là AUC1 **cao nhất trong epoch đó**, không phải trung bình
  hoặc lần đánh giá cuối epoch. Cả 20 log dưới đây đều có 10 epoch, mỗi epoch
  có 12 lần đánh giá AUC1, tổng cộng 120 lần/log.
- Ba cột điểm có đơn vị %. Hai cột chênh có đơn vị **điểm phần trăm**:
  `Chênh trước = điểm(e) - điểm(e-1)`;
  `Chênh sau = điểm(e) - điểm(e+1)`.
- `—` là chưa có epoch tương ứng; không thay bằng 0 hoặc bằng epoch khác.
- Không có dòng `checkpoint_resumed` trong các log này. Log baseline cũ không
  có header cấu hình nên không thể xác nhận toàn bộ tham số chỉ từ log.
- Hai độ chênh cùng lớn biểu thị đỉnh nhô cao so với cả hai hàng xóm. Nếu cần
  một con số đại diện, dùng `min(Chênh trước, Chênh sau)`; chỉ tính khi đủ hai bên.
  Không tự đặt ngưỡng "cao hơn hẳn" hoặc coi ba epoch là bằng chứng đã hội tụ.
- Độ chênh được tính trên số gốc rồi làm tròn 4 chữ số thập phân.

## Top-K và các phương pháp làm trơn

| Phương pháp | Epoch đỉnh e | Epoch e−1 | Đỉnh tại e | Epoch e+1 | Chênh trước | Chênh sau |
|---|---:|---:|---:|---:|---:|---:|
| Baseline gốc | 2 | 85.7950 | 87.1721 | 87.0854 | 1.3771 | 0.0868 |
| Top-K mềm, nhiệt độ cố định | 6 | 87.6674 | 87.9186 | 87.7826 | 0.2512 | 0.1360 |
| Top-K mềm, nhiệt độ A giảm 2 → 1 | 10 | 87.5051 | 87.5173 | — | 0.0122 | — |
| Top-K nhiều mức K | 9 | 87.5649 | 87.5770 | 87.5753 | 0.0121 | 0.0017 |
| Chọn snippet thích nghi | 10 | 87.5232 | 87.5305 | — | 0.0073 | — |
| Top-K liên tiếp trên C và A, không Conv1D | 10 | 87.4421 | 87.4584 | — | 0.0163 | — |
| A liên tiếp + Conv1D k3 | 8 | 87.6358 | 87.7113 | 87.7063 | 0.0755 | 0.0050 |
| C Conv1D k3 + A liên tiếp Conv1D k3 | 5 | 87.3190 | 87.7132 | 87.6532 | 0.3942 | 0.0600 |
| C và A liên tiếp + Conv1D k3 | 10 | 87.8424 | 87.8478 | — | 0.0054 | — |
| Loss làm trơn chỉ trên A | 10 | 87.8325 | 87.8428 | — | 0.0103 | — |
| Top-K mềm + loss làm trơn A | 10 | 87.6238 | 87.6296 | — | 0.0058 | — |
| A liên tiếp Conv1D k3 + loss làm trơn A | 8 | 87.3176 | 87.3506 | 87.3484 | 0.0330 | 0.0022 |
| Đoạn liên tiếp có trọng số (lịch sử) | 5 | 87.3592 | 87.7259 | 87.4495 | 0.3667 | 0.2764 |
| A liên tiếp từ epoch 6 (lịch sử) | 9 | 87.4317 | 87.4660 | 87.4519 | 0.0343 | 0.0141 |
| A liên tiếp + Conv1D k3 từ epoch 6 (lịch sử) | 8 | 87.6636 | 87.6915 | 87.6880 | 0.0279 | 0.0035 |

## Các lần train dùng đại diện lớp

Top-K trong tên đại diện lớp là cách tổng hợp mô tả để tạo đại diện lớp, không
đồng nghĩa với Soft Top-K snippet của nhóm trên. Log [ucf_prototype.txt](../../logs/ucf_prototype.txt) không
ghi đường dẫn cache nên không gán chắc chắn cách tổng hợp cụ thể cho hàng đó.

| Phương pháp | Epoch đỉnh e | Epoch e−1 | Đỉnh tại e | Epoch e+1 | Chênh trước | Chênh sau |
|---|---:|---:|---:|---:|---:|---:|
| Đại diện lớp — cấu hình ban đầu | 5 | 86.6684 | 86.8945 | 86.8478 | 0.2261 | 0.0467 |
| Đại diện lớp — trung bình Top-5 mô tả | 4 | 86.8322 | 86.8865 | 86.8448 | 0.0543 | 0.0417 |
| Đại diện lớp — trung bình mô tả đa dạng | 10 | 86.6386 | 86.6469 | — | 0.0083 | — |
| Đại diện lớp — Top-K mô tả có trọng số | 4 | 86.8898 | 86.9457 | 86.8996 | 0.0559 | 0.0461 |
| Đại diện lớp — mô tả đa dạng có trọng số | 4 | 86.7740 | 86.9321 | 86.8548 | 0.1581 | 0.0773 |

## Log nguồn

Các đường dẫn dưới đây tính từ thư mục gốc repo `VadCLIP`.

| Phương pháp | File log |
|---|---|
| Baseline gốc | [ucf_mean.txt](../../logs/ucf_mean.txt) |
| Top-K mềm, nhiệt độ cố định | [ucf_soft.txt](../../logs/ucf_soft.txt) |
| Top-K mềm, nhiệt độ A giảm 2 → 1 | [ucf_soft_a_tau_2to1.txt](../../logs/ucf_soft_a_tau_2to1.txt) |
| Top-K nhiều mức K | [ucf_multi_k.txt](../../logs/ucf_multi_k.txt) |
| Chọn snippet thích nghi | [ucf_ais.txt](../../logs/ucf_ais.txt) |
| Top-K liên tiếp trên C và A, không Conv1D | [ucf_hard_contiguous_both.txt](../../logs/ucf_hard_contiguous_both.txt) |
| A liên tiếp + Conv1D k3 | [ucf_segment_conv1d_k3.txt](../../logs/ucf_segment_conv1d_k3.txt) |
| C Conv1D k3 + A liên tiếp Conv1D k3 | [ucf_ca_conv1d_k3.txt](../../logs/ucf_ca_conv1d_k3.txt) |
| C và A liên tiếp + Conv1D k3 | [ucf_contiguous_conv1d_k3_both.txt](../../logs/ucf_contiguous_conv1d_k3_both.txt) |
| Loss làm trơn chỉ trên A | [smooth_a_only.txt](../../logs/smooth_a_only.txt) |
| Top-K mềm + loss làm trơn A | [ucf_soft_smooth_a.txt](../../logs/ucf_soft_smooth_a.txt) |
| A liên tiếp Conv1D k3 + loss làm trơn A | [segment_conv3_smooth_a.txt](../../logs/segment_conv3_smooth_a.txt) |
| Đoạn liên tiếp có trọng số (lịch sử) | [t1_weighted_temporal.txt](../../logs/t1_weighted_temporal.txt) |
| A liên tiếp từ epoch 6 (lịch sử) | [t2_temporal_start6.txt](../../logs/t2_temporal_start6.txt) |
| A liên tiếp + Conv1D k3 từ epoch 6 (lịch sử) | [ucf_temporal_k_log.txt](../../logs/ucf_temporal_k_log.txt) |
| Đại diện lớp — cấu hình ban đầu | [ucf_prototype.txt](../../logs/ucf_prototype.txt) |
| Đại diện lớp — trung bình Top-5 mô tả | [ucf_prototype_top_5.txt](../../logs/ucf_prototype_top_5.txt) |
| Đại diện lớp — trung bình mô tả đa dạng | [ucf_prototype_diverse.txt](../../logs/ucf_prototype_diverse.txt) |
| Đại diện lớp — Top-K mô tả có trọng số | [ucf_prototype_weighted_top_k.txt](../../logs/ucf_prototype_weighted_top_k.txt) |
| Đại diện lớp — mô tả đa dạng có trọng số | [ucf_prototype_diverse_weighted_topk.txt](../../logs/ucf_prototype_diverse_weighted_topk.txt) |

Log mới nhất là [ucf_soft_a_tau_2to1.txt](../../logs/ucf_soft_a_tau_2to1.txt), thời gian sửa file local
2026-09-09 21:08:58; timestamp trong log từ 09:55:12 đến 12:02:30 ngày
2026-09-09 (log không ghi múi giờ). Header xác nhận lịch A tuyến tính từ 2 xuống
1 trong epoch 1–4; C cố định 1; không Conv1D, segment hoặc loss làm trơn.

Không tính [a0_top1.txt](../../logs/a0_top1.txt) đến [a4_diverse_weighted_topk.txt](../../logs/a4_diverse_weighted_topk.txt) là các lần train
bổ sung: đây là metadata tạo đại diện lớp, không chứa đánh giá AUC1 theo epoch.
Các hàng lịch sử chỉ là số liệu tham khảo từ log, không xác nhận chúng chạy
cùng phiên bản code/evaluator với các thí nghiệm mới.
