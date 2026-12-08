# Nhận xét log Ranking Margin trên Temporal-A/R

Ngày phân tích: 09/11/2026. Log mới:
[ranking_margin.txt](../../logs/ranking_margin.txt). Đối chứng lịch sử:
[segment_a_conv3_smooth_a.txt](../../logs/segment_a_conv3_smooth_a.txt).

**Kết quả chính:** run hoàn tất, nhưng Ranking Margin không tạo thêm tín hiệu
học sau warm-up. Cả 120 lần evaluate trùng baseline ở độ chính xác được log.
Đây chưa phải bằng chứng loss mới cải thiện hoặc làm giảm kết quả.

## Cấu hình và tính đầy đủ

- Seed 234, 10 epoch, 125 batch/epoch, AMP tắt, accumulation=1.
- C giữ Hard Top-K gốc. A dùng đoạn Top-K liên tiếp, mean Conv1D k3 và
  TV-A=0,05 từ epoch 1. Evaluator vẫn dùng raw score.
- Ranking dùng `both`, ratio 0,15, margin 0,20, lambda 0,05; epoch 1 warm-up,
  bật từ epoch 2. Không bật background loss, ranking cũ, PCA, Dual-K, AIS hay tail shift.
- Log có 120 evaluation đầy đủ AUC1/AP1, AUC2/AP2 và mAP ở năm IoU.
- Đủ 10 epoch summary và dòng lưu model cuối; không thấy Traceback, NaN/Inf
  hoặc OOM trong log. GPU model và hash dataset không được ghi nên không xác
  nhận được từ riêng file này.

## Kết quả tại cùng checkpoint best-test AUC1

Cả hai log đều đạt đỉnh AUC1 tại **epoch 8, batch 10**.

| Metric | Baseline R | R + Ranking Margin | Chênh lệch |
| --- | ---: | ---: | ---: |
| AUC1 | 88,1147% | 88,1147% | 0 |
| AP1 | 33,8774% | 33,8774% | 0 |
| AUC2 | 86,1986% | 86,1986% | 0 |
| AP2 | 28,3988% | 28,3988% | 0 |
| Average mAP | 7,82% | 7,82% | 0 |

Đỉnh mAP riêng là 9,34% tại epoch 3/batch 90; đỉnh AUC2 riêng là 86,4594%
tại epoch 8/batch 40. Không gộp chúng thành kết quả của checkpoint best-AUC1.

Đối chiếu theo cùng epoch/batch cho thấy **120/120 evaluation giống nhau**
ở AUC1, AP1, AUC2, AP2, average mAP và từng mAP@IoU. Cả 130 dòng batch
được in cũng giống ở loss tổng, loss1/2/3, TV-A, weighted TV-A và LR.
Đây là so sánh giá trị được ghi, không phải đối chiếu tensor checkpoint.

## Vì sao loss không tác động

Code nguồn [ranking_margin_loss](../../experiments/topk_variants/finetune_margin_loss.py)
tính riêng trên mỗi nhánh b thuộc {C,A}:

```text
a_i,b = mean(TopK(score_i,b, max(1, floor(0.15*T_i))))
g_b = mean(a_Abnormal,b) - mean(a_Normal,b)
L_rank,b = max(0, 0.20 - g_b)
L_rank = (L_rank,C + L_rank,A) / 2
L_total = L_R + 0.05 * L_rank
```

Đây là hinge giữa **trung bình hai nhóm video trong batch**, không phải
hinge cho từng cặp video khó hoặc cho từng frame. K phụ không thay K/segment
của task C/A.

| Epoch | Gap trung bình hai nhánh và các batch | Avg ranking loss | Avg violation |
| --- | ---: | ---: | ---: |
| 1 | Không đo trong warm-up | 0 | 0 |
| 2 | 0,840527 | 0 | 0 |
| 3 | 0,864138 | 0 | 0 |
| 4 | 0,892095 | 0 | 0 |
| 5 | 0,922600 | 0 | 0 |
| 6 | 0,925686 | 0 | 0 |
| 7 | 0,924909 | 0 | 0 |
| 8 | 0,922622 | 0 | 0 |
| 9 | 0,919806 | 0 | 0 |
| 10 | 0,919381 | 0 | 0 |

Trong 117 dòng batch được in sau warm-up, gap trung bình C/A nằm trong
[0,750462; 0,957681], loss và violation luôn 0. Epoch summary bao phủ cả
**1.125 batch** của epoch 2–10 cũng ghi loss/weighted loss/violation bằng 0.
Số video đủ điều kiện trung bình là 128 mỗi batch, nên không phải loss bị
bỏ qua vì thiếu nhóm Normal/Abnormal.

Gap trong bảng là trung bình hai nhánh; chỉ gap trung bình cao hơn margin
chưa đủ suy ra cả hai loss bằng 0. Ở đây violation được tính riêng từng nhánh
rồi trung bình, luôn bằng 0 trong cả thống kê epoch. Kết hợp với loss bằng 0,
điều này cho thấy các ràng buộc nhóm đã được thỏa từ khi loss được bật.
Hinge ở vùng này không tạo gradient để cập nhật model. Kết quả trùng baseline
phù hợp với cơ chế đó; đây không phải dấu hiệu nhánh chưa được gọi.

## Nhận xét và bước thử tiếp

1. Baseline R được giữ đúng về cấu hình và diễn biến metric. Lần chạy này
   tái hiện mốc 88,1147%; chưa có cải thiện từ Ranking Margin.
2. Ràng buộc batch-mean margin=0,20 quá dễ đối với model sau epoch warm-up.
   Tăng lambda đơn thuần không giải quyết: lambda nhân loss 0 vẫn bằng 0.
3. Score video train tách nhóm tốt không đảm bảo định vị frame tốt. Loss
   hiện tại không phạt trực tiếp background còn score cao trong video Abnormal,
   cũng không ép mọi cặp video khó đạt margin.
4. Thí nghiệm R2 Background Separation sẵn có kiểm tra một câu hỏi khác:
   tách high-score và low-score trong cùng video Abnormal. Khi chạy cần xem
   loss/gap/violation có hoạt động rồi mới đánh giá AUC/AP/mAP. Chưa có log R2
   mới để kết luận hiệu quả.
5. Nếu tiếp tục nghiên cứu ranking, thay cách chọn cặp/nhóm khó là một
   ablation riêng; không đổi ngầm công thức nguồn hoặc ghép đồng thời nhiều loss.
   Tham số thử tiếp nên dựa trên thống kê train/validation, tránh chọn theo test.

Các số trên dùng protocol best-test đang có, không phải đánh giá trên validation
độc lập. Chưa sửa code huấn luyện, notebook, `src/` hoặc code Finetune trong
lượt phân tích này.

Dữ liệu thống kê đã lưu tại
[ranking_margin_analysis_20261109.json](../../outputs/kaggle_transfer/ranking_margin_analysis_20261109.json).
