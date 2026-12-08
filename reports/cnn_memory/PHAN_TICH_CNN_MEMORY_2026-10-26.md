# Phân tích log CNN visual memory — 26/10/2026

## Dữ liệu kiểm tra

- Log mới nhất theo thời gian sửa file: [cnn_memory.txt](../../logs/cnn_memory.txt), 59.987 byte, 551 dòng; thời gian sửa local 26/10/2026 10:11:41.
- Dấu thời gian trong log: 24/10/2026 06:57:32–09:26:52, tổng 2 giờ 29 phút 20 giây. Log không ghi timezone; không tự chuyển các giờ này sang giờ Việt Nam.
- Đã chạy đủ 10 epoch, 125 update/epoch, 1.250 update, 130 lần đánh giá: 12 lần ở batch 10,20,...,120 và một lần ở batch 125 mỗi epoch.
- Không thấy Traceback, OOM, NaN/Inf hoặc dấu hiệu resume trong log. Đây là nhận xét về nội dung log, không phải kiểm tra checkpoint hoặc dữ liệu trên Kaggle.
- Chi tiết máy đọc được và vị trí từng metric: [cnn_memory_analysis_2026-10-26.json](cnn_memory_analysis_2026-10-26.json).

## Cấu hình đã xác nhận

Header ghi seed **234**, `aux_branch=both`, CNN kernel **3**, feature dim **256**, **8 mẫu mỗi bank**, temperature **0.1**, residual scale **0.1**, memory loss weight **0.1**. Nhánh CNN tắt ở epoch 1–2 và bật từ epoch 3, đúng cấu hình `memory_start_epoch=3`.

Dữ liệu: 8.000 Normal + 8.100 Abnormal train clips, 290 test clips, 1.109.888 frame GT. Batch size 64 mỗi loader, batch ghép 128. LR nền/nhánh phụ lần lượt `2e-5 / 2e-4`; giảm ở đầu epoch 5 xuống `2e-6 / 2e-5`, và đầu epoch 9 xuống `2e-7 / 2e-6`.

Log chưa ghi GPU model/VRAM, không thể xác nhận T4/P100 từ file này. Không suy ra GPU từ tên output hoặc thời gian chạy.

## Kết quả

Checkpoint được chọn bằng **test AUC1**, chỉ xét từ epoch 3. Theo dòng `training_complete` và `saved_best`, checkpoint tốt nhất nằm tại **epoch 7, batch 120, global step 870**:

| Metric tại cùng checkpoint | Kết quả |
| --- | ---: |
| AUC1 | **87,5759%** |
| AP1 | 33,6538% |
| AUC2 | **86,3172%** |
| AP2 | 29,1967% |
| average mAP | 6,5643% |

Các đỉnh độc lập không phải cùng checkpoint: AUC2 cao nhất **86,3803%** ở epoch 6, batch 40; average mAP cao nhất **7,9980%** ở epoch 2, batch 90, khi CNN còn tắt. average mAP tốt nhất trong giai đoạn CNN bật là **7,9668%** ở epoch 4, batch 90. Không ghép các đỉnh này thành một bộ metric của model được chọn.

| Epoch | CNN bật | AUC1 cao nhất (%) | AUC2 cao nhất (%) | AUC1 cuối epoch (%) | AUC2 cuối epoch (%) |
| ---: | :---: | ---: | ---: | ---: | ---: |
| 1 | Không | 86,2204 | 84,2486 | 85,8229 | 84,0570 |
| 2 | Không | 87,0099 | 85,7368 | 86,9517 | 85,2461 |
| 3 | Có | 87,2665 | 86,2169 | 87,2665 | 86,2169 |
| 4 | Có | 87,4659 | 86,1996 | 86,7451 | 85,6958 |
| 5 | Có | 87,4131 | 86,3161 | 87,4131 | 86,3020 |
| 6 | Có | 87,5004 | 86,3803 | 87,4953 | 86,2289 |
| 7 | Có | 87,5759 | 86,3286 | 87,5701 | 86,3286 |
| 8 | Có | 87,5431 | 86,2582 | 87,5431 | 86,2093 |
| 9 | Có | 87,5449 | 86,2127 | 87,5349 | 86,2127 |
| 10 | Có | 87,5336 | 86,2179 | 87,5291 | 86,2179 |

Ngay sau kích hoạt không có sụt điểm rõ: từ cuối epoch 2 AUC1/AUC2 `86,9517 / 85,2461%` sang lần đánh giá đầu epoch 3 `87,0515 / 85,6170%`. Tuy nhiên quá trình train nền cũng tiếp tục nên không thể quy chênh lệch này riêng cho CNN.

Loss memory là 0 khi nhánh tắt; sau khi bật, trung bình lũy kế đến batch 120 giảm từ `0.072514` ở epoch 3 xuống `0.000998` ở epoch 10. Loss C/A cũng tiếp tục giảm, nhưng AUC gần như chững từ epoch 6–7. Điều này chứng minh objective đang được tối ưu, chưa chứng minh tổng quát hóa tốt hơn. Những giá trị loss trong log cũ của thí nghiệm CNN là **trung bình đến batch đang ghi**, không phải loss tức thời và không bao gồm 5 batch cuối nếu dòng cuối ở batch 120.

## Đối chiếu log cũ

| Log | Best-test AUC1 (%) | Seed có ghi trong header? |
| --- | ---: | --- |
| `segment_a_conv3_smooth_a.txt` (Temporal-A) | 88,1147 | Không |
| `t4_snippet_r1.txt` (S) | 87,4272 | 234 |
| `t4_snippet_pca_r1.txt` (SP) | 87,5661 | 234 |
| `CP — R + PCA in C.txt` | 87,7740 | 234 |
| `cnn_memory.txt` | 87,5759 | 234, trong `args` JSON |

CNN có best-test AUC1 gần SP (+0,0098 điểm phần trăm), thấp hơn CP (−0,1981) và run Temporal-A ở bảng (−0,5388). Các số này chỉ tham khảo: CNN dùng train liên tục, không reload best sau mỗi epoch, có 130 thay vì 120 lần đánh giá và bắt đầu chọn best ở epoch 3. Các phương pháp cũng khác nhau; chưa có run `aux_branch=none` cùng trainer/seed/GPU để tách lợi ích của nhánh CNN. Không kết luận CNN cải thiện hoặc làm giảm baseline chỉ từ bảng này.

## Sửa cách ghi log

Giữ nguyên metric, loss dùng để backward, lịch eval, lịch LR, warm-up và chính sách checkpoint. Chỉ chỉnh đầu ra text của thí nghiệm CNN để dùng cấu trúc quen thuộc trong `log_3407.txt`, `t4_snippet_r1.txt` và log CP:

- Header `device=... epochs=... seed=... batch_size=...`, kèm cấu hình CNN riêng.
- Dòng tiến độ `epoch=e/N batch=b/M loss=... loss1=... loss2=... loss3=... lr=... peak_vram=...GB`.
- Loss trên dòng tiến độ là **loss batch hiện tại**, giống trainer cũ; `epoch_summary` ghi trung bình đủ toàn bộ epoch. Bổ sung `loss_memory` và `weighted_memory`, không giấu loss phụ vào loss nền.
- AUC1/AP1 và AUC2/AP2 ghi hai dòng; mỗi ngưỡng mAP ghi một dòng; kết thúc bằng `average_mAP=...%`.
- Giữ trạng thái memory, `global_step`, `metrics.jsonl` và dữ liệu checkpoint để tiếp tục audit/resume; thêm marker `checkpoint_resumed` và `model_saved`.

File log gốc được giữ nguyên để bảo toàn bằng chứng. Thay đổi formatter không tự tạo ra một kết quả huấn luyện/AUC mới.

## Kiểm tra sau khi sửa

- Toàn bộ 17 test CPU của `experiments/cnn_memory/tests` đã qua, gồm kiểm tra parser theo mẫu trong `tools/report_helpers/export_tables.py`: gán đúng epoch/batch cho AUC, tách dòng AUC1/AUC2, giữ đơn vị phần trăm của mAP và ghi `epoch_summary`/resume.
- Đối chiếu trực tiếp trainer trước sửa tại commit `739aa21` và trainer sau sửa trên cùng fixture CPU: 4 epoch, memory bật từ epoch 3, cùng dữ liệu giả lập và detector nhỏ. Cả 15 tensor trong state dict giống hệt từng bit; `metrics.jsonl`, số lần eval và best metrics giống nhau.
- Bằng chứng máy đọc được: [log_format_regression_2026-10-26.json](log_format_regression_2026-10-26.json). Fixture dùng MIL gốc và mAP giả lập; đây là kiểm tra hồi quy logging, không phải kết quả UCF mới.
- `git diff --check` qua; `src/`, `list/` và log nguồn không đổi. Chưa chạy lại huấn luyện GPU sau chỉnh format.
