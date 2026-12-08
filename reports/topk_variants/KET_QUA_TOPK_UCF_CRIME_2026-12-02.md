# Kết quả Top-K của VadCLIP trên UCF-Crime

**Cập nhật 02/12/2026.** Tổng hợp 33 run và 3.960 lượt đánh giá từ `VadCLIP/logs/`, gồm các biến thể Top-K và baseline chạy tại repo này. Phạm vi báo cáo gồm các thử nghiệm pooling, Temporal-A và các loss bổ sung chạy trên Temporal-A.

Temporal-A (R) cao nhất theo **AUC1 đạt 88,1147%**. Ranking Margin ghi cùng kết quả vì loss bằng 0 suốt giai đoạn bật. Soft Top-K + TV A đạt **mAP đỉnh 10,51%** tại một mốc đánh giá khác với mốc AUC1 tốt nhất của run đó.

## Các mốc dẫn đầu

| Tiêu chí | Run | Điểm (%) | Mốc đánh giá | Log |
| --- | --- | ---: | --- | --- |
| AUC1 cao nhất | Temporal-A (R), seed 234 | **88,1147** | Epoch 8, batch log 10 | [Temporal-A](../../logs/segment_a_conv3_smooth_a.txt) |
| AUC2 cao nhất | Segment A + Conv1D k3 | **86,7802** | Epoch 5, batch log 50 | [Segment A](../../logs/ucf_segment_conv1d_k3.txt) |
| mAP cao nhất qua mọi lượt đánh giá | Soft Top-K + TV A | **10,51** | Epoch 3, batch log 90, AUC1 82,5845 | [Soft Top-K + TV A](../../logs/ucf_soft_smooth_a.txt) |
| mAP cao nhất tại lượt có AUC1 tốt nhất của từng run | Hard Top-K + TV A, T4 | **8,31** | Epoch 10, batch log 10, AUC1 87,7981 | [Hard Top-K + TV A](../../logs/mean_smooth_a.txt) |

Baseline T4 đạt **87,9225% AUC1** và **7,84% mAP** tại đỉnh AUC1. mAP đỉnh riêng của baseline này là **10,47%**, cách mức 10,51% của Soft Top-K + TV A chỉ **0,04 điểm phần trăm**. [Baseline T4](../../logs/ucf_baseline_original_seed234_rerun.txt)

## Kết quả từng run

AUC1 và AP1 dùng score nhánh C. AUC2 và AP2 dùng score nhánh A. mAP là trung bình trên năm ngưỡng temporal IoU từ 0,1 đến 0,5. Năm cột điểm ở giữa lấy từ **cùng lượt đánh giá đạt AUC1 cao nhất**. Cột *mAP đỉnh* là điểm lớn nhất trong cả run. Mốc có chữ `step` dùng bộ đếm step của log cũ. Các mốc còn lại dùng số batch gần nhất được in trước evaluation.

Nhãn P100 và T4 dựa trên phân nhóm đã xác nhận trong báo cáo lịch sử. Nhãn CUDA chỉ xác nhận thiết bị từ log. Seed 3407, 345 và 789 theo thông tin đã xác nhận cho ba run R. Header các log này thiếu trường seed và cả ba ghi cùng tên output model. [Đối chiếu nguồn GPU và seed](BAO_CAO_TONG_HOP_PHUONG_PHAP_VA_KET_QUA_2026-10-09.md#4-sáu-log-bổ-sung-và-kết-quả-từng-seed)

| Phương pháp | GPU | AUC1 (%) | AUC2 (%) | AP1 (%) | AP2 (%) | mAP (%) | Epoch / mốc log | mAP đỉnh (%) | Log |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| Temporal-A (R), seed 234 | T4 | **88,1147** | 86,1986 | 33,8774 | 28,3988 | 7,82 | 8 / 10 | 9,34 | [Log](../../logs/segment_a_conv3_smooth_a.txt) |
| R + Ranking Margin, seed 234 | CUDA | **88,1147** | 86,1986 | 33,8774 | 28,3988 | 7,82 | 8 / 10 | 9,34 | [Log](../../logs/ranking_margin.txt) |
| Baseline gốc | T4 | 87,9225 | 85,8542 | 35,2984 | 27,0186 | 7,84 | 3 / step 7680 | 10,47 | [Log](../../logs/ucf_baseline_original_seed234_rerun.txt) |
| Soft Top-K | P100 | 87,9186 | 86,0457 | 33,0722 | 26,7230 | 5,86 | 6 / 10 | 8,78 | [Log](../../logs/ucf_soft.txt) |
| Multi-K | T4 | 87,8914 | 85,9975 | 32,6944 | 27,1270 | 7,17 | 6 / 20 | 8,81 | [Log](../../logs/multi_k.txt) |
| Segment C/A + Conv1D k3 | P100 | 87,8478 | 86,0528 | 33,7544 | 28,4500 | 6,08 | 10 / 10 | 8,61 | [Log](../../logs/ucf_contiguous_conv1d_k3_both.txt) |
| Hard Top-K + TV A | P100 | 87,8428 | 86,1575 | 32,4266 | 28,0857 | 7,30 | 10 / 10 | 8,00 | [Log](../../logs/smooth_a_only.txt) |
| Hard Top-K + TV A | T4 | 87,7981 | 86,3243 | 32,9283 | 28,8823 | **8,31** | 10 / 10 | 9,55 | [Log](../../logs/mean_smooth_a.txt) |
| R + PCA nhánh C (CP), seed 234 | CUDA | 87,7740 | 85,8348 | 33,7075 | 27,6461 | 7,85 | 6 / 50 | 8,96 | [Log](<../../logs/CP — R + PCA in C.txt>) |
| Weighted segment A | P100 | 87,7259 | 86,3478 | 31,7982 | 28,5196 | 6,54 | 5 / 10 | 8,00 | [Log](../../logs/t1_weighted_temporal.txt) |
| Conv1D C/A, segment chỉ ở A | P100 | 87,7132 | 86,3141 | 31,7037 | 28,2819 | 7,51 | 5 / 60 | 8,81 | [Log](../../logs/ucf_ca_conv1d_k3.txt) |
| Segment A + Conv1D k3 | P100 | 87,7113 | **86,6193** | 30,6310 | 27,2007 | 7,40 | 8 / 10 | 8,12 | [Log](../../logs/ucf_segment_conv1d_k3.txt) |
| Segment A + Conv1D k3 từ epoch 6 | P100 | 87,6915 | 86,0461 | 31,7336 | 27,5591 | 7,23 | 8 / step 1280 | 9,53 | [Log](../../logs/ucf_temporal_k_log.txt) |
| Baseline gốc, P100 rerun 1 | P100 | 87,6772 | 86,2815 | 31,1964 | 28,4766 | 6,37 | 9 / step 2560 | 8,05 | [Log](../../logs/ucf_baseline_original_seed234_rerun_P100.txt) |
| Dual-K | Chưa rõ | 87,6540 | 85,8743 | 32,1937 | 26,4867 | 7,52 | 10 / 10 | 8,21 | [Log](../../logs/dual_k_diagnostic.log) |
| Soft Top-K + TV A | P100 | 87,6296 | 85,9989 | 32,4613 | 27,5923 | 6,62 | 10 / 10 | **10,51** | [Log](../../logs/ucf_soft_smooth_a.txt) |
| Soft Top-K | T4 | 87,6064 | 86,0716 | 31,4935 | 27,8528 | 7,07 | 8 / 10 | 8,97 | [Log](../../logs/ucf_soft_rerun_t4.txt) |
| Baseline gốc, P100 rerun 2 | P100 | 87,5789 | 85,8173 | 33,3444 | 27,4010 | 7,03 | 4 / step 15360 | 8,64 | [Log](../../logs/ucf_baseline_original_seed234_rerun_p100_2.txt) |
| Multi-K | P100 | 87,5770 | 86,0443 | 33,8750 | 28,2138 | 6,94 | 9 / 20 | 8,98 | [Log](../../logs/ucf_multi_k.txt) |
| R + snippet ranking + PCA chung (SP), seed 234 | CUDA | 87,5661 | 86,0354 | 31,4480 | 26,7588 | 7,43 | 8 / 50 | 8,74 | [Log](../../logs/t4_snippet_pca_r1.txt) |
| AIS | P100 | 87,5305 | 85,7812 | 32,4333 | 26,7735 | 6,71 | 10 / 10 | 8,67 | [Log](../../logs/ucf_ais.txt) |
| Soft Top-K + lịch nhiệt độ A 2→1 | P100 | 87,5173 | 86,0599 | 34,9043 | 26,4304 | 5,67 | 10 / 10 | 8,84 | [Log](../../logs/ucf_soft_a_tau_2to1.txt) |
| Segment A từ epoch 6 | P100 | 87,4660 | 85,9819 | 28,9298 | 26,5665 | 8,22 | 9 / 50 | 8,49 | [Log](../../logs/t2_temporal_start6.txt) |
| Segment C/A với kernel 1 | P100 | 87,4584 | 85,9755 | 32,4754 | 27,5473 | 7,15 | 10 / 10 | 9,73 | [Log](../../logs/ucf_hard_contiguous_both.txt) |
| R + snippet ranking (S), seed 234 | CUDA | 87,4272 | 85,5291 | 32,5007 | 25,8610 | 6,93 | 3 / 30 | 8,46 | [Log](../../logs/t4_snippet_r1.txt) |
| Temporal-A (R) | P100 | 87,3506 | 86,0920 | 31,7607 | 27,6465 | 7,56 | 8 / 120 | 8,59 | [Log](../../logs/segment_conv3_smooth_a.txt) |
| Segment C/A + Conv1D k3 | T4 | 87,2570 | 86,1604 | 30,7243 | 28,3872 | 7,41 | 6 / 120 | 9,19 | [Log](../../logs/conv3_segment_ca.txt) |
| Segment C/A + Conv1D k3 + TV C/A | T4 | 87,2525 | 85,9884 | 31,8575 | 28,2538 | 7,61 | 10 / 20 | 8,76 | [Log](../../logs/smooth_ca_conv1d.txt) |
| Baseline gốc | P100 | 87,1721 | 85,4698 | 33,2888 | 25,3018 | 5,88 | 2 / step 6400 | 8,53 | [Log](../../logs/ucf_mean.txt) |
| AIS | T4 | 87,1337 | 85,7666 | 30,8805 | 27,2154 | 6,95 | 10 / 10 | 7,93 | [Log](../../logs/ais.txt) |
| R, seed 345 | T4 | 86,9461 | 84,0997 | 29,3704 | 25,6100 | 7,06 | 3 / 100 | 8,53 | [Log](../../logs/log_345.txt) |
| R, seed 3407 | T4 | 86,5040 | 85,4888 | 29,2756 | 23,9785 | 5,49 | 9 / 40 | 9,40 | [Log](../../logs/log_3407.txt) |
| R, seed 789 | T4 | 86,3494 | 83,9295 | 28,4468 | 24,5372 | 3,60 | 10 / 20 | 8,83 | [Log](../../logs/log_789.txt) |

## Diễn giải theo phương pháp

- **Temporal-A (R).** C giữ Hard Top-K với BCE. A dùng Conv1D trung bình k3, chọn đoạn Top-K liên tiếp và thêm TV-A trọng số 0,05. R/234 cao hơn baseline T4 **0,1922 điểm AUC1**. Ba run R mới với seed 3407, 345 và 789 có trung bình AUC1 đỉnh **86,5998% ± 0,3097 điểm phần trăm** (độ lệch chuẩn mẫu). Những mốc này cho thấy kết quả của R dao động giữa các lần chạy. [Cấu hình R và ba seed](BAO_CAO_TONG_HOP_PHUONG_PHAP_VA_KET_QUA_2026-10-09.md#4-sáu-log-bổ-sung-và-kết-quả-từng-seed)
- **Soft Top-K, Multi-K và AIS.** Soft Top-K đạt 87,9186% trên P100 và 87,6064% trên T4. Multi-K đạt 87,8914% trên T4, kém baseline T4 0,0311 điểm. AIS cao nhất 87,5305% trên P100. Các run lịch sử khác nhau về môi trường và độ lặp lại, nên những chênh lệch này mô tả từng run. [So sánh các lần chạy](BAO_CAO_TONG_HOP_PHUONG_PHAP_VA_KET_QUA_2026-10-09.md#3-kết-quả-lịch-sử-để-đối-chiếu)
- **S, SP và CP.** S thêm snippet ranking vào C. SP giữ ranking rồi thêm PCA trên feature chung. CP chỉ thêm PCA ở C và gradient trực tiếp của loss PCA đi vào `mlp2`. Ba cấu hình seed 234 lần lượt đạt **87,4272**, **87,5661** và **87,7740% AUC1**. CP có AUC1 cao nhất trong ba run, thấp hơn R/234 lịch sử 0,3407 điểm. So sánh CP với SP gộp hai thay đổi là nguồn feature PCA và trạng thái của snippet ranking. [Đường gradient của CP](THIET_KE_PCA_C_TEMPORAL_A_2026-10-12.md)
- **Ranking Margin.** Cả 120 lượt đánh giá khớp R/234 ở AUC, AP, mAP trung bình và từng IoU. Log ghi loss và tỷ lệ vi phạm bằng 0 trong cả 1.125 batch sau warm-up. Hinge ở vùng này có gradient bằng 0. [Phân tích Ranking Margin](PHAN_TICH_RANKING_MARGIN_2026-11-09.md)
- **Abnormal Background Separation và tail shift 26.** Repo đã có mã và cấu hình cho cả hai. Bảng hiện có kết quả GPU cho R và Ranking Margin. [Cấu hình Background Separation](../../experiments/topk_variants/FINETUNE_MARGINS.md#r2-temporal-a--abnormal-background-separation) · [Cấu hình tail shift 26](LENH_KAGGLE_TAIL26_TEMPORAL_A_2026-10-12.md)

Các đỉnh AUC1 là **best-test** theo quy trình lịch sử, trong đó trainer dùng AUC1 trên test để chọn model. Các mốc này phù hợp để truy vết thí nghiệm và so sánh cách chạy. Kết luận về cải thiện ổn định cần các run ghép seed và checkpoint được chọn trên validation độc lập. [Quy trình chọn checkpoint](../../experiments/topk_variants/train_ucf.py)
