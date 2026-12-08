# Báo cáo và tài liệu thí nghiệm

Báo cáo Markdown, tài liệu thiết kế, lệnh Kaggle và các bản Word được tập trung ở đây. Code và README hướng dẫn sử dụng nằm trong `experiments/`.

Log huấn luyện và diagnostic đã lưu nằm ở [logs/](../logs/), được Git bỏ qua. Tên file và thời gian sửa log được giữ nguyên để xác định các bản mới nhất. Các lệnh training chạy từ gốc repository; đường dẫn output của từng lệnh vẫn theo cấu hình của run.

## Top-K variants

- [Kết quả Top-K trên UCF-Crime, 33 run (02/12/2026)](topk_variants/KET_QUA_TOPK_UCF_CRIME_2026-12-02.md)
- [Nhận xét log Ranking Margin: loss bằng 0, 120 evaluation trùng baseline (09/11/2026)](topk_variants/PHAN_TICH_RANKING_MARGIN_2026-11-09.md)
- [Hai margin loss từ Finetune: hướng dẫn và cell Kaggle R0/R1/R2](../experiments/topk_variants/FINETUNE_MARGINS.md) · [Phân tích giữ baseline Temporal-A (06/11/2026)](topk_variants/DANH_GIA_TOPK_MARGIN_2026-11-06.md)
- [Thiết kế PCA riêng ở C, giữ Temporal-A (12/10/2026)](topk_variants/THIET_KE_PCA_C_TEMPORAL_A_2026-10-12.md) · [Lệnh R/CP ghép seed](topk_variants/LENH_KAGGLE_PCA_C_TEMPORAL_A_2026-10-12.md)
- [Báo cáo tổng hợp phương pháp và kết quả, bổ sung 5 log mới (09/10/2026)](topk_variants/BAO_CAO_TONG_HOP_PHUONG_PHAP_VA_KET_QUA_2026-10-09.md) · [Bản Word](topk_variants/BAO_CAO_TONG_HOP_PHUONG_PHAP_VA_KET_QUA_2026-10-09.docx)
- [Thiết kế snippet ranking và PCA (07/10/2026)](topk_variants/THIET_KE_SNIPPET_RANKING_PCA_2026-10-07.md)
- [Lệnh Kaggle snippet ranking/PCA, ghép ba seed](topk_variants/LENH_KAGGLE_SNIPPET_RANKING_PCA.md)
- [Báo cáo phương pháp Top-K (24/09/2026)](topk_variants/BAO_CAO_TONG_HOP_PHUONG_PHAP_TOPK_P100_T4_2026-09-24.md)
- [Excel kết quả và ghi chú thay đổi P100–T4 (24/09/2026)](topk_variants/KET_QUA_TOPK_P100_T4_2026-09-24.xlsx)
- [BANG_AUC1_EPOCH_DINH_VA_LIEN_KE.md](topk_variants/BANG_AUC1_EPOCH_DINH_VA_LIEN_KE.md)
- [BAO_CAO_DAO_DONG_BASELINE_SOFT_TOPK_2026-09-12.md](topk_variants/BAO_CAO_DAO_DONG_BASELINE_SOFT_TOPK_2026-09-12.md)
- [dual_k_vadclip_debug_reformulation.md](topk_variants/dual_k_vadclip_debug_reformulation.md)
- [dual_k_vadclip_research_direction.md](topk_variants/dual_k_vadclip_research_direction.md)
- [LENH_KAGGLE_TOPK_T4.md](topk_variants/LENH_KAGGLE_TOPK_T4.md)
- [PHAT_TRIEN_TEMPORAL_A_2026-09-22.md](topk_variants/PHAT_TRIEN_TEMPORAL_A_2026-09-22.md)
- [SOFT_TOPK_RANKING_DESIGN.md](topk_variants/SOFT_TOPK_RANKING_DESIGN.md)
- [SOFT_TOPK_TEMPERATURE_DESIGN.md](topk_variants/SOFT_TOPK_TEMPERATURE_DESIGN.md)
- [TEMPORAL_SEGMENT_TOPK.md](topk_variants/TEMPORAL_SEGMENT_TOPK.md)
- [TEMPORAL_SMOOTHING_DESIGN.md](topk_variants/TEMPORAL_SMOOTHING_DESIGN.md)

Các bản Word: [bảng AUC1](topk_variants/BANG_AUC1_EPOCH_DINH_VA_LIEN_KE.docx), [bảng kết quả 05/09](topk_variants/BANG_KET_QUA_AUC1_2026-09-05.docx), [báo cáo hiện tại](<topk_variants/Báo cáo hiện tại.docx>), [báo cáo rerun baseline](<topk_variants/Báo cáo rerun baseline.docx>).

## Lưu trữ Class Prototypes

- [Thiết kế](class_prototypes/DESIGN.md)
- [Kết quả Markdown](class_prototypes/RESULTS.md)
- [Kết quả Word](class_prototypes/RESULTS.docx)

## CNN + Gated Residual Fusion

- [Phân tích log GRF mới: AUC1 85,1513%, sửa nhầm feature CLIP thành post-LGT (02/11/2026)](cnn_memory/PHAN_TICH_GRF_INPUT_FEATURES_2026-11-02.md) · [Cell chạy lại với LGT](cnn_memory/LENH_KAGGLE_CNN_GRF_2026-11-02.md)
- [Phương pháp đã chốt: CNN + Gated Residual Fusion (02/11/2026)](cnn_memory/VadCLIP_CNN_Gated_Residual_Fusion_Method.md) · [Cell Kaggle](cnn_memory/LENH_KAGGLE_CNN_GRF_2026-11-02.md) · [Triển khai/E0/evaluate](../experiments/cnn_memory/GATED_RESIDUAL.md)

`experiments/cnn_memory` chỉ còn GRF. Các hướng dẫn memory/MSE bên dưới là
tài liệu lịch sử; cờ CLI cũ không còn được hỗ trợ. Dùng cell GRF ở trên.
Log và notebook cũ được giữ nguyên.

### Tài liệu lịch sử và các thí nghiệm độc lập
- [So sánh CNN memory và CNN joint MSE: phương pháp, log và kết quả (31/10/2026)](cnn_memory/SO_SANH_HAI_PHUONG_PHAP_CNN_2026-10-31.md)

- [Cell Kaggle cho feature sau LGT: CNN/MSE học chung với C/A (31/10/2026)](cnn_memory/LENH_KAGGLE_CNN_FUTURE_MSE_2026-10-29.md)
- [Lệnh Kaggle CNN Finetune dùng lại CSV hiện có (27/10/2026)](cnn_memory/LENH_KAGGLE_CNN_FINETUNE_CSV_2026-10-27.md)
- [Phân tích code Finetune-VadCLIP mới: CNN, image/text và kết quả (27/10/2026)](cnn_memory/PHAN_TICH_FINETUNE_VADCLIP_MOI_2026-10-27.md)
- [Thiết kế nhánh representation + mean-shifted contrastive (26/10/2026)](cnn_memory/THIET_KE_NHANH_MSC_2026-10-26.md) · [Lệnh Kaggle ghép seed](cnn_memory/LENH_KAGGLE_NHANH_MSC_2026-10-26.md)
- [Tài liệu feature matching, truy hồi và memory cho video (26/10/2026)](cnn_memory/TAI_LIEU_FEATURE_MATCHING_VIDEO_2026-10-26.md)
- [Phân tích log CNN mới và chỉnh định dạng log (26/10/2026)](cnn_memory/PHAN_TICH_CNN_MEMORY_2026-10-26.md)
- [Kiến trúc, cách học và lệnh Kaggle](../experiments/cnn_memory/README.md)
- [Notebook Kaggle](../experiments/cnn_memory/kaggle_cnn_memory.ipynb)
- [Giải thích đơn vị frame/snippet của video feature](GIAI_THICH_VIDEO_FEATURE_FRAME_SNIPPET_VADCLIP_2026-10-22.md)
