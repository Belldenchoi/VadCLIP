# Kaggle: PCA riêng ở C, giữ Temporal-A

Code mới cần có cờ `--c-pca-loss`. Đọc
[thiết kế và đường gradient](THIET_KE_PCA_C_TEMPORAL_A_2026-10-12.md).
Hai lệnh dưới là train mới, không resume. Chưa chạy UCF-Crime với cấu hình mới.

Chạy R và CP cùng seed 234, cùng T4, feature/CSV và môi trường. Sau đó thay
mọi `234` bằng `3407`, rồi `2026`, cả seed lẫn output: tổng 6 run. Chạy tuần tự
một process/GPU. Nếu chạy lại, đổi `t4_pca_c_r1` thành tên mới.

## R — tham chiếu Temporal-A

```bash
!cd /kaggle/working/VadCLIP && \
python -u experiments/topk_variants/train_ucf.py \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --seed 234 --batch-size 64 --max-epoch 10 \
  --topk-pooling mean \
  --temporal-segment-topk --temporal-segment-start-epoch 1 \
  --temporal-smoothing-kernel 3 \
  --temporal-smoothness-branch a --temporal-smoothness-start-epoch 1 \
  --a-temporal-smoothness-weight 0.05 \
  --model-path outputs/t4_pca_c_r1/R_seed234/model.pth \
  --checkpoint-path outputs/t4_pca_c_r1/R_seed234/checkpoint.pth \
  --log-path outputs/t4_pca_c_r1/R_seed234/train.log
```

## CP — R + PCA ở C, tắt snippet ranking

```bash
!cd /kaggle/working/VadCLIP && \
python -u experiments/topk_variants/train_ucf.py \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --seed 234 --batch-size 64 --max-epoch 10 \
  --topk-pooling mean \
  --temporal-segment-topk --temporal-segment-start-epoch 1 \
  --temporal-smoothing-kernel 3 \
  --temporal-smoothness-branch a --temporal-smoothness-start-epoch 1 \
  --a-temporal-smoothness-weight 0.05 \
  --c-pca-loss --pca-weight 0.01 --pca-margin 0.1 \
  --pca-rank 64 --pca-start-epoch 3 \
  --pca-fit-videos 128 --pca-fit-snippets 32 --pca-fit-seed 0 \
  --model-path outputs/t4_pca_c_r1/CP_seed234/model.pth \
  --checkpoint-path outputs/t4_pca_c_r1/CP_seed234/checkpoint.pth \
  --log-path outputs/t4_pca_c_r1/CP_seed234/train.log
```

Giữ AMP tắt, accumulation 1, workers mặc định và evaluator/checkpoint policy
như R. Không bật `--pca-loss`, `--snippet-ranking-loss`, C-ranking cũ, Dual-K,
AIS, C smoothing hoặc C segment trong CP chính. Nếu muốn thêm snippet ranking
về sau, tạo một run khác để tách tác động của cơ chế đó.

Header CP phải có `pca_gradient_scope=mlp2_only` trong config; từ epoch 3 phải
có `snippet_active=False pca_active=True`. Basis calibration phải ghi
`feature_source=c_classifier_input`. Báo AUC1 từng seed, mean/sample std và
delta CP−R ghép seed; AUC2/AP/mAP lấy cùng checkpoint AUC1.
