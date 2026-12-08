# Kaggle: Temporal-A + tail shift 26, consistency tắt

Ngày: 12/10/2026. Đây là thí nghiệm mới, **chưa có AUC UCF-Crime**.
Code phải có cờ `--tail-shift-augmentation` và file
`experiments/topk_variants/shift_augmentation.py`.

R là cấu hình tham chiếu lịch sử đạt AUC1 đỉnh 88,1147% trong một run:
C giữ Hard Top-K; A dùng Conv1D trung bình k3 + segment liên tiếp + TV A=0,05
từ epoch 1. Điểm lịch sử không đảm bảo run mới đạt cùng kết quả.

RA_tail26 giữ R và thêm **tail shift cố định 26 vị trí feature**, không random,
không shift ratio, không consistency loss. Dịch sau `process_feat`, trên lưới
256 vị trí, không dịch trực tiếp 26 raw video frames.

```text
full: [f0, f1, ..., f255]
tail: [0 x 26, f0, ..., f229]

L_RA = 0,5(L_C_full + L_C_tail)
     + 0,5(L_A_segment_conv3_full + L_A_segment_conv3_tail)
     + L_text
     + 0,05 L_TV,A_full
```

Hai view forward cùng một batch. C vẫn dùng cùng phép Hard Top-K nhưng nhận
MIL supervision từ cả hai view. A áp cùng Conv1D k3 và segment pooling cho cả
hai view. Text regularization tính một lần; TV A giữ trên view gốc để không
phạt biên zero mới thêm. Evaluator vẫn đọc score gốc của một view, không shift,
không smoothing inference, không ensemble.

Độ dài tail view là `min(T_valid + 26, 256)`, gồm cả zero ở đầu, đúng quy ước
tail shift của Finetune-VadCLIP (`shift_view` với signed offset = -26).
Video có T_valid <= 230 giữ toàn bộ nội dung; video dài hơn mất phần bị đẩy
qua cuối lưới. Nhãn video được giữ khi augment; không có nhãn snippet để kiểm
tra sự kiện có nằm trong phần bị mất hay không.

Chạy **R và RA_tail26 cùng seed 234**, cùng T4, feature/CSV và môi trường.
Sau đó thay mọi `234` bằng `3407`, rồi `2026`, cả seed và output: 6 run ghép
cặp. Nếu chạy lại, đổi `t4_tail26_temporal_a_r1` thành tên mới. Giữ AMP tắt,
accumulation 1 và evaluator/checkpoint policy hiện tại. PCA, snippet ranking,
C-ranking, Dual-K và AIS tắt trong RA chính.

## R — Temporal-A đối chứng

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
  --model-path outputs/t4_tail26_temporal_a_r1/R_seed234/model.pth \
  --checkpoint-path outputs/t4_tail26_temporal_a_r1/R_seed234/checkpoint.pth \
  --log-path outputs/t4_tail26_temporal_a_r1/R_seed234/train.log
```

## RA_tail26 — R + tail augmentation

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
  --tail-shift-augmentation --tail-shift-offset 26 \
  --model-path outputs/t4_tail26_temporal_a_r1/RA_tail26_seed234/model.pth \
  --checkpoint-path outputs/t4_tail26_temporal_a_r1/RA_tail26_seed234/checkpoint.pth \
  --log-path outputs/t4_tail26_temporal_a_r1/RA_tail26_seed234/train.log
```

## Kiểm tra log và đọc kết quả

Header RA phải có `tail_shift_config` với `direction='tail'`, `offset=26`,
`task_loss_branches='both'`, `tv_scope='original'`, `consistency_weight=0.0`.
Mỗi epoch có `tail_shift_active=True shift_consistency_active=False`.
Batch log có `loss1_original`, `loss1_tail`, `loss2_original`, `loss2_tail`,
`tail_clipped_videos`. Loss1/loss2 tổng là trung bình hai view.

So AUC1 từng seed, delta RA−R ghép seed, mean/sample std. AUC2/AP1/AP2/mAP lấy
đúng checkpoint đạt AUC1 cao nhất. Trainer hiện tại chọn model bằng test AUC1,
nên ghi rõ protocol best-test; chưa có validation độc lập.

Cờ shift mặc định tắt; code baseline trong `src/` không sửa. Checkpoint lưu
`tail_shift_config`; resume bị từ chối nếu thêm/bỏ shift hoặc đổi offset/seed.
Run RA mới từ chối ghi đè model/checkpoint/log đã tồn tại. Hai view làm batch
visual tăng gấp đôi, nên theo dõi VRAM thực tế trên T4.

## Đưa code sang Kaggle

Phiên bản này được triển khai local. Trước khi chạy, đồng bộ các file:

- `experiments/topk_variants/options.py`
- `experiments/topk_variants/train_ucf.py`
- `experiments/topk_variants/shift_augmentation.py`

Không cần code từ checkout Finetune-VadCLIP khi train; helper đã nằm trong
repo VadCLIP. Nguồn phép shift: Finetune-VadCLIP commit `e8aa527`,
`VadCLIP/src/utils/dataset_augment.py`.
