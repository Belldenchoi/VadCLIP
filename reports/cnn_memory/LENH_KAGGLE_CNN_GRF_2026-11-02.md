# Cell Kaggle — CNN Feature Enhancement + Gated Residual Fusion

Theo phương pháp baseline v1 đã chốt trong
[bản thiết kế](VadCLIP_CNN_Gated_Residual_Fusion_Method.md).
Chi tiết triển khai, E0 và evaluate:
[GATED_RESIDUAL.md](../../experiments/cnn_memory/GATED_RESIDUAL.md).

Giữ nguyên notebook và các cell setup/CSV/GT cũ. Dataset tác giả phát hành là
feature CLIP trước LGT, nên dùng `clip`; LGT vẫn chạy và học chung.
CNN nhận H sau LGT, chỉ tăng cường feature cho C. A dùng H gốc và các trọng
số aggregation C gốc. Giữ classifier hiện có và loss gốc, không MSE/aux head.

```python
!cd /kaggle/working/VadCLIP && \
git pull --ff-only origin main && \
python -u experiments/cnn_memory/train.py \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --gt-path list/gt_ucf.npy \
  --gt-segment-path list/gt_segment_ucf.npy \
  --gt-label-path list/gt_label_ucf.npy \
  --input-features clip \
  --aux-branch c \
  --cnn-kernel 3 --cnn-channels 128 \
  --cnn-start-epoch 1 \
  --lr 2e-5 --seed 234 --batch-size 64 --max-epoch 10 \
  --output-dir outputs/cnn_grf_clip_c_k3_ch128_s234_20261102_r3
```

- Bật CNN + GRF từ epoch 1, gate bias khởi tạo -2.
- Một Conv1D 512→128, k3/s1/d1/p1; projection 128→512; gate theo feature.
- Tất cả các thành phần trainable, gồm CNN/gate, dùng LR 2e-5.
- Train tự evaluate bằng evaluator gốc/Top-K; log và checkpoint trong output.
- Mặc định CLI chỉ còn GRF/C/CLIP, bắt đầu epoch 1. Các cờ memory/MSE
  đã bị xóa; chỉ dùng lệnh hiện tại.
- Không resume checkpoint MSE/prototype bằng mode này. Chạy mới dùng output
  trống; tăng hậu tố r3 nếu đã có kết quả. Không resume run `post_lgt` bằng lệnh `clip`.
- Log cần ghi `lgt_applied=True`, `online_lgt=True`, `lgt_trainable=True`.
- Chưa có kết quả GPU/AUC cho GRF với đầu vào `clip` đã sửa. Đối chứng E0 dùng cùng lệnh, đổi
  `--aux-branch c` thành `none` và đặt output riêng.
