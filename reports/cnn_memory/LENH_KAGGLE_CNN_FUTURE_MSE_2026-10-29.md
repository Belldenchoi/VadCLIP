# Cell train Kaggle: CNN + MSE học chung với C/A

Cập nhật 31/10/2026 theo notebook `temporal-2-branch.ipynb` đang dùng và
dataset người dùng đã tự xuất **sau LGT**.
Giữ notebook và các cell setup/CSV/GT cũ; chỉ thay cell train cuối.
Code trên nhánh `main` của [Belldenchoi/VadCLIP](https://github.com/Belldenchoi/VadCLIP).
Cell tự pull code rồi train 10 epoch, không cần ZIP hoặc pretrain riêng.
`--input-features post_lgt` cấp cùng feature cached cho C/A và CNN,
không chạy LGT lần thứ hai. Mặc định CLI vẫn là `clip` cho các run cũ.

```python
!cd /kaggle/working/VadCLIP && \
git pull --ff-only origin main && \
python -u experiments/cnn_memory/train.py \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --gt-path list/gt_ucf.npy \
  --gt-segment-path list/gt_segment_ucf.npy \
  --gt-label-path list/gt_label_ucf.npy \
  --aux-mode future_mse_joint --aux-branch both \
  --input-features post_lgt \
  --cnn-kernel 3 --feature-dim 256 \
  --future-horizon 1 --mse-loss-weight 0.1 \
  --memory-start-epoch 1 \
  --lr 2e-5 --memory-lr 2e-4 \
  --seed 234 --batch-size 64 --max-epoch 10 \
  --output-dir outputs/cnn_memory_joint_mse_post_lgt_20261031_r1
```

- CNN/MSE học cùng hai nhánh C/A từ epoch 1; trọng số MSE 0.1 là cấu hình thử.
- Trainer tự evaluate trong lúc train và cuối epoch bằng evaluator Top-K/gốc.
- Log/checkpoint: `VadCLIP/outputs/cnn_memory_joint_mse_post_lgt_20261031_r1/`.
- Chạy mới lần nữa đổi `20261031_r1` thành `20261031_r2` để dùng output trống.
- Chạy một run mới; code từ chối resume checkpoint `clip` bằng `post_lgt`.
- Evaluate/predict tự đọc loại đầu vào từ checkpoint. Log đúng có
  `input_features=post_lgt lgt_applied=False`, `online_lgt=False`,
  `lgt_trainable=False` và `mse_target=post_lgt_feature`.
- MSE là loss phụ khớp feature cached ở bước kế tiếp; không bảo đảm nhân quả
  theo video gốc vì LGT lúc xuất feature có thể đã dùng ngữ cảnh tương lai.
- Chưa có kết quả train GPU/UCF mới; kiểm tra CPU không xác nhận AUC.

Chi tiết kiến trúc, loss và resume: [JOINT_MSE.md](../../experiments/cnn_memory/JOINT_MSE.md).
