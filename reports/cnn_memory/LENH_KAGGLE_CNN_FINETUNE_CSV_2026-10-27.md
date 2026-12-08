# Chạy CNN của Finetune-VadCLIP trên Kaggle bằng CSV hiện có

Cấu hình này giữ LGT, dùng CNN thay classifier C, kernel 3, scoring head, Top-K. Hai loss alignment/text bằng 0 để train chỉ từ feature thị giác và nhãn video. Đây là bản `model_cnn_vadclip.py`, không phải bản CNN thay LGT hoặc nhánh MSC.

Dùng session GPU đã giải nén feature và tạo hai CSV như các lần trước:

- `/kaggle/working/ucf_CLIP_rgb_kaggle.csv`
- `/kaggle/working/ucf_CLIP_rgbtest_kaggle.csv`

CSV có cột `path,label`, trong đó `path` là đường dẫn tuyệt đối đến `.npy` trên Kaggle. `--feature-root /kaggle/working` là tham số bắt buộc của script; đường dẫn tuyệt đối trong CSV được dùng nguyên trạng, không bị ghép thêm root.

## 1. Clone repo mới, giữ repo VadCLIP đang có

Chạy một lần nếu chưa có `/kaggle/working/Finetune-VadCLIP`:

```bash
!git clone https://github.com/VanLinh2801/Finetune-VadCLIP.git /kaggle/working/Finetune-VadCLIP
```

Nếu đã clone, cập nhật bằng lệnh này thay cho clone:

```bash
!git -C /kaggle/working/Finetune-VadCLIP pull --ff-only origin main
```

Nguồn được kiểm tra local là commit `330f366`. Session cần GPU và CLIP runtime đã dùng cho VadCLIP; CLIP pretrained vẫn được constructor tải dù forward train có thể bỏ text.

## 2. Chuẩn bị CSV test và kiểm tra đường dẫn

Dataset train chấp nhận ngay CSV `path,label`. Dataset test của repo cần thêm `video_id` để xuất chẩn đoán. Cell dưới chỉ thêm cột đó khi thiếu, giữ nguyên thứ tự, nhãn và đường dẫn feature. Không cần đổi tên hai CSV.

```python
from pathlib import Path
import pandas as pd

train_csv = Path('/kaggle/working/ucf_CLIP_rgb_kaggle.csv')
test_csv = Path('/kaggle/working/ucf_CLIP_rgbtest_kaggle.csv')

for csv_path in (train_csv, test_csv):
    df = pd.read_csv(csv_path)
    if not {'path', 'label'}.issubset(df.columns):
        raise ValueError(f'CSV thiếu cột path/label: {csv_path}')
    if not df['path'].map(lambda p: Path(p).is_absolute()).all():
        raise ValueError(f'CSV phải chứa đường dẫn feature tuyệt đối: {csv_path}')
    missing = [p for p in df['path'] if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} feature không tồn tại; ví dụ: {missing[0]}')

df = pd.read_csv(test_csv)
if 'video_id' not in df.columns:
    df['video_id'] = df['path'].map(lambda p: Path(p).stem.rsplit('__', 1)[0])
    df.to_csv(test_csv, index=False)

for name in ('gt_ucf.npy', 'gt_segment_ucf.npy', 'gt_label_ucf.npy'):
    path = Path('/kaggle/working/VadCLIP/list') / name
    if not path.is_file():
        raise FileNotFoundError(path)

print('CSV và GT sẵn sàng; giữ nguyên thứ tự test.')
```

Ba file GT lấy từ repo `/kaggle/working/VadCLIP` đã dùng trước đó. Repo Finetune mới không đưa các file `gt*.npy` lên GitHub.

## 3. Train CNN từ image feature

Mỗi khối shell là **một cell**, không có dòng trống giữa `&& \` và `python`, không thêm `!` trước `python`.

```bash
!cd /kaggle/working/Finetune-VadCLIP/VadCLIP && \
python -u src/ucf_train_cnn_vadclip.py \
  --feature-root /kaggle/working \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --kernel-size 3 --score-mode scoring_head --aggregation topk \
  --lambda-alignment 0 --lambda-text 0 \
  --seed 234 --data-seed 234 --batch-size 64 --max-epoch 10 \
  --epoch-checkpoint-dir /kaggle/working/outputs/finetune_cnn_k3_imageonly_s234_20261027_r1/checkpoints \
  --output-model-path /kaggle/working/outputs/finetune_cnn_k3_imageonly_s234_20261027_r1/model_final.pth \
  --results-dir /kaggle/working/outputs/finetune_cnn_k3_imageonly_s234_20261027_r1/train
```

Các mặc định còn lại: projection 128, CNN 128 channel, hai residual block, LR `1e-5`, scheduler mốc 4/8, độ dài feature 256, batch 64 cho mỗi loader Normal/Abnormal (batch ghép 128).

Trainer này không có tùy chọn `--test-list` và không evaluate trong lúc train. Nó lưu checkpoint từng epoch, `config.json`, `training_history.csv` và model cuối. Chạy test riêng sau khi train.

Nếu chỉ kiểm tra code có chạy được: đổi `--max-epoch 10` thành `--max-epoch 1` và đổi `r1` thành `smoke1` ở tất cả đường dẫn. Kết quả một epoch không phải đối chiếu với báo cáo 10 epoch. Nếu rerun, đổi toàn bộ `r1` thành `r2` vì trainer có thể ghi đè output đã tồn tại.

## 4. Test model cuối bằng CSV Kaggle cũ

```bash
!cd /kaggle/working/Finetune-VadCLIP/VadCLIP && \
python -u src/ucf_evaluate_cnn_vadclip.py \
  --model-type cnn \
  --model-path /kaggle/working/outputs/finetune_cnn_k3_imageonly_s234_20261027_r1/model_final.pth \
  --feature-root /kaggle/working \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --gt-path /kaggle/working/VadCLIP/list/gt_ucf.npy \
  --gt-segment-path /kaggle/working/VadCLIP/list/gt_segment_ucf.npy \
  --gt-label-path /kaggle/working/VadCLIP/list/gt_label_ucf.npy \
  --kernel-size 3 --score-mode scoring_head \
  --train-config-json /kaggle/working/outputs/finetune_cnn_k3_imageonly_s234_20261027_r1/train/config.json \
  --evaluate-dir /kaggle/working/outputs/finetune_cnn_k3_imageonly_s234_20261027_r1/evaluate \
  --analyze-dir /kaggle/working/outputs/finetune_cnn_k3_imageonly_s234_20261027_r1/analyze
```

Kết quả chính cần đọc là `classifier_auc` và `classifier_ap`, tương ứng AUC1/AP1, đơn vị %. File lưu tại `evaluate/metrics.json`.

**Giới hạn của evaluator nguyên trạng:** dù train tắt text, evaluator vẫn chạy nhánh alignment mặc định. Không dùng `alignment_auc`, `alignment_ap`, `avg_mAP` để đánh giá bản no-aux này. Cấu hình trên là train image-only; chưa phải inference bỏ hoàn toàn phép tính text. Mình giữ nguyên source của repo trong hướng dẫn này.

## 5. Kiểm tra local

Các câu lệnh được kiểm tra bằng parser của đúng hai script train/evaluate, không khởi tạo CLIP. Đã kiểm tra fixture CSV hai cột cho train, bổ sung `video_id` cho test và các tensor/chunk trả về. Kiểm tra này không xác nhận training GPU hoặc độ chính xác UCF-Crime trên Kaggle.
