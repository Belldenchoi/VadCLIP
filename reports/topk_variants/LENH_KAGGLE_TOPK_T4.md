# Tổng hợp lệnh Kaggle chạy lại các thử nghiệm Top-K trên T4

Các đường dẫn code và lệnh chạy trong tài liệu được tính từ gốc repository. Log đã lưu nằm trong [logs/](../../logs/); xem [mục lục báo cáo](../README.md).

Ngày đối chiếu: **17/09/2026**. Code local: commit **cc7dc7d**, đối chiếu trực tiếp parser và đường train; không coi README là nguồn duy nhất.

## Điều kiện chung

- Bật GPU T4 trong notebook Kaggle. Script dùng **một GPU**, kể cả máy được cấp T4 ×2; không tự chạy hai GPU hay tự gộp VRAM.
- Seed **234**, batch **64 mỗi nhóm Normal/Anomaly** (128 video khi ghép hai nhóm), **10 epoch**, learning rate mặc định **2e-5**, scheduler milestones mặc định **[4, 8]**.
- Không bật AMP, không gradient accumulation bổ sung, không giới hạn dữ liệu, không skip evaluation.
- DataLoader hiện không truyền num_workers nên dùng **0**. Parser không có `--num-workers` hay `--eval-steps`; không thêm hai cờ này.
- Evaluation dùng điều kiện `step % 1280 == 0` trong code. Đây không phải cờ CLI hay 1280 optimizer updates; với batch 64, log trước có 12 lần đánh giá/epoch.
- Tất cả lệnh dưới đây là **train mới**, không resume. Không truyền `--use-checkpoint`; đặc biệt không dùng `--use-checkpoint False` vì parser cũ dùng `type=bool`.
- Các lệnh độc lập, copy **một khối vào một cell**. Không cần chạy toàn bộ liên tiếp.
- Output ở `outputs/t4_20260917_r1/`. Chạy lặp lại cùng phương pháp thì đổi **mọi** `t4_20260917_r1` trong cell thành `t4_20260917_r2` để không ghi đè.
- CSV và các đường dẫn feature trong CSV phải tồn tại. Các lệnh giả định môi trường Kaggle đã chạy được repo; không tự cài hay đổi thư viện.
- Nhãn T4 trong tên output chỉ là tên đặt: cần kiểm tra GPU thực tế trước khi chạy.

## Kiểm tra môi trường một lần trước khi train

```bash
!nvidia-smi
!cd /kaggle/working/VadCLIP && git rev-parse HEAD
!cd /kaggle/working/VadCLIP && git status --short
!cd /kaggle/working/VadCLIP && python -c "import torch; print('torch=', torch.__version__, 'cuda=', torch.version.cuda, 'cudnn=', torch.backends.cudnn.version()); print('gpu=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Lưu output kiểm tra cùng notebook. Đối chiếu cùng commit và thư viện giữa các run; cùng seed và cùng GPU không tự bảo đảm lặp lại đúng kết quả. Không tự pull hoặc đổi commit giữa các phương pháp trong một đợt so sánh.

**Lưu ý tài liệu cũ:** README local đang ghi train liên tục qua epoch, nhưng `train_ucf.py` thực tế vẫn nạp lại best model cuối epoch khi có evaluation. Baseline gốc cũng có hành vi này. Các lệnh sau giữ code hiện tại, không sửa chính sách checkpoint.

## Danh sách cấu hình

| Mục | Phương pháp | Nguồn / trạng thái |
|---:|---|---|
| 1 | Baseline gốc | Có log lịch sử để đối chiếu |
| 2 | Top-K trung bình trong trainer thí nghiệm | Đối chứng cùng trainer, bổ sung |
| 3 | Top-K mềm, nhiệt độ cố định | Có log lịch sử để đối chiếu |
| 4 | Top-K nhiều tỷ lệ | Có log lịch sử để đối chiếu |
| 5 | Chọn số snippet thích nghi (AIS) | Có log lịch sử để đối chiếu |
| 6 | Chọn đoạn liên tiếp ở A từ epoch 6, không Conv1D | Có log lịch sử để đối chiếu |
| 7 | Conv1D và đoạn liên tiếp ở A từ epoch 6 | Có log lịch sử để đối chiếu |
| 8 | Top-K trung bình và phạt chênh lệch liền kề ở A | Có log lịch sử để đối chiếu |
| 9 | Top-K mềm và phạt chênh lệch liền kề ở A | Có log lịch sử để đối chiếu |
| 10 | Conv1D, đoạn liên tiếp và loss làm trơn ở A | Có log lịch sử để đối chiếu |
| 11 | Conv1D và đoạn liên tiếp chỉ ở A từ epoch 1 | Có log lịch sử để đối chiếu |
| 12 | Conv1D cả C/A, chỉ A chọn đoạn liên tiếp | Có log lịch sử để đối chiếu |
| 13 | Chọn đoạn liên tiếp ở cả C/A, không Conv1D | Có log lịch sử để đối chiếu |
| 14 | Conv1D và đoạn liên tiếp ở cả C/A | Có log lịch sử để đối chiếu |
| 15 | Top-K mềm với nhiệt độ A giảm từ 2 xuống 1 | Có log lịch sử để đối chiếu |
| 16 | Top-K mềm và loss xếp hạng ở C | Thiết kế đã có code |
| 17 | Phụ lục: chọn độc lập hai nhánh bằng Dual-K | Phụ lục, cấu hình thăm dò |

Các lệnh tái dựng cơ chế theo header log và CLI hiện tại; không bảo đảm bitwise tái hiện code/thư viện lịch sử. Các bản rerun cùng cấu hình dùng chung một lệnh, chỉ đổi thư mục output.

## 1. Baseline gốc

Các log [ucf_mean.txt](../../logs/ucf_mean.txt) và `ucf_baseline_original_seed234_rerun*.txt`. Dùng file gốc, không thay bằng trainer variants.

```bash
!cd /kaggle/working/VadCLIP && \
mkdir -p model outputs/t4_20260917_r1 && \
set -o pipefail && \
python -u src/ucf_train.py \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --seed 234 \
  --batch-size 64 \
  --max-epoch 10 \
  --model-path outputs/t4_20260917_r1/baseline_original.pth \
  --checkpoint-path outputs/t4_20260917_r1/baseline_original_checkpoint.pth \
  2>&1 | tee outputs/t4_20260917_r1/baseline_original.log
```

## 2. Top-K trung bình trong trainer thí nghiệm

Đối chứng bổ sung trên cùng trainer với các biến thể; không gọi đây là tái hiện chính xác baseline gốc.

```bash
!cd /kaggle/working/VadCLIP && \
mkdir -p model outputs/t4_20260917_r1 && \
set -o pipefail && \
python -u experiments/topk_variants/train_ucf.py \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --seed 234 \
  --batch-size 64 \
  --max-epoch 10 \
  --topk-pooling mean \
  --temporal-smoothness-branch none \
  --model-path outputs/t4_20260917_r1/mean_control.pth \
  --checkpoint-path outputs/t4_20260917_r1/mean_control_checkpoint.pth \
  --log-path outputs/t4_20260917_r1/mean_control.log
```

## 3. Top-K mềm, nhiệt độ cố định

Đối chiếu [ucf_soft.txt](../../logs/ucf_soft.txt), [ucf_soft_rerun_t4.txt](../../logs/ucf_soft_rerun_t4.txt). Chọn K vị trí rời rạc rồi tổng hợp bằng trọng số softmax trên cả C và A.

```bash
!cd /kaggle/working/VadCLIP && \
mkdir -p model outputs/t4_20260917_r1 && \
set -o pipefail && \
python -u experiments/topk_variants/train_ucf.py \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --seed 234 \
  --batch-size 64 \
  --max-epoch 10 \
  --topk-pooling soft \
  --c-topk-temperature 1.0 \
  --a-topk-temperature 1.0 \
  --a-topk-temperature-schedule constant \
  --temporal-smoothness-branch none \
  --model-path outputs/t4_20260917_r1/soft.pth \
  --checkpoint-path outputs/t4_20260917_r1/soft_checkpoint.pth \
  --log-path outputs/t4_20260917_r1/soft.log
```

## 4. Top-K nhiều tỷ lệ

Đối chiếu [ucf_multi_k.txt](../../logs/ucf_multi_k.txt). Tổng hợp các tỷ lệ 1%, 5%, 10%, 20%.

```bash
!cd /kaggle/working/VadCLIP && \
mkdir -p model outputs/t4_20260917_r1 && \
set -o pipefail && \
python -u experiments/topk_variants/train_ucf.py \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --seed 234 \
  --batch-size 64 \
  --max-epoch 10 \
  --topk-pooling multi_k \
  --multi-k-percentages 1 5 10 20 \
  --temporal-smoothness-branch none \
  --model-path outputs/t4_20260917_r1/multi_k.pth \
  --checkpoint-path outputs/t4_20260917_r1/multi_k_checkpoint.pth \
  --log-path outputs/t4_20260917_r1/multi_k.log
```

## 5. Chọn số snippet thích nghi (AIS)

Đối chiếu [ucf_ais.txt](../../logs/ucf_ais.txt). Không kết hợp AIS với soft hoặc multi_k.

```bash
!cd /kaggle/working/VadCLIP && \
mkdir -p model outputs/t4_20260917_r1 && \
set -o pipefail && \
python -u experiments/topk_variants/train_ucf.py \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --seed 234 \
  --batch-size 64 \
  --max-epoch 10 \
  --topk-pooling mean \
  --adaptive-instance-selection \
  --ais-score-threshold 0.9 \
  --ais-min-k 1 \
  --temporal-smoothness-branch none \
  --model-path outputs/t4_20260917_r1/ais.pth \
  --checkpoint-path outputs/t4_20260917_r1/ais_checkpoint.pth \
  --log-path outputs/t4_20260917_r1/ais.log
```

## 6. Chọn đoạn liên tiếp ở A từ epoch 6, không Conv1D

Đối chiếu [t2_temporal_start6.txt](../../logs/t2_temporal_start6.txt). C giữ Top-K rời rạc; epoch 1–5 A cũng giữ Top-K rời rạc.

```bash
!cd /kaggle/working/VadCLIP && \
mkdir -p model outputs/t4_20260917_r1 && \
set -o pipefail && \
python -u experiments/topk_variants/train_ucf.py \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --seed 234 \
  --batch-size 64 \
  --max-epoch 10 \
  --topk-pooling mean \
  --temporal-segment-topk \
  --temporal-segment-start-epoch 6 \
  --c-temporal-smoothing-kernel 1 \
  --temporal-smoothing-kernel 1 \
  --temporal-smoothness-branch none \
  --model-path outputs/t4_20260917_r1/segment_a_start6.pth \
  --checkpoint-path outputs/t4_20260917_r1/segment_a_start6_checkpoint.pth \
  --log-path outputs/t4_20260917_r1/segment_a_start6.log
```

## 7. Conv1D và đoạn liên tiếp ở A từ epoch 6

Đối chiếu [ucf_temporal_k_log.txt](../../logs/ucf_temporal_k_log.txt). Kernel A bằng 3; trước epoch 6 chưa kích hoạt đường segment và Conv1D A.

```bash
!cd /kaggle/working/VadCLIP && \
mkdir -p model outputs/t4_20260917_r1 && \
set -o pipefail && \
python -u experiments/topk_variants/train_ucf.py \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --seed 234 \
  --batch-size 64 \
  --max-epoch 10 \
  --topk-pooling mean \
  --temporal-segment-topk \
  --temporal-segment-start-epoch 6 \
  --c-temporal-smoothing-kernel 1 \
  --temporal-smoothing-kernel 3 \
  --temporal-smoothness-branch none \
  --model-path outputs/t4_20260917_r1/segment_a_conv3_start6.pth \
  --checkpoint-path outputs/t4_20260917_r1/segment_a_conv3_start6_checkpoint.pth \
  --log-path outputs/t4_20260917_r1/segment_a_conv3_start6.log
```

## 8. Top-K trung bình và phạt chênh lệch liền kề ở A

Đối chiếu [smooth_a_only.txt](../../logs/smooth_a_only.txt). Đây là loss làm trơn, không phải Conv1D; C/A vẫn chọn Top-K rời rạc.

```bash
!cd /kaggle/working/VadCLIP && \
mkdir -p model outputs/t4_20260917_r1 && \
set -o pipefail && \
python -u experiments/topk_variants/train_ucf.py \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --seed 234 \
  --batch-size 64 \
  --max-epoch 10 \
  --topk-pooling mean \
  --temporal-smoothness-branch a \
  --temporal-smoothness-start-epoch 1 \
  --a-temporal-smoothness-weight 0.05 \
  --model-path outputs/t4_20260917_r1/mean_smooth_a.pth \
  --checkpoint-path outputs/t4_20260917_r1/mean_smooth_a_checkpoint.pth \
  --log-path outputs/t4_20260917_r1/mean_smooth_a.log
```

## 9. Top-K mềm và phạt chênh lệch liền kề ở A

Đối chiếu [ucf_soft_smooth_a.txt](../../logs/ucf_soft_smooth_a.txt). Hệ số loss A = 0.05, bật từ epoch 1.

```bash
!cd /kaggle/working/VadCLIP && \
mkdir -p model outputs/t4_20260917_r1 && \
set -o pipefail && \
python -u experiments/topk_variants/train_ucf.py \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --seed 234 \
  --batch-size 64 \
  --max-epoch 10 \
  --topk-pooling soft \
  --c-topk-temperature 1.0 \
  --a-topk-temperature 1.0 \
  --a-topk-temperature-schedule constant \
  --temporal-smoothness-branch a \
  --temporal-smoothness-start-epoch 1 \
  --a-temporal-smoothness-weight 0.05 \
  --model-path outputs/t4_20260917_r1/soft_smooth_a.pth \
  --checkpoint-path outputs/t4_20260917_r1/soft_smooth_a_checkpoint.pth \
  --log-path outputs/t4_20260917_r1/soft_smooth_a.log
```

## 10. Conv1D, đoạn liên tiếp và loss làm trơn ở A

Đối chiếu [segment_conv3_smooth_a.txt](../../logs/segment_conv3_smooth_a.txt). Ba cơ chế cùng hoạt động ở A từ epoch 1; C giữ Top-K rời rạc.

```bash
!cd /kaggle/working/VadCLIP && \
mkdir -p model outputs/t4_20260917_r1 && \
set -o pipefail && \
python -u experiments/topk_variants/train_ucf.py \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --seed 234 \
  --batch-size 64 \
  --max-epoch 10 \
  --topk-pooling mean \
  --temporal-segment-topk \
  --temporal-segment-start-epoch 1 \
  --c-temporal-smoothing-kernel 1 \
  --temporal-smoothing-kernel 3 \
  --temporal-smoothness-branch a \
  --temporal-smoothness-start-epoch 1 \
  --a-temporal-smoothness-weight 0.05 \
  --model-path outputs/t4_20260917_r1/segment_a_conv3_smooth_a.pth \
  --checkpoint-path outputs/t4_20260917_r1/segment_a_conv3_smooth_a_checkpoint.pth \
  --log-path outputs/t4_20260917_r1/segment_a_conv3_smooth_a.log
```

## 11. Conv1D và đoạn liên tiếp chỉ ở A từ epoch 1

Đối chiếu [ucf_segment_conv1d_k3.txt](../../logs/ucf_segment_conv1d_k3.txt). Không cộng loss làm trơn.

```bash
!cd /kaggle/working/VadCLIP && \
mkdir -p model outputs/t4_20260917_r1 && \
set -o pipefail && \
python -u experiments/topk_variants/train_ucf.py \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --seed 234 \
  --batch-size 64 \
  --max-epoch 10 \
  --topk-pooling mean \
  --temporal-segment-topk \
  --temporal-segment-start-epoch 1 \
  --c-temporal-smoothing-kernel 1 \
  --temporal-smoothing-kernel 3 \
  --temporal-smoothness-branch none \
  --model-path outputs/t4_20260917_r1/segment_a_conv3.pth \
  --checkpoint-path outputs/t4_20260917_r1/segment_a_conv3_checkpoint.pth \
  --log-path outputs/t4_20260917_r1/segment_a_conv3.log
```

## 12. Conv1D cả C/A, chỉ A chọn đoạn liên tiếp

Đối chiếu [ucf_ca_conv1d_k3.txt](../../logs/ucf_ca_conv1d_k3.txt). C: Conv1D → Top-K rời rạc. A: Conv1D → đoạn K liên tiếp. Không phải cả hai nhánh cùng chọn đoạn liên tiếp.

```bash
!cd /kaggle/working/VadCLIP && \
mkdir -p model outputs/t4_20260917_r1 && \
set -o pipefail && \
python -u experiments/topk_variants/train_ucf.py \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --seed 234 \
  --batch-size 64 \
  --max-epoch 10 \
  --topk-pooling mean \
  --c-temporal-smoothing-kernel 3 \
  --temporal-segment-topk \
  --temporal-segment-start-epoch 1 \
  --temporal-smoothing-kernel 3 \
  --temporal-smoothness-branch none \
  --model-path outputs/t4_20260917_r1/conv3_ca_segment_a.pth \
  --checkpoint-path outputs/t4_20260917_r1/conv3_ca_segment_a_checkpoint.pth \
  --log-path outputs/t4_20260917_r1/conv3_ca_segment_a.log
```

## 13. Chọn đoạn liên tiếp ở cả C/A, không Conv1D

Đối chiếu [ucf_hard_contiguous_both.txt](../../logs/ucf_hard_contiguous_both.txt). C/A cùng chọn đoạn từ epoch 1.

```bash
!cd /kaggle/working/VadCLIP && \
mkdir -p model outputs/t4_20260917_r1 && \
set -o pipefail && \
python -u experiments/topk_variants/train_ucf.py \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --seed 234 \
  --batch-size 64 \
  --max-epoch 10 \
  --topk-pooling mean \
  --c-temporal-segment-topk \
  --c-temporal-segment-start-epoch 1 \
  --temporal-segment-topk \
  --temporal-segment-start-epoch 1 \
  --c-temporal-smoothing-kernel 1 \
  --temporal-smoothing-kernel 1 \
  --temporal-smoothness-branch none \
  --model-path outputs/t4_20260917_r1/segment_ca.pth \
  --checkpoint-path outputs/t4_20260917_r1/segment_ca_checkpoint.pth \
  --log-path outputs/t4_20260917_r1/segment_ca.log
```

## 14. Conv1D và đoạn liên tiếp ở cả C/A

Đối chiếu [ucf_contiguous_conv1d_k3_both.txt](../../logs/ucf_contiguous_conv1d_k3_both.txt). C/A cùng Conv1D kernel 3 rồi chọn đoạn K liên tiếp.

```bash
!cd /kaggle/working/VadCLIP && \
mkdir -p model outputs/t4_20260917_r1 && \
set -o pipefail && \
python -u experiments/topk_variants/train_ucf.py \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --seed 234 \
  --batch-size 64 \
  --max-epoch 10 \
  --topk-pooling mean \
  --c-temporal-segment-topk \
  --c-temporal-segment-start-epoch 1 \
  --temporal-segment-topk \
  --temporal-segment-start-epoch 1 \
  --c-temporal-smoothing-kernel 3 \
  --temporal-smoothing-kernel 3 \
  --temporal-smoothness-branch none \
  --model-path outputs/t4_20260917_r1/conv3_segment_ca.pth \
  --checkpoint-path outputs/t4_20260917_r1/conv3_segment_ca_checkpoint.pth \
  --log-path outputs/t4_20260917_r1/conv3_segment_ca.log
```

## 15. Top-K mềm với nhiệt độ A giảm từ 2 xuống 1

Đối chiếu [ucf_soft_a_tau_2to1.txt](../../logs/ucf_soft_a_tau_2to1.txt). Nhiệt độ A giảm trong epoch 1–4, giữ 1 từ epoch 4 trở đi; C giữ 1.

```bash
!cd /kaggle/working/VadCLIP && \
mkdir -p model outputs/t4_20260917_r1 && \
set -o pipefail && \
python -u experiments/topk_variants/train_ucf.py \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --seed 234 \
  --batch-size 64 \
  --max-epoch 10 \
  --topk-pooling soft \
  --c-topk-temperature 1.0 \
  --a-topk-temperature 1.0 \
  --a-topk-temperature-schedule linear \
  --a-topk-temperature-start 2.0 \
  --a-topk-temperature-start-epoch 1 \
  --a-topk-temperature-end-epoch 4 \
  --temporal-smoothness-branch none \
  --model-path outputs/t4_20260917_r1/soft_a_tau_2to1.pth \
  --checkpoint-path outputs/t4_20260917_r1/soft_a_tau_2to1_checkpoint.pth \
  --log-path outputs/t4_20260917_r1/soft_a_tau_2to1.log
```

## 16. Top-K mềm và loss xếp hạng ở C

Theo `SOFT_TOPK_RANKING_DESIGN.md`; chưa tìm thấy log ranking tương ứng trong các log gốc hiện có. Cộng loss xếp hạng vào BCE, không thay BCE/CE. Không ghép lịch nhiệt độ, Conv1D hoặc loss làm trơn vào ablation này.

```bash
!cd /kaggle/working/VadCLIP && \
mkdir -p model outputs/t4_20260917_r1 && \
set -o pipefail && \
python -u experiments/topk_variants/train_ucf.py \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --seed 234 \
  --batch-size 64 \
  --max-epoch 10 \
  --topk-pooling soft \
  --c-topk-temperature 1.0 \
  --a-topk-temperature 1.0 \
  --a-topk-temperature-schedule constant \
  --c-ranking-loss \
  --c-ranking-margin 0.2 \
  --c-ranking-weight 0.1 \
  --c-ranking-start-epoch 1 \
  --temporal-smoothness-branch none \
  --model-path outputs/t4_20260917_r1/soft_c_ranking.pth \
  --checkpoint-path outputs/t4_20260917_r1/soft_c_ranking_checkpoint.pth \
  --log-path outputs/t4_20260917_r1/soft_c_ranking.log
```

## 17. Phụ lục: chọn độc lập hai nhánh bằng Dual-K

Chỉ đưa vào để lưu đủ hướng đã bàn; không đưa lại vào báo cáo kết quả đã loại Dual-K. Đây là cấu hình hiện hành trong README, không khẳng định trùng mọi phiên bản Dual-K lịch sử. Budget 0.35 là giá trị thăm dò, chưa tối ưu.

```bash
!cd /kaggle/working/VadCLIP && \
mkdir -p model outputs/t4_20260917_r1 && \
set -o pipefail && \
python -u experiments/topk_variants/train_ucf.py \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --seed 234 \
  --batch-size 64 \
  --max-epoch 10 \
  --topk-pooling mean \
  --dual-k \
  --dual-k-evidence-normalization per_video \
  --dual-k-a-risk-scope target_class \
  --dual-k-c-threshold 0.5 \
  --dual-k-a-threshold 0.25 \
  --dual-k-c-temperature 0.15 \
  --dual-k-a-temperature 0.15 \
  --dual-k-c-budget 0.35 \
  --dual-k-a-budget 0.35 \
  --dual-k-c-lambda 0.0 \
  --dual-k-a-lambda 0.0 \
  --dual-k-dual-lr 0.01 \
  --dual-k-loss-weight 0.1 \
  --temporal-smoothness-branch none \
  --model-path outputs/t4_20260917_r1/dual_k.pth \
  --checkpoint-path outputs/t4_20260917_r1/dual_k_checkpoint.pth \
  --log-path outputs/t4_20260917_r1/dual_k.log
```

## Cấu hình lịch sử chưa thể chạy nguyên trạng trên code hiện tại

### Đoạn liên tiếp có trọng số

Log [t1_weighted_temporal.txt](../../logs/t1_weighted_temporal.txt) ghi: mean pooling, segment A từ epoch 1, kernel A = 1, weighted = True, temperature = 1.0, không loss làm trơn. Tuy nhiên parser hiện **không có** `--temporal-segment-weighted` và `--temporal-segment-temperature`; pooling hiện tại cũng không có đường weighted segment. Không đưa lệnh giả chạy được. Muốn rerun đúng cần khôi phục phiên bản hỗ trợ hoặc triển khai lại riêng, rồi kiểm tra trước.

### Làm trơn bằng Conv1D rồi Top-K rời rạc trên cả hai nhánh

C hiện hỗ trợ Conv1D trước Top-K rời rạc. A chỉ gọi Conv1D trong đường segment; chỉ đặt `--temporal-smoothing-kernel 3` mà không bật segment **không làm trơn A**. Vì vậy không thể biểu diễn cấu hình cả C/A đều Conv1D + Top-K rời rạc bằng CLI hiện tại. Mục 12 là C rời rạc/A liên tiếp; mục 14 là cả hai liên tiếp.

### Các thử nghiệm prototype

Nhóm [a0_top1.txt](../../logs/a0_top1.txt)–[a4_diverse_weighted_topk.txt](../../logs/a4_diverse_weighted_topk.txt) và `ucf_prototype*.txt` là chọn/tổng hợp **text prototype**, không phải cùng thí nghiệm chọn temporal snippet ở đây. Không trộn vào bảng lệnh này. Hard negative mining và consistency augmentation từng được trao đổi cũng không được coi là thử nghiệm đã có lệnh chỉ vì đã đề xuất ý tưởng.

## Cách dùng để đối chiếu kết quả

- Baseline gốc ở mục 1 là mốc tái hiện; mục 2 là đối chứng mean trong trainer variants. Hai script không hoàn toàn giống nhau, nên không đánh đồng chỉ vì cùng mean pooling.
- Soft cố định ở mục 3 là đối chứng trực tiếp cho nhiệt độ thay đổi (mục 15) và ranking (mục 16).
- Conv1D là trung bình trượt cố định, không phải lớp có trọng số học. Loss làm trơn liền kề là cơ chế khác.
- Test vẫn dùng raw scores theo evaluator gốc; các flag temporal trong các lệnh này tác động ở training.
- Chưa chạy training T4 trong phiên tổng hợp lệnh này. Kiểm tra CLI không thay thế kiểm tra dữ liệu, GPU và toàn bộ training trên Kaggle.
