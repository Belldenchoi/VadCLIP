# Chạy nhánh representation phụ: đối chứng / standard / mean-shifted

Đọc [thiết kế và công thức](THIET_KE_NHANH_MSC_2026-10-26.md).
Đây là lệnh cho code mới ở `experiments/msc_branch/`; cần chuyển code đã cập
nhật sang Kaggle trước khi chạy. Chưa có kết quả training GPU của thí nghiệm này.

Giữ cùng feature/CSV, GPU và thư viện giữa các mode. Kiểm tra GPU thật bằng
`!nvidia-smi`, lưu torch/CUDA/cuDNN, commit và diff cùng notebook. Các lệnh
giả định hai CSV từ lần Kaggle trước đã tồn tại và feature đã giải nén.

Chạy ba cell với seed 234; sau đó thay **mọi** `234` bằng `3407`, rồi `2026`
(cả seed và output): 9 run, tuần tự, một process/GPU. Nếu rerun cùng seed,
đổi `msc_20261026_r1` sang tên mới; trainer từ chối ghi đè thư mục có dữ liệu.
Mỗi khối dưới là **một cell**; không chèn dòng trống giữa `&& \` và `python`.

Giữ CNN memory both/k3 ở cả ba mode. Không bật thêm Temporal-A, PCA, ranking,
AMP, accumulation hoặc đổi LR riêng một mode. Trainer này train liên tục
như CNN memory, không reload best mỗi epoch.

## 1. Đối chứng: cùng nhánh MLP nhưng tắt loss mới

```bash
!cd /kaggle/working/VadCLIP && \
python -u experiments/msc_branch/train.py \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --aux-branch both --cnn-kernel 3 \
  --seed 234 --batch-size 64 --max-epoch 10 \
  --contrastive-mode none \
  --output-dir outputs/msc_20261026_r1/none_seed234
```

## 2. Contrastive thường trên representation sau MLP

```bash
!cd /kaggle/working/VadCLIP && \
python -u experiments/msc_branch/train.py \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --aux-branch both --cnn-kernel 3 \
  --seed 234 --batch-size 64 --max-epoch 10 \
  --contrastive-mode standard --contrastive-start-epoch 3 \
  --contrastive-weight 0.01 --contrastive-temperature 0.1 \
  --representation-hidden 256 --representation-dim 128 --representation-lr 0.0002 \
  --output-dir outputs/msc_20261026_r1/standard_seed234
```

## 3. Mean-shifted contrastive trên cùng representation

```bash
!cd /kaggle/working/VadCLIP && \
python -u experiments/msc_branch/train.py \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --aux-branch both --cnn-kernel 3 \
  --seed 234 --batch-size 64 --max-epoch 10 \
  --contrastive-mode mean_shifted --contrastive-start-epoch 3 \
  --contrastive-weight 0.01 --contrastive-temperature 0.1 \
  --representation-hidden 256 --representation-dim 128 --representation-lr 0.0002 \
  --center-videos 128 --center-snippets 32 --center-seed 0 \
  --output-dir outputs/msc_20261026_r1/mean_shifted_seed234
```

## Preflight và test lại

Trước training, có thể copy cell định chạy và thêm `--preflight`. Chỉ kiểm
tra dữ liệu, không tải CLIP hoặc tạo run training. Nếu chưa có CSV Kaggle,
dùng `experiments/cnn_memory/prepare_csv.py` như hướng dẫn CNN memory.

Test checkpoint mean-shifted:

```bash
!cd /kaggle/working/VadCLIP && \
python experiments/msc_branch/evaluate.py \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --checkpoint outputs/msc_20261026_r1/mean_shifted_seed234/best.pt \
  --log-path outputs/msc_20261026_r1/mean_shifted_seed234/evaluate.log
```

Evaluator đọc kiến trúc từ checkpoint. C/A vẫn xuất raw score; MLP mới không
chạy lúc test. Checkpoint mới không dùng evaluator/checkpoint của CNN cũ.

Cả train và evaluate checkpoint đều gọi evaluator dùng chung ở
`experiments/topk_variants/test_ucf.py::test` qua adapter CNN: giữ chunk/mask,
sigmoid C, 1-softmax Normal của A, repeat 16 và mAP IoU 0.1–0.5 như bản gốc.
Cập nhật đồng bộ `msc_branch`, `cnn_memory` và `topk_variants/test_ucf.py`
trước khi chạy; câu lệnh không đổi.

Resume cuối epoch: giữ cả `best.pt` và `last.pt`, chạy lại đúng cell cũ với
cùng output, thêm `--resume outputs/.../last.pt`. Có thể tăng `--max-epoch`;
không đổi mode, temperature, kích thước MLP, dữ liệu, seed hoặc lịch loss.
Tâm Normal được phục hồi, không tính lại.

## Cần đọc gì trong log?

- `loss1`, `loss2`, `loss3`: BCE C, cross-entropy A, text separation.
- `loss_memory`, `weighted_memory`: loss memory hiện tại.
- `loss_contrastive`, `weighted_contrastive`: loss mới và phần cộng vào tổng.
- `anchors_used`, `anchors_without_partner`, `anchor_sources`, `normal_keys`:
  mức độ batch thực sự có cặp để học. Nhiều anchor thiếu partner thì loss
  không được sử dụng đầy đủ; không tự đổi sampling giữa các mode.
- `near_center_skipped`, `comparison_norm`, `positive_cosine`,
  `negative_cosine`: chẩn đoán hình học của nhánh phụ.
  `comparison_norm` là norm trước lần chuẩn hóa cuối: norm z ở standard,
  norm z−c ở mean_shifted.
- `center_calibrated`: chỉ một lần từ epoch 3 của mean_shifted; ghi số nguồn
  Normal train, số snippet, norm tâm và fingerprint các nguồn đã lấy.
- `epoch_summary`: tiền tố `avg_` là trung bình trên toàn bộ batch của epoch.
- `metrics.jsonl`, `best.pt`, `last.pt`: cùng protocol CNN memory; chọn bằng
  test AUC1 từ epoch 3, chưa phải validation độc lập.

So mean_shifted−standard và standard−none **ghép cùng seed**, rồi báo mean/std.
Không ghép đỉnh AUC1 và AUC2 ở hai checkpoint khác nhau thành một bộ kết quả.
Đây là các giá trị hyperparameter khởi đầu, không phải cấu hình đã tối ưu.
