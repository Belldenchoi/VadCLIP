# VadCLIP + nhánh CNN đa tỉ lệ độc lập + L1

Thí nghiệm riêng trong `experiments/cnn_l1_branch/`, có CLI, train/evaluate,
checkpoint và log riêng. Không thêm cờ hoặc thay trainer trong `topk_variants`.
`src/` và thí nghiệm GRF/MSC hiện có giữ nguyên.

```text
Feature CLIP .npy → LGT gốc → H [B,T,512]
                             ├→ mlp2 + classifier C gốc
                             ├→ visual prompt + alignment A gốc
                             └→ 8 Conv1D song song, k=2,3,4,5,6,7,8,9
                                32 channels/nhánh, không GELU sau CNN
                                → concat 256 channels
                                → max theo thời gian trên vị trí hợp lệ
                                → FC 256→2 → CE video Normal/Abnormal
```

Head CNN lấy từ `Finetune-VadCLIP` commit `5610078`. Không đưa CNN score vào
C/A hoặc visual prompt. LGT chỉ chạy một lần mỗi batch; CE của CNN cập nhật
nhánh mới và LGT chung, không có đường gradient trực tiếp đến các head C/A/text.
Giữ kiến trúc C/A không có nghĩa đóng băng trọng số: joint training có thể làm
score của chúng thay đổi qua LGT.

```text
L_total = L_reference
        + cnn_loss_weight × CE(CNN_video_logits, binary_video_label)
        + cnn_l1_weight × sum(abs(w_FC_Abnormal - w_FC_Normal))
```

Mặc định `--reference temporal_a`: C Hard Top-K mean gốc, A Conv1D cố định k3
và best contiguous segment từ epoch 1, TV-A=0,05 và text separation gốc.
`--reference original` dùng Hard Top-K mean ở cả C/A và không TV-A.
Cả hai dùng `K=floor(T/16)+1` của reference, không chuyển C sang BCE video
của repo nguồn. CNN vẫn có pooling/loss riêng như sơ đồ.

Các hàm pooling, TV và evaluator C/A được **tái sử dụng chỉ đọc** từ reference;
không sửa các file đó. `reference.py` kiểm tra parity giá trị/gradient với C/A
hiện tại. Không mang các cờ shift, PCA, ranking, margin hoặc Dual-K vào CLI này.

## Cấu hình

| Tham số | Mặc định |
| --- | --- |
| `--cnn-mode` | `multiscale`; `none` là đối chứng không CNN |
| `--cnn-kernel-sizes` | `2 3 4 5 6 7 8 9` |
| `--cnn-channels-per-branch` | `32` |
| `--cnn-activation` | `none` |
| `--cnn-loss-weight` | `1.0` |
| `--cnn-l1-weight` | `1e-4` |
| `--cnn-l1-target` | `delta` |
| LR / optimizer | `2e-5` / AdamW, weight decay `0.01` |
| Scheduler | giảm ×0,1 sau epoch 4 và 8 |
| Epoch / seed | `10` / `234` |
| Batch | `64 Normal + 64 abnormal` |
| AMP / accumulation | tắt / 1 |

`delta` phạt tổng `|w_Abnormal - w_Normal|`; `weight` phạt tổng `|FC.weight|`.
Không phạt bias, Conv1D hoặc LGT. L1 khuyến khích sparsity, chưa tự prune kernel.
CNN dùng cùng optimizer/LR với reference. Head được khởi tạo với RNG cô lập để
không làm lệch khởi tạo backbone hoặc luồng dữ liệu giữa các đối chứng.

## Cell Kaggle

Giữ các cell setup/CSV của notebook hiện có. Cập nhật repo trước khi chạy:

```bash
git -C /kaggle/working/VadCLIP pull --ff-only origin main
```

CSV trỏ tới feature CLIP đã trích xuất, không phải feature đã qua LGT.

Một cell chạy một thí nghiệm Temporal-A + CNN + L1:

```python
!cd /kaggle/working/VadCLIP && \
python -u experiments/cnn_l1_branch/train.py \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --output-dir outputs/cnn_l1_branch/temporal_a_cnn_delta_l1e4_s234_r1 \
  --reference temporal_a --seed 234 --batch-size 64 --max-epoch 10 --lr 2e-5 \
  --cnn-mode multiscale --cnn-loss-weight 1.0 \
  --cnn-kernel-sizes 2 3 4 5 6 7 8 9 \
  --cnn-channels-per-branch 32 --cnn-activation none \
  --cnn-l1-weight 1e-4 --cnn-l1-target delta
```

Đối chứng dùng cùng lệnh và seed, đổi `--output-dir` cho mỗi run:

- `--cnn-mode none`: reference không CNN.
- `--cnn-mode multiscale --cnn-l1-weight 0`: reference + CNN, chưa L1.
- `--cnn-mode multiscale --cnn-l1-weight 1e-4`: reference + CNN + L1.

Chấm lại checkpoint; kiến trúc được đọc tự động từ checkpoint:

```python
!cd /kaggle/working/VadCLIP && \
python -u experiments/cnn_l1_branch/evaluate.py \
  --checkpoint outputs/cnn_l1_branch/temporal_a_cnn_delta_l1e4_s234_r1/best.pt \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv
```

Nếu chuyển máy, có thể ghi đè `--gt-path`, `--gt-segment-path`, `--gt-label-path`
trong lệnh evaluate. Không cần bật lại các cờ CNN hoặc L1 khi evaluate.

## Kiểm tra accuracy của riêng CNN trên tập training

Chấm một checkpoint cố định bằng `model.eval()` và inference-only. Dùng chính
`process_feat` của training, toàn bộ Normal/Abnormal views trong CSV, không
shuffle và **không bỏ batch cuối**. Không dùng test/frame GT, không chạy C/A
hoặc text head, không cập nhật trọng số và không train lại.

```python
!cd /kaggle/working/VadCLIP && \
python -u experiments/cnn_l1_branch/evaluate_train.py \
  --checkpoint outputs/cnn_l1_branch/temporal_a_cnn_delta_l1e4_s234_r1/current.pt \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --batch-size 64
```

`current.pt` là trọng số cuối epoch trước khi reload best, phù hợp để chấm CNN
cuối training. Đổi thành `best.pt` để chấm checkpoint chọn theo test AUC1 của C.
`last.pt` trong run có evaluate lưu model **sau reload best**, nên epoch metadata
của last không đồng nghĩa trọng số CNN cuối epoch đó.

In accuracy tổng, accuracy Normal/Abnormal, balanced accuracy, precision/recall/F1
Abnormal, CE trung bình và ma trận nhầm lẫn (hàng=nhãn thật, cột=dự đoán;
thứ tự Normal, Abnormal). Các metric phần trăm nằm trong 0–100.
JSON mặc định là `current.cnn_train_metrics.json` cạnh checkpoint; có thể đổi
bằng `--output-path`. Một mẫu là một feature crop/flip view trong CSV, không
phải một frame hoặc một video gốc duy nhất. Nếu CSV có 16.100 view, đánh giá
đủ 16.100, thay vì 16.000 view/epoch của các batch cân bằng/drop-last khi train.

`cnn_video_accuracy` trong log train là trung bình batch trong khi model đang
được cập nhật. Nó khác phép chấm cố định trên toàn training này.

## Policy, log và checkpoint

Giữ lịch evaluate và policy của reference đang dùng: zero-based batch index
`i * batch_size * 2` chia hết 1280 và khác 0. Với batch 64, evaluate sau batch
11,21,... mỗi epoch; chọn **best test AUC1**, không phải validation độc lập.
Cuối epoch lưu current weights, sau đó nạp best model-only như reference,
giữ optimizer hiện tại. Nhánh CNN được lưu/nạp cùng các nhánh C/A.

Evaluator dùng raw C/A scores, repeat 16 và mAP gốc. Không trộn CNN score,
không đổi AUC1/AP1/AUC2/AP2/mAP. `frame_logits` của CNN dùng cùng FC trước
pooling; không có loss frame hoặc nhãn frame khi train. Chưa thêm metric CNN test.

Mỗi output directory có:

- `config.json`, `train.log`, `history.jsonl`: cấu hình và loss từng epoch.
- `best.pt`: model tốt nhất theo test AUC1, dùng để evaluate.
- `current.pt`: model cuối epoch trước khi reload best.
- `last.pt`: model thực tế sau reload, optimizer, scheduler, scaler và RNG,
  để resume epoch tiếp theo.

Resume bằng cùng lệnh train và output, thêm `--resume <output-dir>/last.pt`;
`--max-epoch` phải lớn hơn epoch đã hoàn thành. Các cấu hình loss/model/data
khác bị từ chối. Không resume từ `best.pt` và không ghi đè run đã có.
Chỉ bảo đảm resume ở ranh giới epoch với cùng runtime/worker/data, không mid-batch.

`--skip-eval` dành cho smoke/train-only: không chọn best hoặc reload, kết quả
là `last.pt`. Log có CE CNN, L1 thô, hai loss đã nhân hệ số, loss C/A/text/TV
và trung bình epoch. `cnn_video_accuracy` là tỷ lệ 0–1 trên batch train.

## Kiểm tra CPU

```bash
python -B -m unittest discover -s experiments/cnn_l1_branch/tests -v
python -B -m unittest discover -s experiments/topk_variants/tests -v
```

Kiểm tra head nguồn, padding/kernel chẵn, gradient, C/A không đổi khi gắn head,
parity loss reference, engine riêng, control không CNN, CLI, checkpoint và resume.
Chưa có kết quả training GPU/AUC của cấu hình ghép mới.
