# VadCLIP gốc đầy đủ + nhánh CNN đa tỉ lệ độc lập + L1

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
L_original = L_C (CLAS2) + L_A (CLASM) + L_text
L_total = L_original
        + cnn_loss_weight × CE(CNN_video_logits, binary_video_label)
        + cnn_l1_weight × sum(abs(w_FC_Abnormal - w_FC_Normal))
```

Trainer này chỉ nhận `--reference original` (cũng là mặc định): dùng toàn bộ
`src/model.py::CLIPVAD`, gồm LGT, C, visual prompt và alignment A. C/A giữ Hard
Top-K mean gốc với `K=floor(T/16)+1`; C dùng sigmoid → Top-K mean → BCE xác suất,
A dùng Top-K mean theo từng lớp → cross-entropy, cộng text separation `/13 × 0.1`
đúng `src/ucf_train.py`. Không thêm clamp vào BCE của bản gốc.
Không có segment pooling, smoothing logits A hoặc TV loss của Temporal-A.
Các Conv1D vốn có trong LGT gốc vẫn giữ nguyên; CNN mới có pooling/loss riêng.

`reference.py` được kiểm tra giá trị/gradient trực tiếp với các hàm trong
`src/ucf_train.py`; đối chứng tắt CNN được so cả quá trình cập nhật và reload best
với trainer gốc. Evaluator raw C/A và logger được **tái sử dụng chỉ đọc** từ
`topk_variants`, không bật cơ chế Top-K biến thể nào. Không mang các cờ shift,
PCA, ranking, margin hoặc Dual-K vào CLI này.

**Run cũ có `reference=temporal_a` là thí nghiệm Temporal-A + CNN + L1.**
Không tính kết quả đó thành kết quả mô hình gốc. Cần train mới vào output directory
mới, không resume từ checkpoint Temporal-A. Hai script evaluate vẫn đọc được
checkpoint cũ và ghi rõ `training_reference` để nhận diện phương pháp đã train.

## Cấu hình

| Tham số | Mặc định |
| --- | --- |
| `--reference` | `original` (lựa chọn duy nhất) |
| `--cnn-mode` | `multiscale`; `none` là đối chứng không CNN |
| `--cnn-kernel-sizes` | `2 3 4 5 6 7 8 9` |
| `--cnn-channels-per-branch` | `32` |
| `--cnn-activation` | `none` |
| `--cnn-loss-weight` | `1.0` |
| `--cnn-l1-weight` | `1e-4` |
| `--cnn-l1-target` | `delta` |
| `--cnn-temporal-weight` | `0`; bật thử nghiệm giám sát yếu theo thời gian cho CNN |
| `--cnn-area-weight` | `0.1`; hệ số bên trong temporal loss, chỉ có tác dụng khi temporal weight > 0 |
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

Một cell chạy một thí nghiệm **VadCLIP gốc đầy đủ + CNN + L1**:

```python
!cd /kaggle/working/VadCLIP && \
python -u experiments/cnn_l1_branch/train.py \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --output-dir outputs/cnn_l1_branch/original_cnn_delta_l1e4_s234_r1 \
  --reference original --seed 234 --batch-size 64 --max-epoch 10 --lr 2e-5 \
  --cnn-mode multiscale --cnn-loss-weight 1.0 \
  --cnn-kernel-sizes 2 3 4 5 6 7 8 9 \
  --cnn-channels-per-branch 32 --cnn-activation none \
  --cnn-l1-weight 1e-4 --cnn-l1-target delta
```

Đối chứng dùng cùng lệnh và seed, đổi `--output-dir` cho mỗi run:

- `--cnn-mode none`: mô hình VadCLIP gốc không CNN.
- `--cnn-mode multiscale --cnn-l1-weight 0`: VadCLIP gốc + CNN, chưa L1.
- `--cnn-mode multiscale --cnn-l1-weight 1e-4`: VadCLIP gốc + CNN + L1.

Chấm lại checkpoint; kiến trúc được đọc tự động từ checkpoint:

```python
!cd /kaggle/working/VadCLIP && \
python -u experiments/cnn_l1_branch/evaluate.py \
  --checkpoint outputs/cnn_l1_branch/original_cnn_delta_l1e4_s234_r1/best.pt \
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
  --checkpoint outputs/cnn_l1_branch/original_cnn_delta_l1e4_s234_r1/current.pt \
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

## Kiểm tra feature selection có giúp dự đoán bất thường

Chạy `evaluate_selection.py` trên **video test chưa từng train**, không cập nhật
trọng số. Script kiểm tra trùng ID video giữa train/test sau khi bỏ hậu tố crop;
khác crop của cùng video vẫn bị từ chối. Kiểm tra này không dò trùng nội dung
feature hoặc chứng minh dataset hoàn toàn không rò rỉ.

L1 hiện tại tác động lên 256 kênh sau CNN, không chọn cứng các chiều CLIP 512-D.
Với `R[t,j]` là response kênh `j`, `z[j]=max_t R[t,j]` và
`delta_w = w_Abnormal - w_Normal`, quyết định video là:

```text
video_margin = delta_bias + sum_j delta_w[j] * z[j]
```

Script xếp kênh bằng `abs(delta_w)` từ checkpoint, không dùng nhãn test để xếp.
Với K=32/64/128 và toàn bộ kênh, script giữ K kênh đầu hoặc đặt chúng về 0 sau
max pooling; so với giữ/xóa K kênh ngẫu nhiên, lặp 20 lần, giữ nguyên FC bias.
Khi xóa toàn bộ 256 kênh, score phải hằng theo bias: ROC-AUC đúng 50% và độ lệch
chuẩn AUC giữa các lần xóa ngẫu nhiên bằng 0. Script cộng trực tiếp các kênh còn
lại để tránh sai số phép trừ làm phát sinh thứ hạng giả khi không còn tín hiệu.
Đây là phép dò độ nhạy của chính CNN; can thiệp về 0 có thể tạo đầu vào khác
phân phối đã học và không chứng minh quan hệ nhân quả ở video gốc.

```python
!cd /kaggle/working/VadCLIP && \
python -u experiments/cnn_l1_branch/evaluate_selection.py \
  --checkpoint outputs/cnn_l1_branch/original_cnn_delta_l1e4_s234_r1/current.pt \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --gt-path list/gt_ucf.npy \
  --output-dir outputs/cnn_l1_branch/selection_original_r1 \
  --keep-channels 32 64 128 --random-repeats 20 --seed 234
```

Đọc kết quả theo ba câu hỏi:

- `full_cnn`: CNN có phân loại tốt các video mới ở mức video không?
- `keep_top_abs_delta` có giữ được AUC/AP tốt hơn `keep_random`, và
  `zero_top_abs_delta` có làm giảm chất lượng nhiều hơn `zero_random` không?
  Nếu có, các kênh được xếp cao chứa tín hiệu hữu ích cho quyết định CNN.
- `exploratory_cnn_timeline`: điểm CNN theo thời gian có ROC-AUC/AP tốt và
  tăng trong khoảng ground truth bất thường không? AUC ngẫu nhiên khoảng 50%;
  AP cần so với tỉ lệ frame bất thường được in trong kết quả. Xem cả
  `abnormal_video_frames_only` và đặc biệt `macro_within_abnormal_video`: nếu
  CNN chỉ cho điểm cao đều cả video bất thường, AUC trong mỗi video vẫn là 50%,
  dù AUC gộp toàn test có thể cao. Macro chỉ tính video có cả frame bình thường
  và bất thường, ghi rõ số video hợp lệ.

Timeline dùng FC tại **từng vị trí trước max pooling**, cùng `process_feat` của
training. Khi video dài hơn 256 feature, điểm mỗi bin được trải ngược theo
đúng biên uniform pooling, rồi repeat 16 để so với frame GT. Đây là phép chẩn
đoán có độ phân giải bị giới hạn bởi các bin; không phải evaluator raw C/A gốc.
`FC(max_t R)` khác `max_t FC(R)`; CNN chỉ được train bằng nhãn video, nên
video accuracy cao không bảo đảm timeline đúng. Đỉnh response cũng có thể dùng
thông tin ngữ cảnh qua LGT, không có nghĩa chỉ các frame tại đỉnh gây ra quyết định.

GT phải đúng thứ tự hàng test CSV; không sort/shuffle CSV. Script kiểm tra tổng
số frame và sự phù hợp nhãn video/frame, nhưng các kiểm tra đó không xác minh
được mọi hoán đổi thứ tự giữa các video bất thường.

Output riêng gồm:

- `metrics.json`: audit, video metrics, giữ/xóa kênh và đối chứng ngẫu nhiên,
  frame ROC-AUC/AP, số kênh có trọng số gần 0.
- `channel_weights.csv`: thứ hạng kênh, kernel tương ứng, trọng số delta và
  độ lớn đóng góp trên test; thứ hạng chỉ dùng trọng số đã train.
- `top_channel_evidence.csv`: 10 đóng góp lớn nhất theo trị tuyệt đối mỗi video,
  dấu đóng góp, vị trí max và tỉ lệ frame GT bất thường trong bin đó. Giá trị
  dương ủng hộ Abnormal; âm ủng hộ Normal. CSV này phục vụ diễn giải sau đánh giá.
- `videos.csv`, `scores.npz`: dự đoán video, pooled features, timeline và GT để kiểm tra lại.
- `timeline_examples.png`: bốn video bất thường và hai video bình thường đầu
  tiên theo CSV, vẽ score CNN và vùng GT. Không chọn ví dụ theo kết quả tốt nhất.

Checkpoint Temporal-A cũ vẫn dùng được để chẩn đoán, nhưng kết quả được ghi rõ
`training_reference=temporal_a`; không gọi đó là kết quả mô hình gốc + CNN.
Không chọn K hoặc điều chỉnh ngưỡng bằng test. Muốn quyết định cấu hình để dùng,
chọn trên validation tách theo video gốc. Muốn kết luận **L1 giúp cải thiện**,
cần thêm các run có/không L1 cùng protocol; muốn kết luận CNN giúp C/A, cần so
các ablation của C/A. Phép chấm một checkpoint này chưa trả lời được hai điều đó.

## Dùng feature đã chọn làm vector phân loại video

Mục tiêu này dùng đầu ra `pooled` **trước FC**, không dùng `frame_logits` làm vector:

```text
video → CLIP features → LGT đóng băng → CNN đóng băng → max pooling → z: 256-D
     → giữ cùng tập kênh S cho mọi video → z[S]: K-D → classifier MỚI → Normal/Abnormal
```

`evaluate_selection.py` trước đó xóa kênh rồi dùng lại FC cũ. Để kiểm tra chất
lượng **vector đặc trưng**, `probe_selected_features.py` train classifier mới
cho mỗi biểu diễn: đủ 256 chiều, K chiều được chọn và K chiều ngẫu nhiên.
Tất cả dùng cùng StandardScaler + LogisticRegression L2, C=1 mặc định, balanced
class weights. Scaler và classifier chỉ fit trên train. Tập kênh chọn bằng
`abs(delta_FC)` cố định từ checkpoint, không chọn riêng theo từng video hay nhãn test.

Xuất cả Normal và Abnormal. Dùng một view crop 5 cho mỗi video ở cả train/test:
CSV chuẩn cho 1.610 vector train và 290 vector test. Không coi 10 crop là 10 video
độc lập và không trộn crop giữa hai tập. Checkpoint CNN vẫn là checkpoint đã học
trước đó; bước này không cập nhật CNN hoặc C/A.

Cell xuất train, cần GPU nhưng không train lại backbone:

```python
!cd /kaggle/working/VadCLIP && \
python -u experiments/cnn_l1_branch/export_video_features.py \
  --checkpoint outputs/cnn_l1_branch/original_cnn_delta_l1e4_s234_r1/current.pt \
  --list /kaggle/working/ucf_CLIP_rgb_kaggle.csv --split train \
  --crop-index 5 --batch-size 64 \
  --output /kaggle/working/cnn_video_probe_r1/train_features.npz
```

Cell xuất test từ đúng checkpoint đó:

```python
!cd /kaggle/working/VadCLIP && \
python -u experiments/cnn_l1_branch/export_video_features.py \
  --checkpoint outputs/cnn_l1_branch/original_cnn_delta_l1e4_s234_r1/current.pt \
  --list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv --split test \
  --crop-index 5 --batch-size 64 \
  --output /kaggle/working/cnn_video_probe_r1/test_features.npz
```

Cell train classifier mới trên vector, chỉ cần CPU/scikit-learn:

```python
!cd /kaggle/working/VadCLIP && \
python -u experiments/cnn_l1_branch/probe_selected_features.py \
  --train-features /kaggle/working/cnn_video_probe_r1/train_features.npz \
  --test-features /kaggle/working/cnn_video_probe_r1/test_features.npz \
  --output-dir /kaggle/working/cnn_video_probe_r1/classifiers \
  --keep-channels 32 64 128 --regularization-c 1.0 --random-repeats 20 --seed 234
```

Hai cache được kiểm tra cùng SHA-256 checkpoint, preprocessing, crop, trọng số
FC, và không trùng video ID. File `scores.npz` của phép chẩn đoán timeline cũ
không đủ metadata/ID cho phép kiểm tra này; cần xuất cache bằng script trên.

Đọc `comparison.csv` và `metrics.json`: so `selected_refit` với `all_features_refit`
và `random_refit` cùng số chiều, dùng video ROC-AUC/AP, balanced accuracy, F1 và
confusion matrix. Chẳng hạn K=32 giữ chất lượng gần đủ 256 chiều sẽ cho biểu diễn
nhỏ hơn 8 lần; nếu không hơn random, chưa có bằng chứng cách chọn kênh này tốt hơn
chọn ngẫu nhiên. Bảng này không tự chọn K hoặc C tốt nhất trên test.

`features_selected_32.npz` (tương tự 64/128) chứa vector train/test 32 chiều thô,
nhãn, video IDs và danh sách kênh để dùng tiếp. `classifier_selected_32.npz`
chứa `channels`, `mean`, `scale`, `coef`, `intercept`, metadata và fingerprint
checkpoint. Với video mới, dùng đúng CNN checkpoint và preprocessing, lấy
`z[channels]`, chuẩn hóa `(z_selected - mean)/scale`, tính `margin = x @ coef + intercept`;
margin > 0 dự đoán Abnormal. CNN vẫn cần để tạo z, việc chọn 32 kênh không tự giảm
chi phí tính toàn bộ LGT/CNN.

**Giới hạn của checkpoint đang có:** đây là phép thử biểu diễn trên một CNN đã
train sẵn, không phải validation độc lập cho toàn bộ pipeline. Nếu CNN từng học
đủ 1.610 video train, tách validation từ các video đó sau khi train không biến
chúng thành video CNN chưa thấy. Trainer cũ cũng chọn checkpoint bằng test C-AUC.
Muốn kết luận tổng quát hóa độc lập: tách train/validation theo video trước khi
train CNN, giữ mọi crop cùng video trong một tập, chọn checkpoint/K/C bằng
validation video labels, rồi chấm test cuối. Nhãn frame không cần cho bước chọn
classifier video. Muốn kết luận lợi ích riêng của L1, dùng thêm CNN không L1 cùng protocol.

## Giảm tình trạng CNN chấm Abnormal kéo dài

Ở cấu hình mặc định, CNN chỉ học nhãn cả video qua `FC(max_t responses)`.
`frame_logits=FC(responses_t)` chưa có loss riêng. Do đó CNN có thể chấm cao gần
toàn bộ một video Abnormal, dù GT bất thường chỉ nằm trong một đoạn ngắn.
L1 trên FC chọn kênh; nó không phạt trực tiếp độ dài của vùng score cao.

Chế độ mới tùy chọn thêm **weak temporal objective chỉ cho CNN**, giữ kiến trúc,
pooling, loss gốc C/A và FC L1. Không bật Temporal-A, không thêm smoothing/TV.
Gradient mới tới CNN và LGT chung, nên trọng số/score C/A vẫn có thể thay đổi
gián tiếp khi joint training.

Với `m_t = frame_logit_Abnormal[t] - frame_logit_Normal[t]` trên vị trí hợp lệ:

```text
Video Normal:   l_v = mean_t softplus(m_t)                 # BCE với nhãn 0 ở mọi vị trí
Video Abnormal: l_v = softplus(-mean(topK(m_t)))           # BCE nhãn 1 cho bag Top-K
                K = floor(valid_length/16)+1
L_area = mean_video_Abnormal mean_t softplus(m_t)
L_temporal = mean_video(l_v) + cnn_area_weight * L_area
L_total = L_original + CE_CNN_video + lambda_L1 * L1_FC
        + cnn_temporal_weight * L_temporal
```

Area cost khuyến khích score cao tập trung ở ít vị trí; Top-K positive term
chống việc hạ mọi vị trí Abnormal xuống thấp. Dùng `softplus(m_t)` thay cho phạt
`sigmoid(m_t)` để plateau bão hòa gần 1 vẫn nhận gradient hạ score. Đây là soft
prior, không ép độ dài cố định hay dùng GT test làm nhãn train; chưa bảo đảm tìm
đúng vị trí/biên sự kiện. Padding bị loại trước khi tính loss.

Ý tưởng khuyến khích score thưa theo thời gian có tiền lệ trong
[Sultani et al., CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/html/Sultani_Real-World_Anomaly_Detection_CVPR_2018_paper.html).
Objective BCE + softplus-area ở đây là một biến thể thử nghiệm, không phải bản
chép nguyên ranking loss của bài báo đó.

Cell chạy **run mới**, hệ số khởi đầu cố định để ablation, chưa được xác nhận tốt
hơn trên GPU. Không resume checkpoint CNN/L1 cũ với objective mới:

```python
!cd /kaggle/working/VadCLIP && \
python -u experiments/cnn_l1_branch/train.py \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --output-dir outputs/cnn_l1_branch/original_cnn_temporal_area_s234_r1 \
  --reference original --seed 234 --batch-size 64 --max-epoch 10 --lr 2e-5 \
  --cnn-mode multiscale --cnn-loss-weight 1.0 \
  --cnn-l1-weight 1e-4 --cnn-l1-target delta \
  --cnn-temporal-weight 0.1 --cnn-area-weight 0.1
```

Ba đối chứng cùng seed/protocol, mỗi run dùng output riêng:

- CNN + FC L1 cũ: `--cnn-temporal-weight 0`.
- Thêm temporal BCE, không area: `--cnn-temporal-weight 0.1 --cnn-area-weight 0`.
- Temporal BCE + area: `--cnn-temporal-weight 0.1 --cnn-area-weight 0.1`.

Chấm `current.pt` cùng thời điểm với đối chứng. Policy chọn/reload best vẫn theo
test C-AUC như trainer gốc, không tự đổi sang chọn checkpoint bằng duration:

```python
!cd /kaggle/working/VadCLIP && \
python -u experiments/cnn_l1_branch/evaluate_selection.py \
  --checkpoint outputs/cnn_l1_branch/original_cnn_temporal_area_s234_r1/current.pt \
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \
  --test-list /kaggle/working/ucf_CLIP_rgbtest_kaggle.csv \
  --gt-path list/gt_ucf.npy \
  --output-dir /kaggle/working/cnn_temporal_area_eval_r1
```

`duration_metrics` báo ở hai ngưỡng định trước 0.5/0.9, không tự chọn ngưỡng bằng test:

- `predicted_to_gt_duration_ratio`: thời gian dự đoán Abnormal / thời gian GT;
  lớn hơn 1 gợi ý chấm quá rộng nhưng không chứng minh đã bao phủ đúng GT.
- `outside_gt_fpr_percent`: phần frame ngoài GT vẫn bị chấm Abnormal.
- `recall_percent`, `precision_percent`, `f1_percent`: phải đọc cùng duration;
  dự đoán ngắn đi nhưng recall mất thì chưa khắc phục được vấn đề.
- `normal_video_mean_flagged_fraction_percent`: mức báo cao trên video Normal.

Các số này có cả trong `videos.csv` ở ngưỡng 0.5 để tìm video bị kéo dài.
Baseline đã có `scores.npz` có thể tính lại duration bằng
`temporal_duration_metrics(video_labels, offsets, frame_gt, frame_margins)` trên CPU,
không cần chạy lại forward. Đồng thời so video AUC, macro within-video AUC/AP
và C/A gốc để kiểm tra tradeoff. Không dùng vùng GT của các ví dụ test để chọn
lambda/ép độ dài; muốn tối ưu localization cần validation có nhãn phù hợp.

Log có task, area, loss sau nhân hệ số và `cnn_abnormal_fraction_above_05`.
Thống kê train này không phải độ dài GT. Nếu score sụp xuống hết, positive Top-K
loss sẽ tăng; không coi tỷ lệ score cao giảm một mình là tiến bộ.
Checkpoint giữ `temporal_objective` và chặn resume khi đổi trọng số objective.
Mặc định tắt giữ đúng loss/gradient và checkpoint config cũ; resume baseline cũ
vẫn được. Sau khi train CNN mới, xuất lại vector và fit lại classifier riêng;
không trộn feature cache giữa hai checkpoint.

## Policy, log và checkpoint

Giữ lịch evaluate và policy của `src/ucf_train.py`: zero-based batch index
`i * batch_size * 2` chia hết 1280 và khác 0. Với batch 64, evaluate sau batch
11,21,... mỗi epoch; chọn **best test AUC1**, không phải validation độc lập.
Cuối epoch lưu current weights, sau đó nạp best model-only như trainer gốc,
giữ optimizer hiện tại. Nhánh CNN được lưu/nạp cùng các nhánh C/A.

Evaluator dùng raw C/A scores, repeat 16 và mAP gốc. Không trộn CNN score,
không đổi AUC1/AP1/AUC2/AP2/mAP. `frame_logits` của CNN dùng cùng FC trước
pooling; mặc định không có loss riêng tại từng vị trí. Khi bật CNN temporal
objective, có giám sát yếu từ nhãn video; vẫn không dùng nhãn frame để train.
Metric CNN test được chấm riêng bằng `evaluate_selection.py`.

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
là `last.pt`. Log có CE CNN, L1 thô, hai loss đã nhân hệ số, loss C/A/text
và trung bình epoch. `cnn_video_accuracy` là tỷ lệ 0–1 trên batch train.

## Kiểm tra CPU

```bash
python -B -m unittest discover -s experiments/cnn_l1_branch/tests -v
python -B -m unittest discover -s experiments/topk_variants/tests -v
```

Kiểm tra head nguồn, padding/kernel chẵn, gradient, C/A không đổi khi gắn head,
parity loss/gradient với trainer gốc (kể cả BCE bão hòa), engine riêng,
control không CNN khớp cập nhật/reload best của trainer gốc, CLI, checkpoint,
resume và chặn resume Temporal-A thành original.
Các kiểm tra CPU xác minh wiring và phép tính; không thay thế kết quả chạy
GPU với dataset/checkpoint thật. Luồng xuất vector + train classifier mới cần
được chạy trên Kaggle để có số liệu của phép thử biểu diễn này.
