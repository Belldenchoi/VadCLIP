# Phát triển Conv1D + đoạn liên tiếp A + loss làm trơn A

Các đường dẫn code và lệnh chạy trong tài liệu được tính từ gốc repository. Log đã lưu nằm trong [logs/](../../logs/); xem [mục lục báo cáo](../README.md).

Trạng thái: thiết kế nghiên cứu; chưa triển khai thuật toán mới, chưa chạy training.
Code được đọc tại HEAD `cc7dc7dd0388d7b78d09d833b6eea5658a850e7b` ngày 22/09/2026.
Không suy ra rằng các log lịch sử đều được tạo từ HEAD này.

## 1. Mốc thực nghiệm và phạm vi kết luận

| Mốc | AUC1 đỉnh | Nguồn |
|---|---:|---|
| VadCLIP trong paper | 88,02% | Table 2, AAAI 2024 |
| Baseline gốc rerun T4 | 87,9225% | [ucf_baseline_original_seed234_rerun.txt](../../logs/ucf_baseline_original_seed234_rerun.txt) |
| Cấu hình A hiện tại, T4 | 88,1147% | [segment_a_conv3_smooth_a.txt](../../logs/segment_a_conv3_smooth_a.txt), epoch 8, batch 10 |
| Cùng phương pháp A, P100 cũ | 87,3506% | [segment_conv3_smooth_a.txt](../../logs/segment_conv3_smooth_a.txt) |

Run T4 cao hơn số trong paper 0,0947 điểm phần trăm và cao hơn baseline T4
đã lưu 0,1922 điểm phần trăm. Hai run A chênh 0,7641 điểm phần trăm.
Đây là kết quả từng run, chưa phải bằng chứng cải thiện ổn định qua nhiều seed.
Nhãn GPU T4/P100 do người dùng xác nhận; header log chỉ ghi CUDA.

Nguồn paper: [VadCLIP, AAAI 2024](https://ojs.aaai.org/index.php/AAAI/article/download/28423/28826).
Paper ghi UCF-Crime dùng LR `1e-5`, 10 epoch và GPU RTX 3090; log hiện tại
dùng LR `2e-5`. Paper cho phép chọn cách chấm điểm từ C hoặc A cho đánh giá
coarse-grained; cần báo riêng AUC1/AUC2 và cố định quy tắc chọn trước thí nghiệm.
Không mô tả run hiện tại là tái lập nguyên xi mọi thiết lập trong paper.

## 2. Đóng băng cấu hình đang tốt làm mốc R

| Thành phần | Giá trị |
|---|---|
| C | Hard Top-K rời rạc, kernel 1, không loss làm trơn C |
| A | Conv1D trung bình cố định kernel 3, đoạn K liên tiếp tốt nhất từng lớp |
| K | `min(T, floor(T/16)+1)`; T là số vị trí hợp lệ sau tiền xử lý |
| Loss làm trơn A | L1 TV trên `1-softmax(logits2)[...,0]`, trọng số 0,05 |
| Kích hoạt | Epoch 1 cho segment và TV |
| Pooling | `mean` |
| Train | AdamW, LR 2e-5; milestones 4/8, gamma 0,1; 10 epoch |
| Batch | 64 normal + 64 anomaly từ hai loader |
| AMP / accumulation | Tắt / 1 |
| Evaluator | Score gốc, không Conv1D hoặc segment pooling lúc test |

Luồng A hiện tại:

```text
logits2 -> fixed Conv1D k3 -> best contiguous segment per class -> CLASM / loss2
logits2 -> 1 - P(normal) -> uniform L1 TV -> nhân 0,05 -> loss tổng
```

Giữ cách tính loss của C không có nghĩa đóng băng tham số C. Trong
`src/model.py::forward`, hai nhánh chia sẻ `visual_features`; `logits1` còn
tham gia tạo visual prompt cho A. Gradient từ loss A có đường ảnh hưởng tới
biểu diễn và C. Vì vậy cải tiến A có thể thay đổi AUC1, nhưng chỉ riêng log
không chứng minh đường gradient nào tạo ra mức tăng.

Một chi tiết thời gian: `src/utils/tools.py::process_feat` dùng trung bình
theo các bin đều khi video dài hơn 256 vị trí. Đoạn K liên tiếp lúc train là
liên tiếp trên chuỗi đã xử lý này, không nhất thiết là K snippet nguyên bản.
Test lại dùng `process_split`. Không diễn giải kernel 3 thành một khoảng giây
cố định cho mọi video.

## 3. Hướng ưu tiên: phân bố lại lực làm trơn theo thay đổi đặc trưng

### Giả thuyết

TV hiện tại phạt mọi cặp score liền kề như nhau. Có thể cần giữ score ổn định
khi hình ảnh tương tự, nhưng cho phép thay đổi nhiều hơn khi đặc trưng hình ảnh
thay đổi mạnh. Đây là tín hiệu gợi ý chuyển cảnh/nội dung, không phải nhãn biên
bất thường. Chuyển cảnh bình thường cũng có thể tạo khoảng cách đặc trưng lớn.

Thí nghiệm E1 chỉ thay loss TV của A; giữ Conv1D k3, selector, K, C và evaluator
như R. Không đồng thời đổi kernel, lịch lambda, kiến trúc hoặc thêm ranking loss.

### Công thức đề xuất

Với một video có T >= 2 vị trí hợp lệ:

- `x_t`: feature CLIP đầu vào sau `process_feat`, trước adapter học được.
- `v_t`: vector logits A tại thời điểm t.
- `p_t = 1 - softmax(v_t)[0]`: xác suất bất thường của A.
- `d_t = clamp(1 - cosine(x_t, x_{t+1}), 0, 2)`: khoảng cách nội dung liền kề.
- `tau > 0`: mức nhạy với khoảng cách đặc trưng.
- `w_min > 0`: sàn trọng số để không bỏ hoàn toàn cặp nào.

```math
w_t = w_{min} + (1-w_{min})\exp(-d_t/\tau),
\qquad
L_{A,weighted} = \frac{\sum_{t=1}^{T-1} w_t |p_{t+1}-p_t|}
                        {\sum_{t=1}^{T-1}w_t}.
```

Tính loss từng video rồi lấy trung bình các video có ít nhất hai vị trí hợp lệ,
giống cách loại video T=1 của TV hiện tại. Mọi padding đều bị loại.
Weights phải detach và không phụ thuộc logits được học, tránh cho mô hình tự
giảm trọng số để né regularizer. Tính bằng FP32; nếu feature hợp lệ có norm
gần 0, dùng weight 1 cho cặp đó và ghi số cặp fallback.

Chuẩn hóa theo tổng trọng số giữ đây là trung bình có trọng số. Khi mọi weight
bằng nhau, loss trở về TV cũ; cách này không làm yếu toàn bộ regularizer chỉ vì
toàn video có feature khác nhau mạnh. Nó vẫn thay đổi độ lớn loss thực tế nếu
weights tương quan với chênh lệch score, nên phải có đối chứng lambda.

Ví dụ với `p=[0.10,0.12,0.80]`, TV cũ là `(0.02+0.68)/2=0.35`.
Nếu weights là `[1,0.1]`, TV mới là `(0.02+0.068)/1.1=0.08`.
Mức phạt giảm chủ yếu ở cặp thứ hai. Ví dụ này minh họa phép tính,
không khẳng định cặp thứ hai luôn là biên bất thường thật.

Thiết lập thử ban đầu, chưa tối ưu: `tau=0.1`, `w_min=0.1`, `lambda_A=0.05`.
Trước training cần đo histogram khoảng cách/weights trên train: nếu weights
hầu hết giống nhau thì E1 gần như TV cũ. Không chọn tau dựa trên test.

### Đối chứng để hiểu nguyên nhân

1. R: TV đồng đều, lambda A 0,05.
2. E1: TV có trọng số đặc trưng, giữ lambda A 0,05.
3. E1-control: TV đồng đều, lambda được hiệu chỉnh trên train để xấp xỉ
   độ lớn regularizer E1; kiểm tra hiệu quả có chỉ đến từ giảm lực TV không.
4. Chỉ khi E1 có lợi: hoán vị weights trong từng video với RNG riêng, giữ
   phân bố weights nhưng phá quan hệ vị trí; không làm đổi RNG của loader/model.

Các đối chứng 3/4 là bước tiếp theo, không phải yêu cầu chạy tất cả ngay.
Conv1D k3 vẫn có thể làm mờ biên trong đường phân loại; thay TV không giải quyết
toàn bộ vấn đề này. Nếu kết quả ủng hộ giả thuyết, thí nghiệm E2 sau đó mới thay
fixed Conv1D bằng trung bình có trọng số đặc trưng, tách biệt khỏi E1.

## 4. Ablation cơ chế hiện tại trước khi ghép thêm thành phần

Tất cả hàng dưới giữ C ở baseline. `Segment A` là chọn đoạn K liên tiếp,
không phải Top-K rời rạc.

| ID | Segment A | Kernel A | TV A | Mục đích |
|---|---|---:|---:|---|
| B | Tắt | 1 | 0 | Đối chứng mean trong cùng trainer |
| T | Tắt | 1 | 0,05 | Tác động TV riêng |
| S | Bật từ epoch 1 | 1 | 0 | Tác động segment riêng |
| SC | Bật từ epoch 1 | 3 | 0 | Thêm Conv1D vào segment |
| ST | Bật từ epoch 1 | 1 | 0,05 | Thêm TV vào segment |
| R | Bật từ epoch 1 | 3 | 0,05 | Cấu hình đạt 88,1147% |
| E1 | Như R | 3 | 0,05, weighted | Chỉ thay cách tính TV |

Không gán B là baseline gốc của tác giả: baseline gốc chạy bằng
`src/ucf_train.py`; B chạy trong `experiments/topk_variants/train_ucf.py`.
Code hiện tại chưa hỗ trợ Conv1D A trước Top-K rời rạc, nên không đưa cấu hình
đó thành một lệnh có sẵn. Các hàng có log cũ trên GPU khác vẫn cần đối chứng
cùng môi trường nếu muốn tách hiệu ứng nhỏ.

## 5. Protocol và ngân sách đề xuất

### Hai mục tiêu đánh giá phải được ghi riêng

1. Đối chiếu lịch sử: giữ nguyên trainer/evaluator/checkpoint policy để so với
   các log đã có. Báo rõ best-test AUC là số mô tả run, không phải validation.
2. Kiểm chứng nghiên cứu: chốt cấu hình và checkpoint policy trước đánh giá test.
   Dùng validation độc lập nếu có nhãn thích hợp; nếu không có, dùng lịch train
   và checkpoint cuối được định trước. Không tự giả định có frame labels cho
   validation tách từ train chỉ có nhãn cấp video.

Hiện tại `train_ucf.py` lấy AUC1 từ test để lưu checkpoint tốt nhất rồi nạp lại
model đó ở cuối epoch. Do vậy test tham gia cả chọn model lẫn quỹ đạo train,
không chỉ dùng để báo cáo. Trainer gốc cũng có logic nạp lại best model.
Mọi thay đổi protocol phải áp dụng đồng đều cho baseline và phương pháp mới,
chạy lại cả hai; không so số dưới hai protocol như một ablation thuần thuật toán.
Không dùng `--skip-eval` để giả lập protocol chính thức mới.

### Gói đầu tiên có thể duyệt trước khi chạy

- So sánh baseline gốc, B và R; seeds đề xuất `[234,3407,2026]`: 9 run.
- T4, 10 epoch/run, LR 2e-5, batch-size flag 64, AMP tắt, accumulation 1.
- Một process training trên mỗi GPU; concurrency đề xuất 1.
- DataLoader workers 0 theo code hiện tại, không phải số run/seed.
- Không chạy lại P100 trong gói đầu này.
- Mỗi run dùng đường dẫn model/checkpoint/log riêng; không resume checkpoint cũ.
- Nếu triển khai E1: thêm 3 run ghép seed với R, sau khi chọn cùng protocol.
- Đây là ngân sách đề xuất, chưa được người dùng duyệt để thực thi.

Khóa feature/CSV và thứ tự dữ liệu, commit + diff đang dùng, dependencies,
GPU/CUDA/cuDNN/PyTorch, seed, số batch và checkpoint policy. Dùng snapshot code
đã lưu; không mặc định cùng seed bảo đảm bitwise giống nhau giữa môi trường.
Không thay LR về 1e-5 giữa chừng; nếu thử LR theo paper thì tạo nhánh so sánh
riêng cho cả baseline và R. Parser LR hiện chưa có `type=float`; khi cần CLI
override phải kiểm tra kiểu giá trị trước, không coi chuỗi CLI là float sẵn.

### Điều kiện tiếp tục hướng này

- Báo AUC1 từng seed, mean/std và chênh lệch ghép seed với baseline/R;
  3 seed chỉ là sàng lọc ban đầu, mở rộng lên 5 nếu hiệu ứng nhỏ hoặc không ổn định.
- Báo AUC2, AP1/AP2 và mAP tại cùng checkpoint chính; không ghép các đỉnh khác
  nhau thành kết quả của một model. Đỉnh phụ có thể báo riêng, phải ghi rõ.
- Lưu score từng video để xem video được cải thiện/bị giảm và false positives
  trên video normal; không tính ROC-AUC riêng trên một video chỉ có một nhãn.
- Đường score và TV chỉ là chẩn đoán, giảm TV tự nó không chứng minh AUC tăng.
- Nếu E1 không hơn R qua các seed, giữ R và không ghép thêm E2 để che kết quả âm.

## 6. Ánh xạ triển khai dự kiến

| File / hàm | Thay đổi dự kiến cho E1 |
|---|---|
| `temporal_smoothness.py::temporal_total_variation` | Giữ hàm cũ; thêm hàm weighted TV riêng, mask valid pairs |
| `temporal_smoothness.py::a_branch_temporal_smoothness` | Thêm đường weighted có feature input, mặc định vẫn uniform |
| `train_ucf.py::train`, nơi gọi smoothness A | Truyền `visual_features` đầu vào đã ghép, không lấy feature qua adapter |
| `options.py` | Thêm mode/tau/weight floor với kiểu số và validation rõ ràng |
| `training_log.py` và log cấu hình trong trainer | Ghi mode, weight statistics, uniform/weighted TV để audit |
| Checkpoint trong `train_ucf.py` | Lưu cấu hình TV mới; từ chối resume nếu cấu hình khác |
| `tests/test_temporal_smoothness.py` | Kiểm tra padding/T=1, weights đều khớp TV cũ, ví dụ số, gradient hữu hạn và weights detach |

Tên cờ mới chỉ được quyết định lúc triển khai; không có lệnh chạy E1 hợp lệ ở
thời điểm viết tài liệu này. Không sửa `src/model.py`, `topk_pooling.py` hoặc
evaluator trong ablation E1. Phần protocol là thay đổi riêng, áp dụng cho tất cả
cấu hình, không trộn vào thay đổi loss.

## 7. Phạm vi đóng góp nghiên cứu

Giả thuyết phát triển: ổn định bằng chứng ngữ nghĩa theo thời gian ở A trong khi
giữ cách pooling của C, rồi phân bố regularization theo nội dung hình ảnh.
Chưa gọi đây là thuật toán mới hoặc SOTA chỉ từ một run cao hơn 88,02%.
Temporal smoothness đã xuất hiện trong các nghiên cứu WSVAD, ví dụ
[MGFN, AAAI 2023](https://ojs.aaai.org/index.php/AAAI/article/download/25112/24884).
Các nghiên cứu về sự đầy đủ của sự kiện như
[Learning Event Completeness for Weakly Supervised Video Anomaly Detection](https://arxiv.org/abs/2506.13095)
cũng cần được đối chiếu trước khi chốt tuyên bố về tính mới. Tra cứu hiện tại
là định hướng ban đầu, chưa phải tổng quan đầy đủ.
