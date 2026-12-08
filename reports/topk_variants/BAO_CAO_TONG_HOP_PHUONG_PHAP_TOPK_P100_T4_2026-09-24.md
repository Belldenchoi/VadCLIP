# Báo cáo tổng hợp phương pháp Top-K

**Ngày tổng hợp: 24/09/2026 · Bộ dữ liệu: UCF-Crime · Phạm vi: phương pháp, cấu hình và ánh xạ code trong repository.**

Tài liệu trình bày baseline, các biến thể Top-K và tổ hợp Conv1D, đoạn liên tiếp, loss làm trơn. Các ví dụ số chỉ minh họa phép tính.

**Kết quả thực nghiệm nằm trong [file Excel đối chiếu P100–T4](KET_QUA_TOPK_P100_T4_2026-09-24_GOOGLE_SHEETS.xlsx)**: sheet `Ket_qua` ghi AUC1 cao nhất, epoch tương ứng và chênh lệch trước/sau rerun; sheet `Quanh_dinh` ghi tối đa 2 lần đánh giá trước và 2 lần sau lần đạt đỉnh đầu tiên của mỗi log, kèm vị trí nguồn.

## 1. Bài toán, ký hiệu và baseline

Mô hình học từ nhãn **cấp video**, nhưng khi đánh giá phải cho điểm bất thường theo thời gian. Pooling là bước gom nhiều score/logit theo thời gian thành một đại diện cấp video để tính loss.

| Ký hiệu | Ý nghĩa |
|---|---|
| `T` | Số vị trí thời gian hợp lệ sau tiền xử lý, không gồm padding |
| `t` | Chỉ số thời gian |
| `c` | Chỉ số lớp; lớp Normal ở vị trí 0 |
| `u_t` | Logit của C-branch tại thời điểm t |
| `v_t,c` | Logit của A-branch cho lớp c tại thời điểm t |
| `pC_t = sigmoid(u_t)` | Xác suất bất thường của C |
| `pA_t = 1 − softmax(v_t)[Normal]` | Xác suất bất thường của A |
| `K` | Số phần tử được pooling; mặc định `min(T, floor(T/16)+1)` |
| `H` | Độ rộng kernel làm trơn Conv1D, độc lập với K |

Ví dụ `T=256` thì `K=17`; `H=3` vẫn chỉ là cửa sổ làm trơn 3 vị trí, không phải số phần tử được chọn để pooling.

### 1.1. Tiền xử lý và hai nhánh

Feature CLIP được đọc từ `.npy`. Khi train, `process_feat` gom trung bình theo các bin đều nếu video dài hơn 256 vị trí, hoặc padding nếu ngắn hơn. Khi test, `process_split` chia video thành các khối để đánh giá. Vì vậy “K vị trí liên tiếp” khi train là trên chuỗi đã xử lý; không tự quy đổi thành K snippet nguyên bản hay một số giây cố định.

C tạo score phát hiện bất thường nhị phân. A tạo logits căn chỉnh hình ảnh–văn bản cho từng lớp. Hai nhánh chia sẻ biểu diễn hình ảnh; C còn tham gia visual prompt của A. Giữ cách pooling C như baseline **không có nghĩa đóng băng tham số C**: loss A vẫn có đường gradient ảnh hưởng đến biểu diễn và C.

### 1.2. Hard Top-K mean

Chọn K giá trị lớn nhất, không yêu cầu chúng liền kề, rồi lấy trung bình:

```math
I_c = \operatorname{TopKIndices}(x_{:,c}, K), \qquad
z_c = \frac{1}{K}\sum_{t\in I_c}x_{t,c}.
```

Với C, `x=pC` và chỉ có một kênh score. Với A, `x=v`, chọn và pooling riêng từng lớp. Ví dụ `[0,1; 0,9; 0,2; 0,8]`, minh họa với K=2, cho `(0,9+0,8)/2=0,85`.

Loss C là BCE giữa score video và nhãn Normal/Anomaly; loss A là cross-entropy giữa logits video và nhãn lớp. Tổng baseline gồm `L_C + L_A + L_text`, trong đó `L_text` là hạng ràng buộc embedding văn bản đang có trong code.

**Hai đối chứng cần phân biệt:** baseline gốc dùng `src/ucf_train.py`; mean-control dùng `experiments/topk_variants/train_ucf.py --topk-pooling mean` với các cơ chế bổ sung tắt. Cùng ý tưởng mean Top-K chưa bảo đảm hai trainer đồng nhất từng phép tính. Chưa có log mean-control độc lập được nhận diện trong bộ này; `mean_smooth_a.txt` có TV A nên không phải mean-control.


## 2. Các phương pháp thay đổi cách chọn hoặc pooling Top-K

### 2.1. Soft Top-K: chọn cứng, tổng hợp mềm

Vẫn lấy tập K phần tử lớn nhất như baseline. Sau đó dùng softmax theo thời gian **trong tập K đó** để tính trọng số:

```math
w_t = \frac{\exp(x_t/\tau)}{\sum_{j\in I}\exp(x_j/\tau)},\qquad
z=\sum_{t\in I}w_t x_t.
```

`tau` là nhiệt độ pooling: nhỏ hơn làm trọng số tập trung hơn vào điểm cao; lớn hơn làm trọng số đều hơn. Đây không phải bộ chọn mềm trên mọi vị trí của video. Trên A, thao tác được thực hiện riêng cho từng lớp.

Ví dụ hai logit `[1,3]`, `tau=1` cho trọng số xấp xỉ `[0,119;0,881]`, giá trị pooling `2,762` thay vì mean `2`. Nhiệt độ pooling khác với hệ số nhiệt độ trong phép căn chỉnh CLIP của model.

### 2.2. Multi-K

Dùng các tỷ lệ K bằng **1%, 5%, 10%, 20%** của T. Mỗi K dùng Hard Top-K mean, rồi trung bình kết quả của các mức K. Trong code hiện tại:

```math
K_r=\min(T,\max(1,\lceil rT\rceil)),\qquad
z=\frac{1}{|\mathcal K|}\sum_{K\in\mathcal K}\operatorname{MeanTopK}(x,K).
```

`r` là tỷ lệ dưới dạng 0,01; 0,05; 0,10; 0,20. Các K trùng nhau trên video ngắn được gộp trong đường `topk_pool(..., mode='multi_k')` hiện tại. Ví dụ T=256 cho K bằng 3, 13, 26, 52. Phương pháp kiểm tra nhiều độ rộng bằng chứng, nhưng không bắt buộc các điểm trong từng Top-K liền kề.

### 2.3. AIS: chọn K thích nghi theo cặp video

AIS dùng score C đã detach của một video Normal và một video Anomaly để tính một K chung cho cặp. Gọi hai chuỗi là `S_n`, `S_p`:

```math
\omega=\operatorname{clip}\left(1-\operatorname{mean}(S_n)
-\frac{\operatorname{mean}|\Delta S_n|+\operatorname{mean}|\Delta S_p|}{2},0,1\right),
```

```math
K=\operatorname{clip}\left(\left\lfloor\omega\,\#\{t:S_{p,t}\ge0.9\}\right\rfloor,
1,\min(T_n,T_p)\right).
```

`ΔS` là chênh lệch score liền kề; `#` là số vị trí thỏa điều kiện. K được dùng cho cả hai video trong cặp và truyền tới pooling C/A. Ví dụ `omega=0,8`, có 10 điểm Anomaly vượt ngưỡng, hai video đủ dài: K=8. Đây là Top-K rời rạc với K thích nghi, không phải selector đoạn liên tiếp. Không suy ra rằng ghép cặp cùng chỉ số là ghép theo nội dung ngữ nghĩa.

### 2.4. Soft Top-K với lịch nhiệt độ A

C giữ `tau_C=1`; A giảm tuyến tính từ `tau_A=2` ở epoch 1 xuống 1 ở epoch 4, sau đó giữ 1. Các giá trị lần lượt là `2; 1,6667; 1,3333; 1; …`.

Đối chứng phù hợp là Soft Top-K nhiệt độ cố định, không phải mean baseline. Log `ucf_soft_a_tau_2to1.txt` đã có kết quả; câu “chưa có kết quả” trong bản thiết kế ban đầu là trạng thái lịch sử, không còn là trạng thái của snapshot này. Chưa thấy bản rerun T4 ghép cặp cho lịch nhiệt độ.


## 3. Ba cơ chế temporal cần phân biệt

### 3.1. Conv1D trung bình cố định

Conv1D làm trơn toàn chuỗi trước pooling. Với H=3:

```math
\widetilde x_{t,c}=\frac{x_{t-1,c}+x_{t,c}+x_{t+1,c}}{3}.
```

Kernel là `[1/3,1/3,1/3]`, không học; dùng replicate padding ở hai đầu và làm độc lập từng kênh. Chiều dài chuỗi không đổi. H=1 là không làm trơn.

- Trên C: làm trơn **xác suất sigmoid**.
- Trên A: làm trơn **raw logits từng lớp** trong đường segment.
- Đây là `F.conv1d` với kernel cố định; không đồng nhất với lớp Conv1d có trọng số học trong phần xử lý feature của model.

Code hiện tại chỉ kích hoạt Conv1D A khi segment A hoạt động. Chỉ truyền `--temporal-smoothing-kernel 3` mà không bật segment A không tạo thí nghiệm Conv1D A + Top-K rời rạc.

### 3.2. Chọn đoạn K liên tiếp

Tính trung bình tất cả cửa sổ có đúng K vị trí hợp lệ và lấy cửa sổ có trung bình lớn nhất:

```math
m_{s,c}=\frac{1}{K}\sum_{j=0}^{K-1}\widetilde x_{s+j,c},\qquad
z_c=\max_{0\le s\le T-K}m_{s,c}.
```

Nếu không Conv1D thì dùng x gốc thay cho x đã làm trơn. Trên A, **mỗi lớp có thể chọn một cửa sổ khác nhau**. K vẫn theo độ dài video; H và K là hai tham số khác nhau. Phép chọn cửa sổ là hard max, không phải trung bình mọi cửa sổ.

`temporal_segment_pool` cũng dùng một phép conv1d kernel dài K để tính trung bình cửa sổ. Phép này phục vụ pooling, khác với Conv1D kernel H ở bước làm trơn trước đó.

### 3.3. Loss làm trơn: TV trên score gốc

Loss làm trơn không phải Conv1D. Nó lấy các cặp vị trí liền kề trên **toàn chuỗi hợp lệ trước Conv1D**, không lấy các cửa sổ K đã chọn:

```math
L_{TV}(p)=\frac{1}{T-1}\sum_{t=1}^{T-1}|p_{t+1}-p_t|.
```

Trên C dùng `p=sigmoid(logits1)`; trên A dùng `p=1-softmax(logits2)[Normal]`. Vì vậy TV A đang làm trơn xác suất bất thường tổng hợp, không trực tiếp phạt dao động của từng loại bất thường riêng lẻ.

Tính trung bình từng video rồi trung bình các video có T≥2. Padding không tham gia; T=1 không có cặp hợp lệ và bị bỏ khỏi trung bình; nếu cả batch không có cặp thì trả zero có gradient.

Loss tổng khi bật cả hai nhánh:

```math
L=L_C+L_A+L_{text}+\lambda_C L_{TV,C}+\lambda_A L_{TV,A}.
```

`lambda_C=0,01` và `lambda_A=0,05` là cấu hình mặc định/thăm dò trong code, chưa phải trọng số đã tối ưu. Nhánh tắt không đóng góp loss dù header vẫn có trường weight. Conv1D, segment và TV có tác dụng khác nhau, cần ablation riêng.


## 4. Luồng kết hợp Conv1D + segment + TV trên A

**Cấu hình:** C Hard Top-K gốc; A Conv1D H=3 + segment K; TV chỉ A với lambda=0,05; tất cả cơ chế A bắt đầu epoch 1.

```text
Feature video → mô hình chung → logits C → sigmoid → Hard Top-K → L_C
                            │
                            └→ logits A gốc
                                 ├→ Conv1D k3 → đoạn K tốt nhất từng lớp → L_A
                                 └→ 1 − P(Normal) → TV liền kề → 0,05 × TV_A

L_C + L_A + L_text + 0,05 × TV_A → backward → cập nhật tham số mô hình
```

### 4.1. Ví dụ số

Giả sử video có T=32 vị trí, nên K=3, và chỉ minh họa hai lớp Normal/Fighting. Logit Normal luôn bằng 0; Fighting bằng 3 tại vị trí 15–16, bằng 0 ở những vị trí còn lại.

| Vị trí | 13 | 14 | 15 | 16 | 17 | 18 |
|---|---:|---:|---:|---:|---:|---:|
| Fighting gốc | 0 | 0 | 3 | 3 | 0 | 0 |
| Fighting sau Conv1D k3 | 0 | 1 | 2 | 2 | 1 | 0 |

Cửa sổ 14–16 có mean `(1+2+2)/3=1,6667`, đồng hạng cửa sổ 15–17. Hard max lấy cửa sổ đầu tiên. Logits video `[0;1,6667]` cho xác suất Fighting khoảng 0,8411 và `L_A≈0,1730` khi nhãn là Fighting.

Ở đường TV, dùng logits gốc: xác suất bất thường là 0,5 tại các vị trí nền và 0,9526 tại vị trí 15–16. Chỉ hai cặp 14→15 và 16→17 có chênh khác 0. `TV_A≈2×0,4526/31≈0,0292`; phần cộng loss sau nhân 0,05 xấp xỉ 0,00146. Ví dụ làm rõ phép tính, không mô tả score nền của một model đã học tốt.

### 4.2. Vì sao tổ hợp có thể có ích, và vì sao C có thể phản ứng khác?

Giả thuyết: Conv1D giảm ảnh hưởng của đỉnh đơn độc; segment yêu cầu bằng chứng liên tục; TV tác động trực tiếp score gốc được dùng khi test. C vẫn được phép gom các tín hiệu mạnh rải rác. Nếu ép C vừa trung bình cục bộ vừa chọn một đoạn duy nhất, có thể làm yếu sự kiện ngắn hoặc mở rộng vùng score cao sang phần bình thường.

Các giải thích trên chưa được chứng minh từ AUC tổng hợp. Cần xem score từng video, lỗi false positive/false negative, độ dài sự kiện và ablation ghép seed. Không kết luận mọi bất thường đều liên tục hoặc “chỉ A luôn tốt hơn cả C/A”.


## 5. Cấu hình chung và mức độ xác nhận

| Thành phần | Cấu hình/quan sát | Nguồn và giới hạn |
|---|---|---|
| Dữ liệu | UCF-Crime; feature CLIP `.npy`; 14 lớp gồm Normal | Code/lệnh đã lưu; chưa đối chiếu checksum toàn bộ feature/CSV giữa các run |
| Seed | 234 trong bộ lệnh và tên baseline rerun | Phần lớn header không ghi seed; không xác minh lại seed chỉ bằng metric |
| Số epoch | 10; mỗi epoch 12 lần đánh giá | Xác nhận từ 31 log training |
| Batch | Flag 64; loader Normal và Anomaly mỗi nhóm 64, ghép thành 128 | Header variants + code; log baseline thiếu header đầy đủ |
| Số batch | Variants ghi 125 batch/epoch | Không suy từ nhãn step của baseline thành optimizer updates |
| AMP / accumulation | False / 1 ở các header variants | Baseline gốc không có các tùy chọn này; không giả vờ đã có header tương ứng |
| Optimizer | AdamW | Code hiện tại; log không khóa được phiên bản code lịch sử |
| Learning rate | Variants ghi 2e-5 (epoch 1–4), 2e-6 (5–8), 2e-7 (9–10) | Quan sát từ log; baseline tương ứng mặc định/lệnh, không ghi LR trực tiếp |
| Scheduler | Milestones [4,8], gamma 0,1 | Code/lệnh; khớp LR quan sát của variants |
| DataLoader workers | 0 | Mặc định code hiện tại; không có trường workers trong header |
| GPU | P100 nhóm cũ, T4 nhóm rerun | Theo người chạy; code dùng một GPU mỗi process, máy T4×2 không tự thành training đa GPU |
| Evaluator | AUC1 từ sigmoid C; AUC2 từ 1−P(Normal) của A | Code hiện tại; score gốc, không Conv1D/segment post-process ở test |
| Resume | Không thấy marker startup resume | Không coi các cảnh báo `torch.load` cuối epoch là bằng chứng resume |
| Môi trường | Chưa có fingerprint đồng nhất | Thiếu commit thực chạy, pip freeze, CUDA/cuDNN, checksum input và config đầy đủ trong log |

Cờ smoothness `none` nghĩa là tắt loss làm trơn. Header vẫn in `a_temporal_smoothness_weight=0.05` không có nghĩa TV A đang active. Tương tự, kernel A chỉ có tác dụng khi segment A đã active. Một log có tên `diagnostic` không tự đồng nghĩa diagnostics-only: Dual-K trong phụ lục ghi `dual_k=True`, `dual_k_diagnostics_only=False`.

### 5.1. Checkpoint và ý nghĩa của “best AUC”

Trainer hiện tại gọi evaluator trên test, chọn checkpoint tốt nhất theo AUC1, rồi nạp lại model đó cuối epoch; optimizer không được nạp lại cùng model trong bước cuối epoch này. Trainer gốc cũng có chính sách nạp best model. Do đó test ảnh hưởng cả chọn checkpoint và quỹ đạo training; số peak ở đây là **best-test AUC mô tả run**, không phải kết quả validation độc lập.

“AUC1 lần đánh giá cuối” là lần cuối được ghi trong log, không phải một phép test lại file model best sau khi export. Các metric phụ cần lấy tại cùng lần đánh giá nếu mô tả một checkpoint; không ghép AUC1 đỉnh với AUC2/mAP đỉnh khác thời điểm rồi gọi là một model duy nhất.


## 6. Cấu hình riêng của các cặp và trạng thái những hướng khác

| Phương pháp | C | A | Loss bổ sung / lịch |
|---|---|---|---|
| Baseline gốc | Hard Top-K | Hard Top-K | Không TV |
| Soft Top-K | Soft trong tập K | Soft trong tập K | T4 ghi tau C/A=1; bản cũ không ghi tau trong header, đối chiếu theo phương pháp đã lưu |
| Multi-K | Mean nhiều K | Mean nhiều K | Tỷ lệ 1/5/10/20%; không TV trong cấu hình phương pháp |
| AIS | Hard Top-K với K thích nghi | Dùng chung K của cặp | Ngưỡng score 0,9; K tối thiểu 1 |
| Hard Top-K + TV A | Hard Top-K | Hard Top-K | TV A=0,05 từ epoch 1; kernel A=1 |
| Segment A + Conv1D + TV A | Hard Top-K, kernel 1 | Segment, kernel 3 | TV A=0,05; segment và TV từ epoch 1 |
| Segment C/A + Conv1D | Segment, kernel 3 | Segment, kernel 3 | Không TV; segment từ epoch 1 |
| Segment C/A + Conv1D + TV C/A | Segment, kernel 3 | Segment, kernel 3 | TV C=0,01; A=0,05; từ epoch 1; mới chỉ có T4 |

Bảng trên mô tả cơ chế ghép cặp; không lấp trường vắng trong header cũ bằng giá trị mặc định rồi coi đó là quan sát. Header các log mới có nhiều trường hơn các log cũ; chưa đủ để chứng minh phiên bản triển khai giống tuyệt đối.

- **Conv1D C/A, chỉ A segment:** C vẫn chọn Top-K rời rạc sau làm trơn; khác với cả C/A đều segment. Có log P100 `ucf_ca_conv1d_k3.txt`, chưa có cặp T4 nhận diện được.
- **Segment từ epoch 6:** trước epoch 6 dùng đường pooling cũ; Conv1D A đi cùng đường segment nên cũng chỉ active từ epoch 6. Không ghép chúng với bản bắt đầu epoch 1 như thể cùng cấu hình.
- **Weighted segment lịch sử:** `t1_weighted_temporal.txt` có header weighted, nhưng parser hiện tại không còn `--temporal-segment-weighted`/`--temporal-segment-temperature`. Chỉ ghi nhận kết quả lịch sử; không cung cấp lệnh giả chạy được để tái lập.
- **Ranking loss trên C:** đã có code và thiết kế; chưa tìm thấy log training bật ranking trong tập dữ liệu này. Ranking thêm ràng buộc điểm video bất thường cao hơn video normal, không thay BCE/CE. Không gán kết quả Soft Top-K cố định cho ranking.
- **TV A có trọng số theo feature:** mới là đề xuất trong [bản phát triển temporal A](PHAT_TRIEN_TEMPORAL_A_2026-09-22.md). Cấu hình kết hợp hiện tại dùng TV đồng đều; weighted TV chưa được triển khai trong cấu hình này.
- **Dual-K/prototype:** số liệu được ghi riêng trong workbook, không ghép vào các cặp rerun Top-K chính. Top-K của prototype là chọn/tổng hợp mô tả văn bản; khác với chọn snippet thời gian.


## 7. Ánh xạ từ mô tả sang code hiện tại

Code được đọc tại HEAD `cc7dc7dd0388d7b78d09d833b6eea5658a850e7b`. Workspace có thay đổi tài liệu từ lần gom thư mục trước; không coi hash này là provenance đã xác minh của mọi run lịch sử.

| Nội dung | File / hàm |
|---|---|
| Baseline gốc, BCE/CE | [src/ucf_train.py](../../src/ucf_train.py): `CLAS2`, `CLASM`, `train` |
| Pooling và loss variants | [train_ucf.py](../../experiments/topk_variants/train_ucf.py): `CLAS2`, `CLASM`, `train` |
| K theo độ dài | [topk_pooling.py](../../experiments/topk_variants/topk_pooling.py): `video_topk_size` |
| Soft / Multi-K | Cùng file: `soft_topk_pool`, `multi_k_pooled_scores`, `topk_pool` |
| Conv1D cố định | Cùng file: `smooth_temporal_scores` |
| Đoạn liên tiếp | Cùng file: `temporal_segment_pool` |
| AIS | [adaptive_instance_selection.py](../../experiments/topk_variants/adaptive_instance_selection.py): `select_adaptive_instance_k` |
| TV C/A | [temporal_smoothness.py](../../experiments/topk_variants/temporal_smoothness.py): `temporal_total_variation`, `a_branch_temporal_smoothness`, `c_branch_temporal_smoothness` |
| Lịch nhiệt độ | [temperature_schedule.py](../../experiments/topk_variants/temperature_schedule.py): `epoch_temperatures` |
| Ranking | [ranking_loss.py](../../experiments/topk_variants/ranking_loss.py): `c_pairwise_ranking` |
| Evaluator score gốc | [test_ucf.py](../../experiments/topk_variants/test_ucf.py): `test` |
| Tiền xử lý | [src/utils/tools.py](../../src/utils/tools.py): `process_feat`, `uniform_extract`, `process_split` |
| Liên hệ C/A | [src/model.py](../../src/model.py): `forward` |


## 8. Hướng kiểm chứng tiếp theo

1. Giữ cấu hình Conv1D + segment + TV trên A làm mốc R; chạy baseline gốc, mean-control và R cùng môi trường, ghép seed. Cần tách hiệu ứng trainer khỏi hiệu ứng phương pháp.
2. Ablation riêng: segment A không Conv1D/TV → thêm Conv1D → thêm TV; thêm đối chứng segment+TV không Conv1D để hiểu tương tác. Không bật đồng thời nhiều thay đổi rồi quy mức tăng cho một thành phần.
3. Khi kiểm tra C, giữ nguyên toàn bộ A và TV A; lần lượt chỉ thêm Conv1D C, chỉ segment C, rồi cả hai. TV C cần là một ablation riêng.
4. Khóa code, dữ liệu, môi trường, seed và quy tắc chọn checkpoint. Nếu chuyển sang validation hoặc checkpoint định trước để giảm phụ thuộc test, áp dụng cùng protocol cho tất cả đối chứng và chạy lại; không trộn số của hai protocol.
5. Báo mean/std qua nhiều seed và chênh ghép seed, đồng thời xem score/video được cải thiện hoặc bị giảm. Các lần đánh giá trong một run không thay thế nhiều seed.

Các bước này là đề xuất, chưa chạy trong lần tổng hợp. Chưa sửa thuật toán và chưa chạy training trong lần tổng hợp này.

## 9. Tài liệu tham khảo

1. [Thiết kế temporal và Top-K](TEMPORAL_SMOOTHING_DESIGN.md).
2. [Bảng AUC1 epoch đỉnh và liền kề](BANG_AUC1_EPOCH_DINH_VA_LIEN_KE.md).
3. [Báo cáo dao động baseline/Soft Top-K](BAO_CAO_DAO_DONG_BASELINE_SOFT_TOPK_2026-09-12.md).
4. [Bộ lệnh Kaggle T4](LENH_KAGGLE_TOPK_T4.md).
5. [Thiết kế lịch nhiệt độ](SOFT_TOPK_TEMPERATURE_DESIGN.md).
6. [Thiết kế ranking](SOFT_TOPK_RANKING_DESIGN.md).
7. [Hướng phát triển temporal A](PHAT_TRIEN_TEMPORAL_A_2026-09-22.md).
