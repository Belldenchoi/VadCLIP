# Báo cáo dao động kết quả giữa baseline và Soft Top-K qua các lần chạy lại

Các đường dẫn code và lệnh chạy trong tài liệu được tính từ gốc repository. Log đã lưu nằm trong [logs/](../../logs/); xem [mục lục báo cáo](../README.md).

Ngày tổng hợp: **12/09/2026**. Bộ dữ liệu: **UCF-Crime**, theo các log trong repo VadCLIP.

Cập nhật **14/09/2026**: bổ sung **Baseline P100 rerun lần 2** từ [ucf_baseline_original_seed234_rerun_p100_2.txt](../../logs/ucf_baseline_original_seed234_rerun_p100_2.txt). Nhãn “Baseline P100 rerun” trong các bảng vẫn chỉ lần rerun trước đó; “lần 2” là log mới. Các kết quả cũ được giữ nguyên. Phần đối chiếu code ở mục 6 giữ phạm vi kiểm tra ngày 12/09/2026, không phải kiểm tra lại commit đã dùng để chạy log mới.

## 1. Tóm tắt kết quả

Các lần chạy hiện có chưa chứng minh Soft Top-K cải thiện AUC1 một cách ổn định so với baseline gốc. Baseline P100 tăng từ **87.1721% lên 87.6772%** khi chạy lại, trong khi Soft Top-K giảm từ **87.9186% xuống 87.6064%** ở lần rerun T4. Trong hai run được xác định dùng T4, baseline đạt **87.9225%**, cao hơn Soft Top-K **0.3161 điểm phần trăm**.

Baseline P100 rerun lần 2 đạt **87.5789% tại epoch 4, step 15360**, thấp hơn rerun P100 trước **0.0983 điểm phần trăm** nhưng cao hơn baseline P100 cũ **0.4068 điểm**. Epoch 10 đạt tối đa **87.5744%**, chỉ thấp hơn peak **0.0045 điểm**: đỉnh xuất hiện sớm nhưng mức điểm gần đỉnh vẫn được duy trì ở cuối run.

Những con số này xác nhận có dao động giữa các lần huấn luyện. Chúng **không chứng minh bản thân hàm test ngẫu nhiên**, cũng chưa xác định GPU, seed hoặc chính sách checkpoint là nguyên nhân riêng lẻ. Các run chưa được đối chứng đầy đủ về phiên bản code, môi trường phần mềm và dữ liệu đầu vào.

## 2. Phạm vi và cách đọc số liệu

- Tổng hợp **6 log**, mỗi log có **10 epoch**, **12 lần đánh giá AUC1/epoch**, tức **120 lần/log** và **720 lần đánh giá** trong phạm vi báo cáo.
- **Peak AUC1**: AUC1 lớn nhất trong toàn bộ lần chạy.
- **Điểm tại epoch**: AUC1 lớn nhất trong 12 lần đánh giá của epoch đó, trừ khi bảng ghi rõ “trung bình”, “nhỏ nhất” hoặc “cuối”.
- **Trung bình AUC1 trong epoch**: trung bình 12 giá trị AUC1, không phải AUC của một ensemble hoặc trung bình score dự đoán.
- Tất cả AUC1 trong bảng có đơn vị **%**. Các độ chênh và biên dao động có đơn vị **điểm phần trăm**, không phải phần trăm tăng tương đối.
- Số được tính từ log gốc rồi làm tròn đến 4 chữ số thập phân. Vì vậy trừ hai ô đã làm tròn có thể lệch 0.0001 so với cột chênh.
- Tên GPU của baseline P100 cũ và baseline T4 dựa trên thông tin người chạy cung cấp; hai log rerun mới được nhận diện thêm qua tên file. Log không lưu kết quả `nvidia-smi` để xác minh độc lập. **GPU của Soft Top-K cũ chưa được xác nhận rõ trong phạm vi này.**
- Với log bổ sung ngày 14/09, nhãn P100 và seed 234 được lấy từ tên file; log không có header cấu hình đầy đủ để xác minh độc lập GPU, seed, workers hoặc phiên bản thư viện.
- Seed 234, batch size 64 và 10 epoch là cấu hình đã trao đổi/lệnh baseline mặc định. Log baseline không có header đầy đủ; seed và toàn bộ môi trường thực tế chưa được xác minh chỉ từ nội dung log.
- T4 ×2 là cấu hình máy. Script gốc không bật đa GPU, nên chạy một GPU mặc định, không tự gộp hai T4.
- Không đưa nhiệt độ thay đổi, ranking, AIS, Dual-K, prototype hay các phương pháp smoothing vào nhóm so sánh chính.

### 2.1. Danh sách nguồn

Đường dẫn log dưới đây tính từ thư mục gốc repo `VadCLIP`.

| Lần chạy | File nguồn | Thời gian sửa file local |
|---|---|---|
| Baseline P100 cũ | [ucf_mean.txt](../../logs/ucf_mean.txt) | 25/08/2026 10:16:21 |
| Baseline P100 rerun | [ucf_baseline_original_seed234_rerun_P100.txt](../../logs/ucf_baseline_original_seed234_rerun_P100.txt) | 11/09/2026 15:32:49 |
| Baseline P100 rerun lần 2 | [ucf_baseline_original_seed234_rerun_p100_2.txt](../../logs/ucf_baseline_original_seed234_rerun_p100_2.txt) | 14/09/2026 22:15:09 |
| Baseline T4 rerun | [ucf_baseline_original_seed234_rerun.txt](../../logs/ucf_baseline_original_seed234_rerun.txt) | 11/09/2026 09:25:17 |
| Soft Top-K cũ | [ucf_soft.txt](../../logs/ucf_soft.txt) | 05/09/2026 14:43:20 |
| Soft Top-K T4 rerun | [ucf_soft_rerun_t4.txt](../../logs/ucf_soft_rerun_t4.txt) | 11/09/2026 15:32:17 |

Thời gian sửa file local là dấu vết nhận diện bản log, **không phải thời gian bắt đầu train**. Soft Top-K cũ ghi timestamp từ 06/08/2026 08:01:13 đến 09:59:23; Soft Top-K T4 rerun ghi từ 11/09/2026 02:45:22 đến 05:03:57. Timestamp trong log không khai báo múi giờ. Các log baseline không có timestamp huấn luyện đầy đủ.

Cả 6 log có đủ 120 giá trị AUC1 và không thấy thông báo `checkpoint_resumed`, `checkpoint info:` hoặc traceback lỗi dừng train. Điều này không đồng nghĩa đã kiểm tra checksum checkpoint/model xuất ra. Không có dấu vết cho thấy startup resume trong các log và lệnh đã cung cấp.

Log P100 lần 2 ghi epoch 1–10, mỗi epoch có 12 lần đánh giá, kết thúc tại epoch 10, step 15360. Không có timestamp train hay header tham số đầy đủ. Cảnh báo `torch.load` tại `src/ucf_train.py:116` và `:119` ở cuối log không phải bằng chứng resume lúc bắt đầu; đây là cảnh báo khi đọc checkpoint, không phải traceback dừng chương trình.

Header Soft Top-K T4 xác nhận `topk_pooling=soft`, nhiệt độ C/A cùng 1.0, lịch nhiệt độ cố định, `c_ranking_config={'enabled': False}`, kernel C/A cùng 1 và smoothness `none`. AIS, Dual-K, temporal segment và AMP đều tắt. Vì vậy log này là **Soft Top-K cố định**, không phải kết quả ranking loss mới.

## 3. Kết quả tổng hợp giữa các lần chạy

### 3.1. Điểm cao nhất và điểm cuối quá trình

| Lần chạy | Peak AUC1 | Epoch đỉnh | Vị trí trong log | AUC1 trung bình epoch 10 | AUC1 lần đánh giá cuối |
|---|---:|---:|---|---:|---:|
| Baseline P100 cũ | 87.1721 | 2 | step 6400 | 87.1060 | 87.0546 |
| Baseline P100 rerun | 87.6772 | 9 | step 2560 | 87.6256 | 87.5881 |
| Baseline P100 rerun lần 2 | 87.5789 | 4 | step 15360 | 87.5370 | 87.5179 |
| Baseline T4 rerun | 87.9225 | 3 | step 7680 | 87.8624 | 87.8304 |
| Soft Top-K cũ | 87.9186 | 6 | batch 10 | 87.7974 | 87.7464 |
| Soft Top-K T4 rerun | 87.6064 | 8 | batch 10 | 87.5752 | 87.5651 |

Giữ nguyên nhãn `step`/`batch` của từng log, không quy đổi chúng thành số optimizer step. “Lần đánh giá cuối” không phải đánh giá lại checkpoint tốt nhất sau khi lưu model cuối run.

### 3.2. Chênh lệch peak giữa các run

Dấu dương nghĩa là run đứng trước trong cột so sánh cao hơn run đứng sau.

| So sánh | Chênh AUC1 | Diễn giải được phép |
|---|---:|---|
| Baseline P100 rerun − baseline P100 cũ | +0.5051 | Cùng loại GPU vẫn có chênh lệch giữa hai lần chạy; chưa xác nhận toàn bộ môi trường giống nhau |
| Baseline T4 rerun − baseline P100 rerun | +0.2453 | Chênh giữa hai run khác GPU, chưa phải tác động nhân quả riêng của GPU |
| Baseline T4 rerun − baseline P100 cũ | +0.7504 | Baseline cũ không còn là mốc duy nhất đại diện cho phương pháp gốc |
| Soft Top-K T4 rerun − Soft Top-K cũ | −0.3122 | Kết quả Soft Top-K chưa tái lập mức peak cũ |
| Soft Top-K T4 rerun − baseline T4 rerun | −0.3161 | Trong hai run T4 này, Soft Top-K chưa cải thiện AUC1 so với baseline |
| Soft Top-K cũ − baseline P100 cũ | +0.7465 | Mức hơn trong bộ log cũ; chưa thể coi là cải thiện ổn định của phương pháp |
| Baseline P100 rerun lần 2 − baseline P100 rerun | −0.0983 | Hai lần rerun mang nhãn P100 vẫn lệch nhau; chưa có đủ cấu hình để tách nguyên nhân |
| Baseline P100 rerun lần 2 − baseline P100 cũ | +0.4068 | Run mới vẫn cao hơn mốc baseline P100 cũ |
| Baseline P100 rerun lần 2 − baseline T4 rerun | −0.3436 | So sánh khác GPU và chưa khớp đầy đủ điều kiện chạy |
| Baseline P100 rerun lần 2 − Soft Top-K cũ | −0.3397 | Run mới thấp hơn Soft Top-K cũ; GPU của Soft cũ chưa xác nhận |
| Baseline P100 rerun lần 2 − Soft Top-K T4 rerun | −0.0275 | Chênh nhỏ giữa hai run khác điều kiện; không chứng minh Soft Top-K cải thiện ổn định |

Khoảng peak quan sát của 4 run baseline là **87.1721–87.9225%**, độ rộng **0.7504 điểm phần trăm**. Hai run Soft Top-K có khoảng **87.6064–87.9186%**, độ rộng **0.3122 điểm phần trăm**. Đây chỉ là khoảng quan sát, không phải khoảng tin cậy hay ước lượng độ lệch chuẩn qua các seed được kiểm soát.

Riêng ba run mang nhãn P100, peak nằm trong **87.1721–87.6772%**, độ rộng **0.5051 điểm**. Hai rerun P100 gần nhau hơn so với mốc cũ, nhưng hai lần chạy chưa đủ để xác định mức dao động điển hình hay kết luận tái lập ổn định.

## 4. Diễn biến theo epoch và vùng quanh đỉnh

### 4.1. AUC1 cao nhất của từng epoch

| Epoch | Baseline P100 cũ | Baseline P100 rerun | Baseline T4 rerun | Soft Top-K cũ | Soft Top-K T4 rerun | Baseline P100 rerun lần 2 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 85.7950 | 85.4974 | 86.0785 | 86.3063 | 85.9981 | 85.6418 |
| 2 | 87.1721 | 86.6934 | 86.8644 | 87.7646 | 86.6415 | 86.9236 |
| 3 | 87.0854 | 87.1843 | 87.9225 | 87.3699 | 87.2093 | 87.2961 |
| 4 | 87.1007 | 87.6228 | 87.8139 | 87.3953 | 87.5609 | 87.5789 |
| 5 | 87.0775 | 87.6137 | 87.9157 | 87.6674 | 87.5506 | 87.5633 |
| 6 | 87.1226 | 87.6761 | 87.8824 | 87.9186 | 87.5352 | 87.5271 |
| 7 | 87.1215 | 87.6607 | 87.8803 | 87.7826 | 87.5215 | 87.5201 |
| 8 | 87.1070 | 87.6047 | 87.8825 | 87.8177 | 87.6064 | 87.5354 |
| 9 | 87.1578 | 87.6772 | 87.9001 | 87.8984 | 87.5919 | 87.5716 |
| 10 | 87.1702 | 87.6717 | 87.9201 | 87.9045 | 87.6031 | 87.5744 |

### 4.2. Epoch đạt đỉnh và hai epoch liền kề của chính run đó

Với e là epoch đạt đỉnh: `Chênh trước = điểm(e) − điểm(e−1)` và `Chênh sau = điểm(e) − điểm(e+1)`.

| Lần chạy | e | Điểm e−1 | Điểm e | Điểm e+1 | Chênh trước | Chênh sau |
|---|---:|---:|---:|---:|---:|---:|
| Baseline P100 cũ | 2 | 85.7950 | 87.1721 | 87.0854 | 1.3771 | 0.0868 |
| Baseline P100 rerun | 9 | 87.6047 | 87.6772 | 87.6717 | 0.0725 | 0.0054 |
| Baseline P100 rerun lần 2 | 4 | 87.2961 | 87.5789 | 87.5633 | 0.2829 | 0.0156 |
| Baseline T4 rerun | 3 | 86.8644 | 87.9225 | 87.8139 | 1.0580 | 0.1086 |
| Soft Top-K cũ | 6 | 87.6674 | 87.9186 | 87.7826 | 0.2512 | 0.1360 |
| Soft Top-K T4 rerun | 8 | 87.5215 | 87.6064 | 87.5919 | 0.0849 | 0.0145 |

Hai độ chênh cùng nhỏ cho thấy vùng peak cục bộ khá phẳng, không chứng minh mô hình đã hội tụ. Hai độ chênh cùng lớn cho thấy peak nhô cao so với hai epoch lân cận, nhưng cũng không tự chứng minh overfitting hoặc lỗi test.

Baseline P100 rerun đã đạt **87.6228% ở epoch 4**, chỉ kém peak cuối cùng khoảng **0.0544 điểm**. Soft Top-K T4 đã đạt **87.5609% ở epoch 4**, chỉ kém peak khoảng **0.0455 điểm**. Peak ở epoch 9 hoặc 8 vì vậy không đồng nghĩa mô hình còn tăng mạnh đến các epoch này.

Baseline T4 đạt peak ở epoch 3, nhưng epoch 10 đạt **87.9201%**, chỉ thấp hơn peak khoảng **0.0024 điểm**. Đỉnh sớm này không biến mất hoàn toàn ở cuối run.

Baseline P100 lần 2 đạt peak ở epoch 4; epoch 5 chỉ kém **0.0156 điểm** và epoch 10 chỉ kém **0.0045 điểm**. So với rerun P100 trước có peak ở epoch 9, thời điểm đỉnh thay đổi rõ nhưng không đồng nghĩa lần trước học chậm hơn: lần trước cũng đã đạt 87.6228% từ epoch 4, cao hơn peak của lần 2. Cần phân biệt epoch đạt cực đại với thời điểm bắt đầu vùng điểm tương đối ổn định.

### 4.3. Dao động trong epoch 10

| Lần chạy | Nhỏ nhất | Trung bình | Lớn nhất | Biên lớn nhất − nhỏ nhất |
|---|---:|---:|---:|---:|
| Baseline P100 cũ | 87.0546 | 87.1060 | 87.1702 | 0.1156 |
| Baseline P100 rerun | 87.5881 | 87.6256 | 87.6717 | 0.0837 |
| Baseline P100 rerun lần 2 | 87.5179 | 87.5370 | 87.5744 | 0.0565 |
| Baseline T4 rerun | 87.8304 | 87.8624 | 87.9201 | 0.0897 |
| Soft Top-K cũ | 87.7464 | 87.7974 | 87.9045 | 0.1581 |
| Soft Top-K T4 rerun | 87.5527 | 87.5752 | 87.6031 | 0.0504 |

Soft Top-K T4 có biên dao động nhỏ hơn ở epoch 10, nhưng trung bình AUC1 cũng thấp hơn Soft Top-K cũ và baseline T4. **Ổn định hơn ở một mức thấp không đồng nghĩa tốt hơn.** Các giá trị trong một epoch thuộc những trạng thái model khác nhau sau các bước cập nhật, không phải test lặp lại một checkpoint cố định.

## 5. Diễn biến loss của Soft Top-K

Chỉ so sánh hai log Soft Top-K có cùng trường `epoch_summary`. Không trộn loss trung bình cả epoch với loss tức thời của một batch hoặc loss tích lũy chưa hết epoch trong log baseline.

| Epoch | BCE C — Soft cũ | BCE C — Soft T4 rerun | CE A — Soft cũ | CE A — Soft T4 rerun |
|---:|---:|---:|---:|---:|
| 1 | 0.2453 | 0.2540 | 1.6238 | 1.6407 |
| 4 | 0.0774 | 0.0497 | 0.9235 | 0.7238 |
| 10 | 0.0957 | 0.0345 | 1.0444 | 0.6395 |

Ở epoch 10, Soft Top-K rerun có cả BCE và CE thấp hơn nhưng AUC1 test không cao hơn. Loss đang tối ưu dự đoán ở cấp video sau pooling, trong khi AUC1 đánh giá xếp hạng score ở cấp frame; hai đại lượng không tương đương. Kết quả phù hợp với khả năng khớp mục tiêu train tốt hơn nhưng tổng quát hóa không tốt hơn. **Chưa đủ bằng chứng để kết luận chắc chắn overfitting hoặc chọn một loss mới là có thể giải quyết được.**

## 6. Phân tích nguồn dao động: bằng chứng và giới hạn

### 6.1. Khác nhau giữa các lần đánh giá trong một run

Model được cập nhật giữa các lần đánh giá nên AUC thay đổi là điều có thể xảy ra. Các điểm trên đường train không phải những phép đo độc lập trên một model cố định. Chọn giá trị lớn nhất trong 120 lần cũng làm chỉ tiêu peak nhạy với một số thời điểm thuận lợi; vì thế báo cáo thêm trung bình và biên dao động cuối run.

Trong code hiện tại, evaluator gọi `model.eval()` và `torch.no_grad()`. Dataset test dùng `process_split()` để chia đoạn, không random crop. Chưa có phép thử lặp lại cùng checkpoint để đo trực tiếp độ ổn định của evaluator.

### 6.2. Chính sách nạp lại checkpoint có thể khuếch đại khác biệt

Trong cả baseline gốc và variant hiện tại, cuối epoch có đánh giá sẽ nạp lại **trọng số model tốt nhất**, trong khi optimizer không được khôi phục về trạng thái của checkpoint đó; scheduler vẫn tiến tiếp. Nạp checkpoint lúc bắt đầu theo cờ resume là một đường xử lý khác.

Ví dụ, nếu model tốt nhất ở giữa epoch 3, thì cuối epoch 4 có thể nạp lại trọng số epoch 3 nhưng giữ trạng thái AdamW sau epoch 4. Hai run chọn checkpoint tốt nhất khác nhau có thể tiếp tục theo hai quỹ đạo học khác nhau.

Hành vi trên đã được kiểm tra trong code local, nhưng **chưa đo được nó đóng góp bao nhiêu vào độ lệch AUC**. Không tự ý sửa hành vi này rồi vẫn coi là baseline nguyên bản.

### 6.3. Cùng seed hoặc cùng loại GPU chưa đủ

Code đặt seed cho Python, NumPy và PyTorch, nhưng dòng `torch.backends.cudnn.deterministic = True` đang bị comment và chưa bật kiểm soát deterministic đầy đủ. PyTorch nêu rõ việc tái lập hoàn toàn không được bảo đảm giữa các phiên bản hoặc nền tảng; cố định seed không loại bỏ mọi phép tính không xác định. [Tài liệu PyTorch về reproducibility](https://docs.pytorch.org/docs/2.14/notes/randomness.html).

P100 cũ và P100 rerun chênh 0.5051 điểm cho thấy giải thích đơn thuần “đổi P100 sang T4” không bao quát các quan sát. Tuy nhiên, cùng tên GPU cũng chưa chứng minh hai môi trường phần mềm và dữ liệu giống hệt nhau. Chưa có checksum CSV/features, commit, phiên bản PyTorch/CUDA/cuDNN và toàn bộ cấu hình của từng run để tách các yếu tố này.

### 6.4. Các điểm nhạy và bất nhất cần kiểm tra thêm

- Soft Top-K vẫn chọn tập bằng `torch.topk` trước khi tính trọng số mềm. Score gần ranh giới Top-K có thể làm thay đổi tập được chọn.
- `CLIPVAD.adj4()` dùng ngưỡng cứng 0.7; đầu vào gần ngưỡng có thể tạo thay đổi không liên tục trong ma trận quan hệ.
- `test()` chuyển sang eval mode nhưng vòng train hiện tại không gọi lại `model.train()` ngay sau mỗi evaluation, chỉ gọi đầu epoch. Đường model đang dùng chưa cho thấy dropout là nguyên nhân rõ ràng; ảnh hưởng thực tế của bất nhất này chưa được đo.

Đây là các cơ chế hoặc vị trí code cần audit, **không phải kết luận đã chứng minh nguyên nhân dao động**. Việc code local hiện có hành vi này cũng không tự xác nhận mọi log lịch sử chạy đúng cùng commit.

### 6.5. Đường dẫn code để đối chiếu

| Thành phần | File / hàm |
|---|---|
| Baseline train, chọn và nạp lại checkpoint | `src/ucf_train.py`: `train()` |
| Variant train, Soft Top-K và ranking tùy chọn | `experiments/topk_variants/train_ucf.py`: `CLAS2()`, `CLASM()`, `train()` |
| Seed và DataLoader | Hai file train trên: `setup_seed()` và phần main |
| Evaluator baseline / variant | `src/ucf_test.py`, `experiments/topk_variants/test_ucf.py`: `test()` |
| Xử lý chiều dài feature | `src/utils/tools.py`: `process_feat()`, `uniform_extract()`, `process_split()` |
| Top-K mềm | `experiments/topk_variants/topk_pooling.py`: `soft_topk_pool()` |
| Ngưỡng quan hệ giữa snippet | `src/model.py`: `CLIPVAD.adj4()` |

## 7. Kế hoạch kiểm chứng tiếp theo

Các bước dưới đây là đề xuất, chưa thực hiện trong báo cáo này.

1. **Tách dao động của test:** cùng một checkpoint, cùng GPU, code và features, đánh giá lặp lại 3 lần. So cả vector score theo frame, không chỉ AUC đã làm tròn. Nếu khác đáng kể, audit evaluator và dữ liệu trước khi train thêm.
2. **Khóa điều kiện chạy:** ghi commit, lệnh đầy đủ, seed, GPU, thư viện, flags deterministic, thứ tự CSV và checksum dữ liệu/CLIP checkpoint. Dùng output riêng cho mỗi run.
3. **Kiểm tra tái lập cùng seed:** chạy lại trong cùng môi trường. Nếu cần bật deterministic hoặc sửa train/eval, làm thành cấu hình audit riêng và áp dụng giống nhau cho hai phương pháp.
4. **So sánh phương pháp theo cặp seed:** sau khi kiểm soát môi trường, dùng cùng một nhóm seed cho baseline và Soft Top-K; báo cáo từng run, trung bình và độ lệch chuẩn giữa các run. Không coi 120 lần test trong một run là 120 thí nghiệm độc lập.
5. **Tách thí nghiệm chính sách checkpoint:** so chính sách gốc với một chính sách train liên tục được mô tả rõ, chỉ thay một yếu tố mỗi lần. Chưa sửa baseline gốc trong báo cáo này.
6. **Đánh giá ranking riêng:** dùng Soft Top-K cố định cùng môi trường làm đối chứng trực tiếp; không dùng baseline P100 cũ thấp hơn để phóng đại cải thiện. Chọn siêu tham số bằng validation, tránh tối ưu lặp lại theo test peak.

## 8. Kết luận

**Đã xác nhận:** baseline và Soft Top-K đều có thay đổi AUC1 giữa các lần chạy; baseline cùng loại GPU P100 cũng thay đổi; Soft Top-K rerun T4 có loss train thấp hơn nhưng peak và trung bình AUC1 cuối run thấp hơn bản Soft Top-K cũ. Trong hai run T4 hiện có, Soft Top-K chưa vượt baseline.

**Bổ sung ngày 14/09:** baseline P100 rerun lần 2 đạt 87.5789%, thấp hơn rerun P100 trước 0.0983 điểm và có peak ở epoch 4 thay vì epoch 9. Điểm tốt nhất epoch 10 vẫn gần bằng peak. Kết quả mới không thay đổi kết luận về việc chưa chứng minh được lợi ích ổn định của Soft Top-K; đây cũng chưa phải đối chứng cùng môi trường với Soft Top-K T4.

**Chưa xác nhận:** mức đóng góp riêng của GPU, thư viện, dữ liệu, seed, chính sách checkpoint hoặc train/eval mode; tính ổn định khi test lặp lại cùng checkpoint; mức cải thiện có ý nghĩa thống kê của bất kỳ phương pháp nào trong nhóm này.

Do đó, ưu tiên tiếp theo là kiểm soát khả năng tái lập và thiết lập đối chứng cùng điều kiện. Chưa nên diễn giải một peak cao hơn, loss thấp hơn hoặc epoch đạt peak muộn hơn là bằng chứng chắc chắn về phương pháp tốt hơn.
