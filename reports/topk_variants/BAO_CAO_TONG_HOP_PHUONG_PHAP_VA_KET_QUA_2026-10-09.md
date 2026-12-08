# BÁO CÁO TỔNG HỢP THÍ NGHIỆM VADCLIP

**Phương pháp và kết quả UCF-Crime · cập nhật Markdown ngày 13/10/2026**

Phạm vi: 31 log lịch sử và 6 log bổ sung, tổng cộng 37 run và 4.440 lần đánh giá. Bản cập nhật này giữ các kết quả trước, thêm log `CP — R + PCA in C.txt` được lưu ngày 12/10/2026 và phương pháp PCA riêng ở C. File Markdown giữ tên ngày 09/10 để tiếp tục duyệt trên cùng tài liệu; bản Word chưa cập nhật theo nội dung mới này.

**Kết quả mới nhất: CP/234 đạt AUC1 87,7740%, cao hơn S/234 0,3468 và SP/234 0,2079 điểm phần trăm, nhưng thấp hơn mốc Temporal-A R lịch sử 88,1147% khoảng 0,3407 điểm. Ba seed R mới vẫn đạt 86,5998% ± 0,3097 điểm phần trăm. CP hiện có một seed, chưa chứng minh cải thiện ổn định so với R.**

## 1. Dữ liệu, cách chấm điểm và quy tắc đọc kết quả

VadCLIP huấn luyện từ feature CLIP .npy đã trích xuất, không đọc video thô trong mỗi epoch. Sau tiền xử lý, mỗi video có tối đa 256 vị trí, feature 512 chiều. T là số vị trí hợp lệ; padding được loại khỏi các phép chọn và loss.

C là nhánh phân loại bất thường (logits1 / CLAS2), A là nhánh căn chỉnh ngôn ngữ–hình ảnh (logits2 / CLASM). Khi test, score C = sigmoid(logits1); score A = 1 − softmax(logits2)[Normal]. AUC1/AP1 thuộc C; AUC2/AP2 thuộc A.

Trong tất cả bảng kết quả, AUC1 là giá trị cao nhất của run. AUC2, AP1, AP2 và mean mAP đi cùng lần đánh giá đó; không ghép đỉnh riêng của các metric thành kết quả của một checkpoint. Đơn vị metric là %, chênh lệch là điểm phần trăm.

Trainer hiện tại chọn checkpoint theo test AUC1 rồi nạp lại model best ở cuối epoch. Điểm “best” phản ánh protocol lịch sử có dùng test để chọn model và ảnh hưởng quỹ đạo train; đây chưa phải kết quả trên validation độc lập.

## 2. Các phương pháp đã triển khai

### 2.1. Baseline và các biến thể pooling

Baseline gốc — Hard Top-K mean: chọn K vị trí có logit lớn nhất và lấy trung bình; A làm riêng cho từng lớp. K = min(T, floor(T/16) + 1). Ví dụ T = 256 cho K = 17. Baseline tác giả chạy bằng src/ucf_train.py; --topk-pooling mean trong trainer variants không được tự coi là bản tái lập baseline gốc.

```text
z = mean{x_t : t ∈ TopK(x, K)}
```

Soft Top-K: vẫn chọn tập K cứng, sau đó dùng softmax trong tập đó để tổng hợp có trọng số. Nhiệt độ τ nhỏ làm tập trung vào logit cao, τ lớn tiến gần trung bình đều. Đây là thay đổi cách pooling, không phải chọn mềm trên toàn video.

```text
w_t = exp(x_t / τ) / Σ_(j∈TopK) exp(x_j / τ);   z = Σ_(t∈TopK) w_t x_t
```

Multi-K: tính Hard Top-K mean ở các tỷ lệ 1%, 5%, 10%, 20% rồi trung bình các kết quả; các K trùng nhau được gộp. Với T = 256, các K là 3, 13, 26, 52.

AIS: dùng score C detach của cặp Normal–Anomaly để chọn một K thích nghi chung, với ngưỡng score 0,9 và K tối thiểu 1. K phụ thuộc độ tin cậy và biến thiên temporal của cặp; vị trí được chọn vẫn có thể rời rạc.

Lịch nhiệt độ A: trong Soft Top-K, giữ τ_C = 1, giảm τ_A từ 2 xuống 1 trong epoch 1–4 rồi giữ 1. Đối chứng phù hợp là Soft Top-K nhiệt độ cố định.

### 2.2. Các cơ chế temporal và cấu hình R

Conv1D trung bình cố định: smooth_temporal_scores dùng kernel đều, depthwise theo lớp, padding replicate. Kernel 3 lấy trung bình lân cận; kernel 1 là phép đồng nhất. Đây là phép làm trơn logit trước loss, không phải convolution head có trọng số học được.

Segment liên tiếp: xét mọi cửa sổ dài K và chọn cửa sổ có trung bình cao nhất cho từng lớp. Khác Hard Top-K, các vị trí trong một cửa sổ phải liền kề trên chuỗi đã tiền xử lý.

```text
z_c = max_s [(1/K) Σ_(t=s..s+K−1) v_t,c]
```

TV loss: phạt chênh lệch xác suất bất thường giữa hai vị trí hợp lệ liền kề. TV A dùng pA = 1 − P(Normal); TV C dùng sigmoid(logits1). Conv1D, segment pooling và TV là ba cơ chế khác nhau.

```text
L_TV,A = mean_(video,T>1) [(1/(T−1)) Σ_t |pA_(t+1) − pA_t|]
```

R — Temporal-A: C giữ Hard Top-K gốc, kernel C = 1, không C segment hoặc TV C. A dùng Conv1D k3 + segment liên tiếp; TV A có trọng số 0,05. Segment và TV bật từ epoch 1. Đánh giá vẫn dùng score gốc, không làm trơn inference.

```text
L_R = L_base (C Hard Top-K, A Conv1D + segment) + 0,05 L_TV,A
```

### 2.3. S — thêm ranking ở mức snippet của C

S giữ R và thêm loss xếp hạng trên score C. Chọn Top-K snippet của video Anomaly, so với score snippet lớn nhất của từng video Normal. Các cặp video và các snippet được lấy trung bình với masking valid length. Loss dùng hinge, margin 0,1; trọng số 0,1; bắt đầu epoch 3.

```text
L_snippet = mean_(a,b,i∈TopK(a)) max(0; 0,1 + max_j pC_b,j − pC_a,i)
```

Ví dụ positive score [0,75; 0,45] và max score Normal = 0,50: hai hinge loss là 0 và 0,15, nên loss trung bình = 0,075; nhân trọng số 0,1 được 0,0075. Ví dụ chỉ minh họa phép tính, không phải metric đo từ dataset.

```text
L_S = L_R + 0,1 L_snippet
```

Đây là snippet ranking mới, khác c_pairwise_ranking cũ ở mức điểm video. Các run S/SP tắt C-ranking cũ, Dual-K và AIS để giữ ranh giới ablation.

### 2.4. SP — thêm Normal-subspace PCA

SP giữ S và thêm PCA trên representation encode_video đã học, sau L2 normalization. Fit chỉ trên các video Normal thuộc train; mean μ và basis U được cố định sau calibration, không whitening và không dùng test để fit.

```text
e(h) = ‖(h − μ) − U Uᵀ(h − μ)‖²
```

L_normal giảm residual trung bình của Normal. L_residual đòi residual của snippet Anomaly được chọn theo score C cao hơn max residual Normal với margin 0,1. L_PCA = L_normal + L_residual; gradient đi về encoder, basis PCA không nhận gradient.

```text
L_SP = L_R + 0,1 L_snippet + 0,01 (L_normal + L_residual)
```

Run SP ngày 08/10 dùng rank 64; fit epoch 3 trên 128 video Normal, tối đa 32 snippet/video, fit seed 0. PCA không thay score tại test. SP dùng feature chung và gradient PCA về encoder chung; cần phân biệt với CP bên dưới.

### 2.5. CP — PCA riêng ở C, giữ phương pháp Temporal-A

CP giữ C Hard Top-K gốc và toàn bộ phương pháp của A trong R: Conv1D trung bình kernel 3, segment liên tiếp và TV A trọng số 0,05, cùng bật từ epoch 1. CP thêm PCA bằng `--c-pca-loss`; **snippet ranking tắt**, không dùng đồng thời cờ PCA shared-feature của SP.

PCA sử dụng feature trước classifier C, vốn đã có trong model gốc là `h + mlp2(h)` với `h = encode_video(x)`. Trong đường loss PCA, h được detach và padding được mask trước mlp2. Vì vậy gradient PCA chỉ cập nhật mlp2; không truyền trực tiếp về encoder chung, mlp1, text prompt hoặc classifier tuyến tính C. Những loss chính C/A vẫn train như trước; không thêm tham số model.

```text
h = encode_video(x)
C forward:    h + mlp2(h) → classifier → logits1 → C Hard Top-K / BCE
A forward:    logits2 → Conv1D k3 → segment → A MIL loss
              raw 1-P(Normal) → 0,05 × TV A
PCA C:        detach(h) → mask padding → h_detached + mlp2(h_detached)
              → L2 normalization → normal-subspace PCA loss

L_CP = L_R + 0,01 (L_normal,C + L_residual,C)
```

Mean/basis được fit một lần bằng Normal train từ đúng feature C, không fit test hoặc anomaly. Top-K abnormal vẫn chọn theo score C đã detach; residual PCA không được dùng làm score inference. CP/234 dùng rank 64, margin 0,1, trọng số 0,01, bật epoch 3; fit seed 0, 128 video, tối đa 32 snippet/video.

Header log N6 xác nhận `version=2`, `c_pca_loss=True`, `snippet_ranking_loss=False`, `pca_feature_source=c_classifier_input` và `pca_gradient_scope=mlp2_only`. **Giữ phương pháp A không có nghĩa đóng băng A hoặc giữ nguyên AUC2**: visual prompt A sử dụng logits1 của C, nên thay đổi mlp2 có thể tác động gián tiếp tới A.

CP khác SP ở cả việc tắt snippet ranking lẫn nguồn feature/đường gradient PCA. Do đó CP−SP mô tả chênh lệch hai cấu hình, không tách riêng tác động của một thay đổi duy nhất. Đối chứng trực tiếp của CP là R trong cùng môi trường và cùng seed.

### 2.6. Các nhánh nghiên cứu khác

Direct class prototypes: thay Learnable Prompt và Visual Prompt của A bằng prototype cố định từ CLIP text encoder. Đã thử Top-5 mean, lọc diversity, weighted Top-K và kết hợp diversity + weighted; temporal encoder và C giữ đường gốc. Điểm từng run nằm ở phụ lục.

Dual-K: bộ chọn bằng chứng/rủi ro riêng cho C và A, với diagnostic về K và dual variables. Đây là một hướng riêng; không được gán cho log S/SP hoặc các log Temporal-A mới.

C-ranking ở mức video đã có code nhưng bộ log đang tổng hợp không có run riêng để gán điểm cho cơ chế đó. Weighted TV theo feature và Magnitude Contrastive Loss là hướng thiết kế đã thảo luận; chưa có log triển khai tương ứng trong bộ dữ liệu này.

## 3. Kết quả lịch sử để đối chiếu

Bảng giữ toàn bộ các cặp P100–T4 đã báo cáo trước. Nhãn GPU kế thừa xác nhận của người chạy trong báo cáo cũ; header log không đo model GPU. Chênh lệch giữa hai run không chứng minh GPU là nguyên nhân, vì môi trường và dữ liệu chưa được khóa bằng fingerprint.

**Bảng 1. AUC1 tốt nhất của các cặp lịch sử (%)**

| Phương pháp | ID cũ | P100 | ID rerun | T4 | Δ T4−P100 |
| --- | --- | --- | --- | --- | --- |
| Baseline gốc | H19 | 87,1721 | H13 | 87,9225 | +0,7504 |
| Soft Top-K | H27 | 87,9186 | H29 | 87,6064 | -0,3122 |
| Multi-K | H20 | 87,5770 | H05 | 87,8914 | +0,3144 |
| AIS | H12 | 87,5305 | H01 | 87,1337 | -0,3968 |
| Hard Top-K + TV A | H08 | 87,8428 | H04 | 87,7981 | -0,0447 |
| Segment A + Conv1D k3 + TV A | H07 | 87,3506 | H06 | 88,1147 | +0,7641 |
| Segment C/A + Conv1D k3 | H17 | 87,8478 | H02 | 87,2570 | -0,5908 |

Nguồn: các ID H trong phụ lục, kiểm tra lại SHA256 và AUC1 trực tiếp từ log. Bảng không chọn thêm seed tốt nhất ngoài cặp đã có.

Mốc R lịch sử đạt AUC1 88,1147%, cao hơn baseline gốc rerun T4 87,9225% khoảng 0,1922 điểm phần trăm. Đây là kết quả từng run; bộ log mới bên dưới giúp kiểm tra độ nhạy theo seed và tác động của các loss phụ.

## 4. Sáu log bổ sung và kết quả từng seed

Ba log R chạy ngày 05–06/10; S chạy 07/10; SP chạy 08/10. Các file được tải về ngày 09/10/2026. Timestamp bên trong log không ghi múi giờ. Bạn xác nhận R dùng seed 3407, 345, 789 và cùng GPU T4; seed 234 của S/SP được ghi trực tiếp trong header.

Log CP mới nhất có thời gian lưu file 12/10/2026 lúc 19:27:44 theo Asia/Saigon. Timestamp trong log ghi run bắt đầu 09:26:05 và kết thúc 11:47:25 ngày 12/10; các timestamp này không ghi múi giờ. Header xác nhận seed 234 và device=cuda, nhưng không ghi model GPU, commit thực chạy hoặc fingerprint môi trường/dữ liệu. Tên output chứa `t4` chưa đủ để xác minh phần cứng của riêng run CP.

**Bảng 2. Log mới và ánh xạ thí nghiệm**

| ID | File log | Phương pháp / seed |
| --- | --- | --- |
| N1 | log_3407.txt | R / 3407 |
| N2 | log_345.txt | R / 345 |
| N3 | log_789.txt | R / 789 |
| N4 | t4_snippet_r1.txt | S / 234 |
| N5 | t4_snippet_pca_r1.txt | SP / 234 |
| N6 | [CP — R + PCA in C.txt](<../../logs/CP — R + PCA in C.txt>) | CP / 234 |

Cả 6 run: 10 epoch, 125 batch/epoch, 120 lần đánh giá/run; batch flag 64 cho mỗi loader Normal và Anomaly, tổng 128 video/batch; AMP tắt, accumulation = 1. LR ghi trong log: 2e-5 → 2e-6 → 2e-7. Không thấy startup resume hoặc lỗi NaN/Inf, OOM, Traceback. CP có một header, 10 epoch summary và dòng kết thúc `model_saved=outputs/t4_pca_c_r1/CP_seed234/model.pth`; cả 120 lần đánh giá ghi `temporal_eval_active=False`, `evaluation_mode=original`.

**Bảng 3. Metric tại checkpoint đạt AUC1 cao nhất (%)**

| Run / seed | AUC1 | AUC2 | AP1 | AP2 | mAP | Epoch / mốc batch |
| --- | --- | --- | --- | --- | --- | --- |
| R / 3407 | 86,5040 | 85,4888 | 29,2756 | 23,9785 | 5,49 | 9 / 40 |
| R / 345 | 86,9461 | 84,0997 | 29,3704 | 25,6100 | 7,06 | 3 / 100 |
| R / 789 | 86,3494 | 83,9295 | 28,4468 | 24,5372 | 3,60 | 10 / 20 |
| S / 234 | 87,4272 | 85,5291 | 32,5007 | 25,8610 | 6,93 | 3 / 30 |
| SP / 234 | 87,5661 | 86,0354 | 31,4480 | 26,7588 | 7,43 | 8 / 50 |
| CP / 234 | 87,7740 | 85,8348 | 33,7075 | 27,6461 | 7,85 | 6 / 50 |

mAP là trung bình các ngưỡng IoU 0,1–0,5. Mốc batch là dòng training được ghi gần nhất trước evaluation. Theo code hiện tại, mốc 10 tương ứng đánh giá sau batch 11; mốc 120 tương ứng sau batch 121.

**Bảng 4. AUC1 cuối log và trung bình giai đoạn cuối (%)**

| Run / seed | AUC1 cuối | Mean epoch 8–10 | VRAM đỉnh |
| --- | --- | --- | --- |
| R / 3407 | 86,4708 | 86,4234 | 6.37GB |
| R / 345 | 86,8517 | 86,8408 | 6.37GB |
| R / 789 | 86,3230 | 86,2879 | 6.37GB |
| S / 234 | 87,3590 | 87,2957 | 6.38GB |
| SP / 234 | 87,5512 | 87,5303 | 6.51GB |
| CP / 234 | 87,7285 | 87,6983 | 7.51GB |

Ba seed R mới: mean AUC1 tốt nhất = 86,5998%; sample standard deviation = 0,3097 điểm phần trăm (ddof = 1). Range = 0,5967 điểm phần trăm. S/SP/CP mỗi hướng chỉ có một seed 234, nên chưa tính mean/std cho chúng và chưa so theo cặp với ba R mới. “AUC1 cuối” là lần đánh giá cuối log, không phải điểm của file model cuối được xuất từ checkpoint best.

## 5. Diễn biến từng epoch và trạng thái loss

Bảng ghi AUC1 cao nhất trong 12 lần đánh giá của từng epoch. R lịch sử được giữ để thấy thời điểm các run cùng khởi đầu rồi tách quỹ đạo.

**Bảng 5. AUC1 tốt nhất từng epoch (%)**

| Epoch | R 3407 | R 345 | R 789 | S 234 | SP 234 | CP 234 | R cũ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 86,2549 | 85,4251 | 85,9701 | 86,2081 | 86,2081 | 86,2081 | 86,2081 |
| 2 | 86,5014 | 86,1062 | 85,9318 | 87,1334 | 87,1334 | 87,1334 | 87,1334 |
| 3 | 86,1398 | 86,9461 | 86,2817 | 87,4272 | 87,4439 | 87,6852 | 87,6078 |
| 4 | 86,2217 | 86,7464 | 85,6541 | 87,3949 | 87,5526 | 87,6068 | 87,6852 |
| 5 | 86,4827 | 86,9458 | 86,2503 | 87,3332 | 87,5518 | 87,6532 | 87,9360 |
| 6 | 86,4895 | 86,8957 | 86,3219 | 87,3732 | 87,4738 | 87,7740 | 87,9099 |
| 7 | 86,4513 | 86,9264 | 86,3427 | 87,3641 | 87,5634 | 87,6953 | 87,9215 |
| 8 | 86,4645 | 86,8931 | 86,2725 | 87,3453 | 87,5661 | 87,7212 | 88,1147 |
| 9 | 86,5040 | 86,9446 | 86,3493 | 87,4067 | 87,5638 | 87,7720 | 88,1104 |
| 10 | 86,5035 | 86,9388 | 86,3494 | 87,4178 | 87,5658 | 87,7731 | 88,1108 |

R lịch sử, S, SP và CP khớp toàn bộ AUC1/AUC2/AP1/AP2/mean mAP ở 24 lần đánh giá của epoch 1–2. Lần khác đầu tiên xuất hiện ở epoch 3, đúng lúc loss bổ sung của từng cấu hình bật. Đây là bằng chứng khởi đầu rất tương đồng, nhưng không thay thế kiểm tra commit, dependencies và checksum feature/CSV; cũng không tự xác nhận seed của R lịch sử khi header không ghi.

PCA của SP fit một lần tại epoch 3: 128 video Normal, 4.066 mẫu, rank 64, effective rank 512, explained variance 93,6201%. CP cũng fit một lần tại epoch 3 với 128 video, 4.066 mẫu và rank 64, nhưng trên feature C; explained variance **93,5098%**. Hai log có cùng hash chỉ số video calibration `1458da5fcccdf4c27c03d0cee90df14cf66dc90e66934acc727a120fe4d5d217`, xác nhận cùng danh sách video được chọn, không xác nhận representation giống nhau.

**Bảng 6. Trung bình chẩn đoán loss theo epoch**

| Chẩn đoán | S e3 | S e10 | SP e3 | SP e10 |
| --- | --- | --- | --- | --- |
| Vi phạm snippet (%) | 1,449900 | 1,256500 | 1,523900 | 0,296800 |
| Max score Normal | 0,093176 | 0,096403 | 0,095344 | 0,057462 |
| Snippet loss có trọng số | 0,000174 | 0,000156 | 0,000181 | 0,000030 |
| Vi phạm residual (%) | — | — | 60,699200 | 37,507200 |
| PCA normal loss | — | — | 0,080786 | 0,114639 |
| PCA residual loss | — | — | 0,035209 | 0,021092 |
| PCA loss có trọng số | — | — | 0,001160 | 0,001357 |

Snippet hinge đã có ít cặp vi phạm ngay khi bật, khoảng 1,45–1,52%. Ở S, weighted snippet loss khoảng 0,0001–0,0002. Ở SP, vi phạm residual giảm từ 60,6992% xuống 37,5072%, nhưng normal reconstruction loss tăng từ 0,080786 lên 0,114639. Basis cố định có thể kém phù hợp hơn khi encoder thay đổi; không mô tả toàn bộ PCA loss là giảm đều.

**Bảng 7. Chẩn đoán PCA riêng ở C của CP/234**

| Chẩn đoán trung bình epoch | CP e3 | CP e4 | CP e10 |
| --- | --- | --- | --- |
| Số cặp positive–negative | 4.096 | 4.096 | 4.096 |
| Vi phạm residual (%) | 60,5174 | 50,1084 | 62,1214 |
| Residual positive | 0,201000 | 0,243089 | 0,194490 |
| Max residual Normal | 0,114315 | 0,138719 | 0,110501 |
| PCA normal loss | 0,083204 | 0,104818 | 0,080177 |
| PCA residual loss | 0,035644 | 0,028886 | 0,035507 |
| PCA loss thô | 0,118847 | 0,133704 | 0,115684 |
| PCA loss có trọng số | 0,001188 | 0,001337 | 0,001157 |

CP ghi `snippet_active=False` ở mọi epoch; `pca_active=False` trong epoch 1–2 và True từ epoch 3. PCA normal loss giảm nhẹ từ e3 đến e10, nhưng tỷ lệ vi phạm residual chỉ giảm tạm ở e4 rồi lên 62,1214% ở e10. Vì vậy log chưa cho thấy khả năng tách residual cải thiện bền vững; không suy loss hoạt động hoặc loss giảm thành bằng chứng AUC tăng. VRAM đỉnh CP là 7,51 GB, so với 6,51 GB của SP; đây là số theo log, không phải đối chiếu phần cứng đã được khóa.

## 6. Nhận xét từ kết quả mới

- PCA có lợi ích nhỏ so với S cùng seed 234: AUC1 đỉnh +0,1389 điểm phần trăm; lần đánh giá cuối +0,1922; mean AUC1 epoch 8–10 +0,2346. Đây là tín hiệu của một cặp run, chưa phải cải thiện ổn định qua nhiều seed.

- Tại checkpoint AUC1 tốt nhất, SP so với S tăng AUC2 +0,5063, AP2 +0,8978 và mean mAP +0,50 điểm phần trăm; AP1 giảm 1,0527 điểm phần trăm. Cần báo đầy đủ metric thay vì chỉ chọn chiều tăng.

- So với R lịch sử 88,1147%, S giảm 0,6875 và SP giảm 0,5486 điểm phần trăm. So với baseline gốc T4 87,9225%, mức giảm lần lượt là 0,4953 và 0,3564 điểm phần trăm. Hai hướng mới chưa vượt các mốc đã lưu.

- S/SP cao hơn ba R mới theo điểm đỉnh nhưng dùng seed khác. Không lấy chênh lệch này để quy kết lợi ích cho ranking/PCA; cần R/S/SP chạy cùng bộ seed và cùng môi trường.

**Bổ sung CP ngày 13/10:**

- CP/234 đạt AUC1 **87,7740%** ở epoch 6, sau mốc batch 50 trong log, tại 10:42:27 ngày 12/10. Dòng AUC1 là 679; AUC2/AP2 ở dòng 680; mean mAP cùng lần đánh giá là 7,85% ở dòng 686. AUC1 lần đánh giá cuối là 87,7285%, mean epoch 8–10 là 87,6983%.
- So với S/234, CP tăng AUC1 đỉnh **0,3468** điểm phần trăm. So với SP/234, mức tăng là **0,2079**; AUC1 cuối +0,1773 và mean epoch 8–10 +0,1681. Đây là kết quả một seed và so sánh hai cấu hình, chưa tách riêng lợi ích của việc đổi đường gradient PCA.
- Tại checkpoint AUC1 tốt nhất, CP−SP: AUC2 **−0,2006**, AP1 **+2,2595**, AP2 **+0,8873**, mean mAP **+0,42** điểm phần trăm. CP cải thiện một số metric nhưng AUC2 thấp hơn SP. Giữ phương pháp A không đảm bảo AUC2 giữ nguyên; log này chưa xác định nguyên nhân của chênh lệch AUC2.
- CP vẫn thấp hơn R lịch sử **0,3407** và baseline gốc T4 **0,1485** điểm phần trăm AUC1. Chưa có log R mới chạy ghép cặp cùng phiên môi trường với CP trong đợt bổ sung này. Không lấy mean của ba R seed 3407/345/789 làm đối chứng trực tiếp cho CP seed 234.
- AUC2 đỉnh riêng của CP là **86,2755%** ở epoch 4, sau mốc batch 120; đây là checkpoint khác, không thay AUC2 85,8348% ở Bảng 3 bằng con số này.

Kết luận cập nhật: CP đã chạy đúng chế độ PCA riêng C, tắt snippet ranking và giữ phương pháp Temporal-A. Trong seed 234 hiện có, CP thu hẹp khoảng cách với R so với S/SP, nhưng vẫn chưa vượt R lịch sử hoặc baseline gốc đã lưu. Giữ R làm tham chiếu và kiểm chứng CP qua các run ghép seed trước khi khẳng định hiệu quả; không gộp CP với SP thành cùng một phương pháp PCA.

## 7. Bước kiểm chứng tiếp theo

- Ưu tiên hoàn thiện **R/CP** theo cùng bộ seed 234, 3407, 2026, cùng môi trường và input; dùng output riêng cho từng run. S/SP được giữ làm đối chiếu lịch sử; nếu tiếp tục kiểm chứng chúng, cần cùng protocol và bộ seed.

- Lưu GPU thực, PyTorch/CUDA/cuDNN, commit + diff và hash CSV/feature. Giữ protocol checkpoint và evaluator giống nhau khi đối chiếu.

- Sau khi có kết quả ghép seed, báo mean/std và delta **CP−R**. Chênh lệch CP−SP cần ghi rõ hai cấu hình đồng thời khác snippet ranking và đường PCA. Chỉ điều chỉnh margin/trọng số nếu có chẩn đoán hỗ trợ; tách việc đổi protocol validation thành nghiên cứu riêng.

Ba R mới cùng ghi model_saved=outputs/temporal_a_seed3407/model.pth dù seed khác nhau. Log vẫn đọc được độc lập; nếu các run dùng cùng filesystem và chưa sao lưu, model có thể đã bị ghi đè. Run tiếp theo cần đổi cả tên log, model và checkpoint theo seed.

## 8. Ánh xạ triển khai và nguồn

Baseline: src/ucf_train.py. Pooling/Conv1D/segment: experiments/topk_variants/topk_pooling.py. AIS: adaptive_instance_selection.py. TV: temporal_smoothness.py. Snippet ranking/PCA: snippet_pca_loss.py. Tích hợp loss, checkpoint và logging: train_ucf.py. Feature chung C/A: src/model.py.

PCA C: `src/model.py::encode_c_features` và tùy chọn `return_c_features=True`; `snippet_pca_loss.py::calibrate_normal_pca`, `pca_auxiliary_loss`, `SnippetAuxiliaryLoss`. Source hiện tại chặn gradient về h bằng detach và chỉ bật mlp2 trong đường PCA. Nguồn feature và phạm vi gradient này cũng được ghi trực tiếp trong header/calibration của N6.

Tài liệu phương pháp trước: BAO_CAO_TONG_HOP_PHUONG_PHAP_TOPK_P100_T4_2026-09-24.md. Thiết kế S/SP: THIET_KE_SNIPPET_RANKING_PCA_2026-10-07.md. Lệnh ghép seed: LENH_KAGGLE_SNIPPET_RANKING_PCA.md. Chẩn đoán log mới: PHAN_TICH_LOG_MOI_2026-10-09.json.

Thiết kế CP: [THIET_KE_PCA_C_TEMPORAL_A_2026-10-12.md](THIET_KE_PCA_C_TEMPORAL_A_2026-10-12.md). Lệnh R/CP: [LENH_KAGGLE_PCA_C_TEMPORAL_A_2026-10-12.md](LENH_KAGGLE_PCA_C_TEMPORAL_A_2026-10-12.md). JSON/Word ngày 09/10 vẫn là snapshot trước CP; phần bổ sung ngày 13/10 trong Markdown được đối chiếu trực tiếp với log N6, gồm đủ 120 lần đánh giá, metric cùng lần đạt AUC1 đỉnh, 10 epoch summary và marker PCA.

## Phụ lục A. Toàn bộ điểm số lịch sử

Giữ đủ 31 run lịch sử, gồm các biến thể temporal bổ sung, baseline rerun, Dual-K và direct prototypes. Cột AUC2 lấy cùng lần đánh giá đạt AUC1 tốt nhất. Không dùng điểm bảng này để chọn một phương pháp “tốt nhất” trên nhiều GPU/seed chưa ghép cặp.

**Bảng A1. Các run lịch sử (%)**

| ID | Phương pháp | GPU đã ghi nhận | AUC1 | AUC2 | Epoch |
| --- | --- | --- | --- | --- | --- |
| H01 | AIS | T4 | 87,1337 | 85,7666 | 10 |
| H02 | Segment C/A + Conv1D k3 | T4 | 87,2570 | 86,1604 | 6 |
| H03 | Dual-K | Chưa xác nhận | 87,6540 | 85,8743 | 10 |
| H04 | Hard Top-K + TV A | T4 | 87,7981 | 86,3243 | 10 |
| H05 | Multi-K | T4 | 87,8914 | 85,9975 | 6 |
| H06 | Segment A + Conv1D k3 + TV A | T4 | 88,1147 | 86,1986 | 8 |
| H07 | Segment A + Conv1D k3 + TV A | P100 | 87,3506 | 86,0920 | 8 |
| H08 | Hard Top-K + TV A | P100 | 87,8428 | 86,1575 | 10 |
| H09 | Segment C/A + Conv1D k3 + TV C/A | T4 | 87,2525 | 85,9884 | 10 |
| H10 | Weighted segment A (lịch sử) | P100 | 87,7259 | 86,3478 | 5 |
| H11 | Segment A từ epoch 6 | P100 | 87,4660 | 85,9819 | 9 |
| H12 | AIS | P100 | 87,5305 | 85,7812 | 10 |
| H13 | Baseline gốc | T4 | 87,9225 | 85,8542 | 3 |
| H14 | Baseline gốc – P100 rerun 1 | P100 | 87,6772 | 86,2815 | 9 |
| H15 | Baseline gốc – P100 rerun 2 | P100 | 87,5789 | 85,8173 | 4 |
| H16 | Conv1D C/A; segment chỉ A | P100 | 87,7132 | 86,3141 | 5 |
| H17 | Segment C/A + Conv1D k3 | P100 | 87,8478 | 86,0528 | 10 |
| H18 | Segment C/A, không Conv1D | P100 | 87,4584 | 85,9755 | 10 |
| H19 | Baseline gốc | P100 | 87,1721 | 85,4698 | 2 |
| H20 | Multi-K | P100 | 87,5770 | 86,0443 | 9 |
| H21 | Prototype – cấu hình đầu | Chưa xác nhận | 86,8945 | 85,1664 | 5 |
| H22 | Prototype – diversity | Chưa xác nhận | 86,6469 | 84,4895 | 10 |
| H23 | Prototype – diversity + weighted | Chưa xác nhận | 86,9321 | 85,0173 | 4 |
| H24 | Prototype – Top-5 mean | Chưa xác nhận | 86,8865 | 84,8042 | 4 |
| H25 | Prototype – weighted Top-K | Chưa xác nhận | 86,9457 | 84,8482 | 4 |
| H26 | Segment A + Conv1D k3 | P100 | 87,7113 | 86,6193 | 8 |
| H27 | Soft Top-K | P100 | 87,9186 | 86,0457 | 6 |
| H28 | Soft Top-K + lịch nhiệt độ A 2→1 | P100 | 87,5173 | 86,0599 | 10 |
| H29 | Soft Top-K | T4 | 87,6064 | 86,0716 | 8 |
| H30 | Soft Top-K + TV A | P100 | 87,6296 | 85,9989 | 10 |
| H31 | Segment A + Conv1D k3 từ epoch 6 | P100 | 87,6915 | 86,0461 | 8 |

## Phụ lục B. Truy vết từng log

Mỗi ID dưới đây chỉ tới tên file trong logs/ và dòng AUC1 đạt đỉnh. Hash của H01–H31/N1–N5 nằm trong JSON nguồn ngày 09/10; N6 có hash đầy đủ ghi ngay dưới. Các log được giữ nguyên; bản cập nhật Markdown phân biệt snapshot cũ với nguồn CP bổ sung.

H01 · ais.txt · dòng 1112 · SHA256 b811d1214937…

H02 · conv3_segment_ca.txt · dòng 736 · SHA256 78ea34d5deee…

H03 · dual_k_diagnostic.log · dòng 1102 · SHA256 5160bdc83057…

H04 · mean_smooth_a.txt · dòng 1122 · SHA256 52abe09efab6…

H05 · multi_k.txt · dòng 630 · SHA256 aff36c2af0b5…

H06 · segment_a_conv3_smooth_a.txt · dòng 882 · SHA256 f8967667be10…

H07 · segment_conv3_smooth_a.txt · dòng 984 · SHA256 169aa4bde757…

H08 · smooth_a_only.txt · dòng 1112 · SHA256 1ef2b5c1e18d…

H09 · smooth_ca_conv1d.txt · dòng 1142 · SHA256 9dd6a6f0234c…

H10 · t1_weighted_temporal.txt · dòng 514 · SHA256 c6d1dc4b75f6…

H11 · t2_temporal_start6.txt · dòng 928 · SHA256 f57692e63be8…

H12 · ucf_ais.txt · dòng 993 · SHA256 6f0bb4fd0514…

H13 · ucf_baseline_original_seed234_rerun.txt · dòng 292 · SHA256 9d67d223dbc4…

H14 · ucf_baseline_original_seed234_rerun_P100.txt · dòng 923 · SHA256 436a0fd1f60f…

H15 · ucf_baseline_original_seed234_rerun_p100_2.txt · dòng 467 · SHA256 91e19d2b9697…

H16 · ucf_ca_conv1d_k3.txt · dòng 547 · SHA256 e96adb0d6037…

H17 · ucf_contiguous_conv1d_k3_both.txt · dòng 1112 · SHA256 1306c99978e1…

H18 · ucf_hard_contiguous_both.txt · dòng 1112 · SHA256 b22825b5491a…

H19 · ucf_mean.txt · dòng 214 · SHA256 00337c12e686…

H20 · ucf_multi_k.txt · dòng 892 · SHA256 3bba3b6ef2db…

H21 · ucf_prototype.txt · dòng 443 · SHA256 396ff5347437…

H22 · ucf_prototype_diverse.txt · dòng 1115 · SHA256 2118c785dbf5…

H23 · ucf_prototype_diverse_weighted_topk.txt · dòng 483 · SHA256 c0942ab17ae8…

H24 · ucf_prototype_top_5.txt · dòng 483 · SHA256 558d2f84b48d…

H25 · ucf_prototype_weighted_top_k.txt · dòng 483 · SHA256 bea47338fbe0…

H26 · ucf_segment_conv1d_k3.txt · dòng 866 · SHA256 acb85b4e50a3…

H27 · ucf_soft.txt · dòng 553 · SHA256 3b4d91c531a6…

H28 · ucf_soft_a_tau_2to1.txt · dòng 1112 · SHA256 cb03851c8a59…

H29 · ucf_soft_rerun_t4.txt · dòng 866 · SHA256 d834cf71e424…

H30 · ucf_soft_smooth_a.txt · dòng 1112 · SHA256 b485283200ca…

H31 · ucf_temporal_k_log.txt · dòng 911 · SHA256 efae65ac12a0…

N1 · log_3407.txt · dòng 1037 · SHA256 f67415224e2a…

N2 · log_345.txt · dòng 347 · SHA256 b1fae6e33769…

N3 · log_789.txt · dòng 1142 · SHA256 a46a831f54de…

N4 · t4_snippet_r1.txt · dòng 280 · SHA256 c710b7211383…

N5 · t4_snippet_pca_r1.txt · dòng 931 · SHA256 fa1539324b71…

N6 · [CP — R + PCA in C.txt](<../../logs/CP — R + PCA in C.txt>) · dòng header 1, PCA fit 255, AUC1 đỉnh 679, AUC2 cùng checkpoint 680, mean mAP 686, model_saved 1263. SHA256: `6b73cb512382c041a2b3ab4ad5f87e9c4d359ce6cdd6372de654bc632ee612b9`.
