**So sánh hai phương pháp CNN của VadCLIP — 31/10/2026**

Đã đọc trực tiếp hai log, đối chiếu cấu hình, mọi lần đánh giá, dòng hoàn tất
và code tương ứng. CNN visual memory có AUC/AP cao hơn trong hai run này;
CNN + joint MSE có mAP cao hơn. Kết quả chưa tách riêng tác dụng của MSE vì
hai mô hình còn khác đầu vào CNN, kiến trúc, đầu residual và lịch kích hoạt.

**Nguồn và cấu hình thực chạy**

| Nội dung | CNN visual memory | CNN + joint MSE |
| --- | --- | --- |
| Log | [cnn_memory.txt](../../logs/cnn_memory.txt) | [joint_mse_cnn.txt](../../logs/joint_mse_cnn.txt) |
| Dung lượng / số dòng | 59.987 byte / 551 dòng | 121.969 byte / 1.615 dòng |
| Thời gian sửa local | 26/10/2026 10:11:41 | 31/10/2026 13:10:04 |
| Khoảng thời gian trong log | 24/10/2026 06:57:32–09:26:52 | 29/10/2026 17:43:10–20:58:58 |
| Thời lượng theo timestamp | 2 giờ 29 phút 20 giây | 3 giờ 15 phút 48 giây |
| GPU | Không ghi | Tesla T4, peak VRAM 5,97 GB |
| Mode | Prototype theo code/cấu hình cũ | future_mse_joint |
| Seed | 234 | 234 |
| Train / test | 8.000 Normal + 8.100 Abnormal / 290 test | Như cột trái |
| Frame GT | 1.109.888 | 1.109.888 |
| Batch | 64 mỗi loader, ghép 128 | Như cột trái |
| Số epoch / update / eval | 10 / 1.250 / 130 | Như cột trái |
| LR nền / nhánh phụ | 2e-5 / 2e-4, giảm tại đầu epoch 5 và 9 | Như cột trái |
| Bật nhánh phụ / bắt đầu chọn best | Epoch 3 | Epoch 1 |
| CNN kernel / chiều ẩn / residual scale | 3 / 256 / 0,1 | Như cột trái |
| Loss phụ | MIL memory × 0,1 | MIL video × 0,1 + MSE × 0,1 |

Timestamp trong log không ghi timezone. Tên output có ngày 30/10 nhưng timestamp
của log MSE là 29/10; không dùng tên output để suy ra ngày train. Không thấy
Traceback, NaN/Inf, OOM hoặc marker resume trong hai log; cả hai có
`training_complete`, đủ 10 epoch và 13 lần eval/epoch. Đây là kiểm tra nội dung
log, chưa kiểm tra checkpoint hoặc dữ liệu trên Kaggle. Các đường dẫn/count
CSV khớp nhau nhưng log không có hash CSV/features để xác nhận hai bộ dữ liệu
giống hệt từng byte. Log cũng không ghi Git commit.

Thời lượng MSE dài hơn nhưng epoch đầu mất khoảng 60 phút, các epoch 3–10
khoảng 15 phút. Không đủ bằng chứng quy phần chênh thời gian cho chi phí CNN/MSE;
GPU của log memory không được ghi lại.

**Cách 1: CNN trích đặc trưng rồi đối chiếu với các mẫu Normal/Abnormal học được**

```text
CLIP f -> LGT -> F -> C/A gốc -> cộng residual -> score
                 |
                 +-> Conv1D(512,256,k3,padding1) -> GELU
                     -> Conv1D(256,256,k1) -> L2 normalize -> z
                     -> cosine với 8 mẫu Normal và 8 mẫu Abnormal
                     -> ghép [z, 16 độ tương tự]
                     -> hai đầu Linear riêng: delta_C và delta_A[14]
```

CNN nhận feature **sau LGT**. Kernel 3 dùng ngữ cảnh hai bên theo thời gian;
LGT đã xử lý ngữ cảnh trước đó. Các mẫu trong hai bank là tham số được học qua
nhiều batch/epoch bằng gradient, không phải danh sách frame đã lưu hoặc mẫu
được lấy từ tập test. Chỉ feature trung gian của batch hiện tại được tính ở
mỗi forward; trọng số CNN và các mẫu học được được giữ trong checkpoint.

Điểm memory tại vị trí t là:

```text
u_t = logsumexp_k(cos(z_t, P_abnormal[k]) / 0.1)
    - logsumexp_k(cos(z_t, P_normal[k]) / 0.1)
C_final = C_base + 0.1 * delta_C
A_final = A_base + 0.1 * delta_A
loss = loss_C + loss_A + loss_text + 0.1 * MIL_BCE(u)
```

Hai đầu hiệu chỉnh riêng có thể học khác nhau cho C và từng lớp của A. Nhãn
Normal/Abnormal mức video và MIL giúp hướng hai bank về mục tiêu phát hiện
bất thường; cosine đơn thuần chỉ đo độ giống. Việc cảnh xuất hiện nhiều lần
không tự động làm nó trở thành bất thường. Nhánh này không nhận text trực tiếp;
nhánh A gốc vẫn dùng text như VadCLIP.

Trong log này, CNN tắt ở epoch 1–2, học cùng C/A từ epoch 3. Gradient của các
loss liên quan có thể đi qua feature sau LGT về backbone trainable.

Code: [CNNVisualMemory](../../experiments/cnn_memory/cnn_memory.py),
[chỗ ghép vào C/A](../../experiments/cnn_memory/cnn_memory_model.py).
Đã đối chiếu thêm forward bản gốc của thí nghiệm ở commit `739aa21`.

**Cách 2: CNN học biểu diễn phục vụ chấm điểm và dự đoán feature kế tiếp bằng MSE**

```text
CLIP f -> LGT -> C/A gốc --------------------> cộng residual r -> score
      |
      +-> CNN nhân quả -> z -> Linear(256,1) -> r -> loss MIL video
                         |
                         +-> Linear(256,512) -> f_hat[t+1]
                                              -> MSE với f[t+1].detach()
```

CNN nhận feature CLIP **trước LGT**. Cấu trúc là left padding, Conv1D k3,
GELU, Conv1D k1, LayerNorm và GELU. Tại bước t, CNN dùng f[t-2], f[t-1], f[t];
đầu P dự đoán f[t+1]. Padding không tham gia MSE. Target là feature đầu vào
cố định đã detach, không phải feature LGT đang thay đổi hoặc nhãn bất thường.
`horizon=1` tính trên lưới feature sau `process_feat`, không đồng nghĩa một
frame gốc. Video dài được gộp trung bình về 256 bước trong training.

```text
loss_MSE = mean over valid pairs and 512 channels ((f_hat[t+1] - f[t+1])^2)
r_t = Linear(z_t)
C_final[t] = C_base[t] + 0.1 * r_t
A_final[t,Normal] = A_base[t,Normal]
A_final[t,j!=Normal] = A_base[t,j] + 0.1 * r_t
loss = loss_C + loss_A + loss_text
     + 0.1 * MIL_BCE(r) + 0.1 * loss_MSE
```

CNN, scorer, predictor và các thành phần trainable gốc học trong cùng batch,
một lần backward/optimizer step. Log xác nhận `encoder_frozen=False`, bật từ
epoch 1, không có pretrain riêng. MSE học trên cả video Normal và Abnormal.
Gradient MSE đi vào CNN/P; nhánh MSE không đi qua LGT hoặc text gốc.

Score bất thường lấy từ đầu r đã học bằng MIL. Sai số dự đoán MSE không được
lấy trực tiếp làm score. Khi evaluate/inference, predictor P không chạy và
không tính MSE. Cách này lưu tri thức trong trọng số CNN/scorer; không có bank
mẫu hoặc bước cosine để tìm cảnh cũ tương tự. Các khóa memory_slots/temperature
vẫn xuất hiện trong args chung nhưng không được sử dụng trong mode joint.

Do mọi lớp bất thường của A nhận cùng r, chênh lệch logits giữa hai lớp bất
thường tại một thời điểm giữ nguyên; tỷ lệ giữa các lớp đó trong softmax cũng
giữ nguyên. Residual thay đổi mức Normal so với nhóm Abnormal, còn lựa chọn
loại bất thường dựa vào A gốc. Đây là khác biệt đáng kể với đầu A[14] riêng
của cách 1.

Code: [encoder và MSE](../../experiments/cnn_memory/future_features.py),
[joint branch](../../experiments/cnn_memory/future_features.py#L108),
[train](../../experiments/cnn_memory/train.py).

**Phần giữ chung trong cả hai cách**

LGT, C, aggregation/Visual Prompt và dot product với text của A được giữ về
kiến trúc. Visual Prompt dùng C_base trước khi cộng residual. Nhánh C dùng
CLAS2: sigmoid, mean Hard Top-K rồi BCE nhãn video; nhánh A dùng CLASM:
mean Hard Top-K logits theo lớp rồi cross-entropy. k = floor(T/16)+1 theo số
bước feature hợp lệ. Không gán nhãn Abnormal cho mọi frame của một video Abnormal.

AUC1/AP1 dùng sigmoid(C); AUC2/AP2 dùng 1-softmax(A)[Normal]. Score được repeat
16 để đối chiếu frame GT. mAP dùng xác suất theo lớp của A và trung bình các
IoU 0,1–0,5. Evaluator dùng raw score, không bật video gate. Bởi vậy AUC/AP và
mAP đo các khía cạnh khác nhau; AUC2 thấp hơn vẫn có thể đi kèm mAP cao hơn.
Không so sánh trực tiếp độ lớn loss_memory giữa hai run: đầu ra memory khác
nhau, và log cũ ghi trung bình lũy kế trong khi log mới ghi loss từng batch.

**Kết quả tại checkpoint được chọn bằng test AUC1**

Mỗi cột dưới dùng tất cả metric tại cùng một checkpoint; đơn vị %.

| Metric | CNN memory | CNN joint MSE | MSE − memory (điểm %) |
| --- | ---: | ---: | ---: |
| AUC1 | 87.5759 | 87.4284 | -0.1476 |
| AP1 | 33.6538 | 32.0581 | -1.5957 |
| AUC2 | 86.3172 | 85.4930 | -0.8243 |
| AP2 | 29.1967 | 26.2342 | -2.9625 |
| mAP | 6.5643 | 7.1199 | +0.5556 |

CNN memory: epoch 7, batch 120, global step 870; metric tại dòng 384 và kết
quả cuối tại dòng 551. CNN joint MSE: epoch 3, batch 50, global step 300;
metric tại dòng 393–400 và kết quả cuối tại dòng 1615.

Hai trainer chọn best bằng test AUC1, không phải tập validation độc lập.
Bản memory chỉ cho chọn từ epoch 3; bản joint từ epoch 1. Dù hai best đều
nằm từ epoch 3 trở đi, lịch kích hoạt đã tạo ra hai quá trình học khác nhau.

| IoU | mAP memory tại best AUC1 (%) | mAP MSE tại best AUC1 (%) |
| --- | ---: | ---: |
| 0.1 | 12.75 | 12.79 |
| 0.2 | 9.23 | 9.74 |
| 0.3 | 6.21 | 6.45 |
| 0.4 | 2.74 | 3.74 |
| 0.5 | 1.89 | 2.87 |

Mức tăng tại IoU 0,4–0,5 là dấu hiệu đáng kiểm tra cho khả năng định vị thời
gian; hai run này chưa chứng minh cải thiện tổng quát hoặc nguyên nhân là MSE.

**Các đỉnh độc lập không phải cùng checkpoint**

- Memory: AUC2 cao nhất 86,3803%, epoch 6/batch 40. MSE: AUC2 cao nhất
  86,1244%, epoch 3/batch 20. Bản memory vẫn cao hơn nếu so đỉnh riêng của AUC2.
- Memory: mAP cao nhất toàn run 7,9980%, epoch 2/batch 90, lúc CNN còn tắt.
  mAP cao nhất khi CNN bật là 7,9668%, epoch 4/batch 90.
- MSE: mAP cao nhất 8,67%, epoch 3/batch 120. Tại đó AUC1 chỉ 86,6846%,
  AUC2 85,0418%; không ghép mAP này với AUC1 87,4284% thành metric của best.pt.
  Log mới in mAP ở các lần eval với hai chữ số thập phân; bảng best dùng
  JSON cuối có độ chính xác đầy đủ.

**Diễn biến từng epoch**

| Epoch | Memory bật | AUC1 đỉnh memory | AUC1 đỉnh MSE | AUC1 cuối memory | AUC1 cuối MSE | AUC2 cuối memory | AUC2 cuối MSE |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Không | 86.2204 | 86.6072 | 85.8229 | 86.2045 | 84.0570 | 84.4033 |
| 2 | Không | 87.0099 | 87.0998 | 86.9517 | 87.0998 | 85.2461 | 85.4583 |
| 3 | Có | 87.2665 | 87.4284 | 87.2665 | 86.9525 | 86.2169 | 85.5421 |
| 4 | Có | 87.4659 | 87.3606 | 86.7451 | 87.0025 | 85.6958 | 85.9422 |
| 5 | Có | 87.4131 | 87.2743 | 87.4131 | 87.2118 | 86.3020 | 85.8221 |
| 6 | Có | 87.5004 | 87.2208 | 87.4953 | 87.1240 | 86.2289 | 85.7041 |
| 7 | Có | 87.5759 | 87.2194 | 87.5701 | 87.1906 | 86.3286 | 85.8246 |
| 8 | Có | 87.5431 | 87.1697 | 87.5431 | 87.0507 | 86.2093 | 85.6426 |
| 9 | Có | 87.5449 | 87.0568 | 87.5349 | 87.0542 | 86.2127 | 85.6764 |
| 10 | Có | 87.5336 | 87.0719 | 87.5291 | 87.0719 | 86.2179 | 85.6857 |

MSE đạt AUC1 đỉnh từ epoch 3 rồi không vượt thêm; đỉnh mỗi epoch giảm về
87,0719% ở epoch 10. Memory tiếp tục tăng đến epoch 7 và giữ quanh 87,5%.
Đây là dấu hiệu objective training và chất lượng phát hiện trên test không
cùng tiến triển, phù hợp với khả năng overfitting hoặc mục tiêu phụ chưa phù
hợp; log không đủ để xác định nguyên nhân.

Trung bình 39 lần đánh giá của epoch 8–10, đơn vị %. Đây là trung bình theo
các checkpoint tương quan trong một run, không phải trung bình nhiều seed:

| Metric | Memory, mean epoch 8–10 | Joint MSE, mean epoch 8–10 |
| --- | ---: | ---: |
| AUC1 | 87.5225 | 87.0544 |
| AP1 | 33.2711 | 31.9962 |
| AUC2 | 86.1819 | 85.6851 |
| AP2 | 28.9430 | 28.3664 |
| mAP | 7.2085 | 7.5523 |

**Loss của joint MSE**

Mỗi hàng là trung bình đủ 125 batch của epoch; MSE chưa nhân trọng số và
weighted_MSE đã nhân 0,1. Số cặp là tổng cặp feature hợp lệ, không phải số frame GT.

| Epoch | Loss C | Loss A | Loss MIL CNN | MSE | Weighted MSE | Cặp feature |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.2503 | 1.6243 | 0.422631 | 0.102497 | 0.010250 | 2392888 |
| 2 | 0.0932 | 1.0166 | 0.172471 | 0.065409 | 0.006541 | 2391558 |
| 3 | 0.0513 | 0.7128 | 0.132015 | 0.058706 | 0.005871 | 2392099 |
| 4 | 0.0251 | 0.4871 | 0.093031 | 0.055069 | 0.005507 | 2393524 |
| 5 | 0.0140 | 0.3623 | 0.065875 | 0.053306 | 0.005331 | 2393556 |
| 6 | 0.0128 | 0.3403 | 0.061553 | 0.053060 | 0.005306 | 2394710 |
| 7 | 0.0119 | 0.3221 | 0.057444 | 0.052780 | 0.005278 | 2394994 |
| 8 | 0.0113 | 0.3063 | 0.054075 | 0.052466 | 0.005247 | 2392710 |
| 9 | 0.0107 | 0.2939 | 0.050757 | 0.052431 | 0.005243 | 2391790 |
| 10 | 0.0107 | 0.2919 | 0.050376 | 0.052382 | 0.005238 | 2392846 |

MSE giảm từ 0,102497 xuống 0,052382, khoảng 48,9%; MIL CNN giảm từ 0,422631
xuống 0,050376. Có hơn 2,39 triệu cặp/epoch nên MSE thực sự được kích hoạt,
không phải một nhánh rỗng. Tuy vậy AUC1 không tăng tương ứng. MSE thấp chứng
minh mô hình khớp target dự đoán tốt hơn trên train; chưa chứng minh z phân
biệt bất thường tốt hơn. Không dùng số loss đơn lẻ để suy ra độ lớn gradient.

**Nhận xét và đối chứng nên làm tiếp**

Nếu ưu tiên AUC/AP phát hiện frame, kết quả hiện có nghiêng về CNN memory.
Nếu ưu tiên mAP định vị theo lớp/thời gian, joint MSE cho tín hiệu tốt hơn
trong run này và đáng giữ để kiểm chứng tiếp. Chưa kết luận phương pháp nào
tốt hơn baseline vì không có run không-CNN ghép cặp cùng trainer/GPU tại đây.

Hai log chưa là phép ablation riêng cho MSE: thay đổi đồng thời đầu vào
sau/trước LGT, CNN hai phía/nhân quả và chuẩn hóa, bank cosine/scorer tuyến
tính, residual A riêng/theo một scalar, cùng warm-up 3/1. GPU của run memory
không xác định. Cùng seed không loại bỏ được các khác biệt này.

Đối chứng ưu tiên là giữ nguyên future_mse_joint, input, CNN, residual,
memory_start_epoch, optimizer và evaluator; chỉ đổi mse_loss_weight giữa
0 và 0,1. Sau đó chạy nhiều seed trên cùng GPU và cùng dữ liệu, báo cả
AUC/AP/mAP tại checkpoint theo cùng quy tắc. Không tắt luôn CNN hoặc loss
MIL khi đo riêng đóng góp của MSE.

Một giả thuyết cần kiểm tra là dự đoán feature kế tiếp chủ yếu học nền/cảnh
liên tục trên cả Normal và Abnormal. Có thể kiểm tra bằng sai số của phép
dự đoán đơn giản f_hat[t+1]=f[t], rồi so với predictor đã học. Chưa có dữ
liệu/feature thực để kiểm chứng giả thuyết này trong lần đọc log.

Nếu mục tiêu là nhận ra một mẫu bất thường đã gặp ở video khác, memory có
đối chiếu mẫu tường minh; joint MSE chỉ giữ tri thức trong trọng số. Cả hai
đang làm trên vector CLIP 512 chiều toàn cảnh, không có feature map không
gian để chỉ ra một vùng vật thể trong ảnh.

Chỉ tạo báo cáo và dữ liệu phân tích; không sửa model, notebook hoặc log nguồn.
Chi tiết mọi evaluation, cấu hình, hash và số dòng nguồn nằm trong
[DATA.json](SO_SANH_HAI_PHUONG_PHAP_CNN_2026-10-31_DATA.json).
