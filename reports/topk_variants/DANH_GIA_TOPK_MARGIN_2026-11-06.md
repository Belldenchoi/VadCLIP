# Kết hợp baseline Temporal-A / Top-K liên tiếp với margin loss

Ngày đối chiếu: 06/11/2026. Nguồn chính:
[VadCLIP_Abnormal_Background_Separation_Loss-Thanh_comment.docx](VadCLIP_Abnormal_Background_Separation_Loss-Thanh_comment.docx).
Đã đọc 60 đoạn nội dung, cả 5 nhận xét và hình kiến trúc đi kèm. Giữ nguyên
file Word, `src/`, notebook và code nguồn Finetune; phần triển khai chỉ nằm
trong `experiments/topk_variants/`.

**Đã chuyển hai loss từ Finetune theo yêu cầu tiếp theo của người dùng.**
Hướng dẫn chính thức và ba cell Kaggle R0/R1/R2 nằm tại
[FINETUNE_MARGINS.md](../../experiments/topk_variants/FINETUNE_MARGINS.md).
Nguồn là checkout `330f3661edde133f09318ae1ed79e8af74894ca6` của
`VanLinh2801/Finetune-VadCLIP`. Các cell giữ cấu hình notebook nguồn:
`both`, ratio 0,15, lambda 0,05; Ranking margin 0,20, Background margin 0,15;
warm-up một epoch, kích hoạt từ epoch 2. Gợi ý C-only/margin 0,1/warm-up hai
epoch trong phân tích ban đầu là phương án thử riêng, không phải cấu hình
đã chuyển từ nguồn.

**Phạm vi đã được người dùng làm rõ:** mốc cần giữ là Temporal-A/R trong
`logs/segment_a_conv3_smooth_a.txt`, đạt đỉnh test AUC1 **88,1147%**. Đề xuất
ban đầu dùng Hard Top-K thuần cho cả C/A đã được sửa về đúng baseline này.

**Có thể kết hợp.** Top-K quyết định các vị trí tham gia tổng hợp score;
margin loss quy định khoảng cách giữa những score đã chọn. Margin là loss
phụ lúc train, không đòi hỏi CNN, GRF, bộ nhớ mẫu hoặc thay evaluator.

## 1. Mốc Top-K để quay về

Giữ nguyên baseline **R: Temporal-A**, không chuyển cả hai nhánh về Hard
Top-K rời rạc. Header và dòng kích hoạt trong log xác nhận:

- C: Hard Top-K mean gốc; không C-segment, không C smoothing.
- A: lọc trung bình Conv1D kernel 3 trên logits, chọn đoạn K vị trí liên
  tiếp có mean lớn nhất theo từng lớp; bật từ epoch 1.
- Giữ TV/smoothness loss nhánh A, weight 0,05, bật từ epoch 1.
- Giữ LGT trainable, Visual Prompt và text regularization gốc.
- Evaluator dùng raw score như cũ (`temporal_eval_active=False`).

Conv1D ở đây là bộ lọc trung bình cố định, không phải nhánh CNN học feature
đã thử trong `cnn_memory`. Không ghép CNN/GRF, PCA, Dual-K hoặc AIS vào run margin.

```text
CLIP features .npy -> LGT trainable -> H
    C: classifier(H + mlp2(H)) -> sigmoid -> Hard Top-K mean -> BCE
    A: Visual Prompt + dot product -> Conv1D mean k3 cố định
       -> đoạn K liên tiếp tốt nhất theo lớp -> cross-entropy
    text: regularization gốc
    TV-A: smoothness loss x 0.05
```

Với số vị trí hợp lệ T_i:

\[
K_i=\min(T_i,\lfloor T_i/16\rfloor+1),\qquad
a_i=\frac{1}{K_i}\sum_{t\in\operatorname{TopK}(s_i,K_i)}s_{i,t},
\quad s_{i,t}=\sigma(\operatorname{logit}_{C,i,t}).
\]

T là số bước feature hợp lệ, không tự động đồng nhất với số frame video gốc.
`src/ucf_train.py::CLAS2` là BCE trên a_i. Trong baseline R, C vẫn dùng
score đó, còn `CLASM` của trainer thí nghiệm nhận logits A đã qua chọn đoạn
liên tiếp và kernel 3. `--topk-pooling mean` phải đi cùng các cờ Temporal-A
bên dưới để tái lập cấu hình, không dùng riêng cờ `mean` rồi gọi đó là R.

```text
--topk-pooling mean
--temporal-segment-topk --temporal-segment-start-epoch 1
--c-temporal-smoothing-kernel 1
--temporal-smoothing-kernel 3
--temporal-smoothness-branch a --temporal-smoothness-start-epoch 1
--a-temporal-smoothness-weight 0.05
```

Không bật `--c-temporal-segment-topk`. Dùng cùng trainer, lịch evaluate,
reload/checkpoint policy cho R và R+margin; không trộn với trainer CNN.

Log tham chiếu có 120 lần evaluate. Đỉnh AUC1 tại epoch 8/batch 10 (dòng 882):
AUC1 88,1147%, AP1 33,8774%, AUC2 86,1986%, AP2 28,3988%, mAP khoảng 7,82%.
Đây là metric cùng thời điểm best-test AUC1 của một run, không phải bảo đảm
mọi lần chạy lại đều đạt 88,1147%.

**Feature tải sẵn từ repo tác giả là CLIP trước LGT**; vẫn chạy LGT. Không
dùng chế độ `post_lgt` của run GRF cũ cho bộ feature này.

## 2. Báo cáo có ba hướng, trong đó hai hướng dùng margin

| Mục trong Word | Cặp/nhóm so sánh | Cách ghép với Top-K cũ |
| --- | --- | --- |
| 2. Abnormal Background Separation | High-score và low-score trong cùng video Abnormal | Thêm loss trên score theo thời gian, giữ nguyên loss Top-K gốc |
| 3. Normal Top-K Suppression | Top-K score cao trong video Normal | Loss phụ giảm false positive; không phải margin trong bản gốc |
| 4. Ranking Margin | Trung bình score đại diện của nhóm Abnormal và Normal trong batch | Thêm hinge loss trên Top-K phụ của raw C/A; không đổi selector task |

### Mục 4: Ranking Margin giữa Normal và Abnormal

Trong bản chuyển từ Finetune, a_i dưới đây là mean Top-K **phụ**, với
K_aux=max(1,floor(r*T_i)), không dùng K của task C/A. Score là sigmoid(C)
hoặc 1-softmax(A)[Normal]. Với `both`, tính riêng loss mỗi nhánh rồi lấy
trung bình hai loss.

\[
\bar a_A=\operatorname{mean}_{i:y_i=1}a_i,\qquad
\bar a_N=\operatorname{mean}_{j:y_j=0}a_j,
\]

\[
L_{rank}=\max(0,m-\bar a_A+\bar a_N),\qquad
L_{total}=\underbrace{L_{BCE,C}+L_{CE,A\text{-segment}}+L_{text}
+0.05L_{TV,A}}_{L_R}+\lambda(epoch)L_{rank}.
\]

Mỗi video có trọng số như nhau trong trung bình nhóm; không gộp tất cả
snippet của cả nhóm rồi lấy một Top-K chung. Dùng nhãn video của tập train.

Ví dụ: Abnormal trung bình 0,55, Normal 0,50, margin 0,10 -> loss 0,05.
Abnormal 0,75, Normal 0,50 -> khoảng cách đã đủ, loss bằng 0. BCE vẫn neo
score về nhãn; margin bổ sung yêu cầu chênh lệch tương đối.

Ưu điểm: dùng trực tiếp các score đã có của Top-K, ít thêm giả định về vị trí
abnormal. Hạn chế: trung bình nhóm có thể che những cặp video khó còn sai.
Thêm margin trên raw score C/A không thay selector liên tiếp của task A;
đây vẫn là **R + margin**. Nếu muốn margin trực tiếp trên đoạn A đã chọn
thì phải thử riêng; hai loss nguồn không dùng segment pooling.

### Mục 2: tách abnormal candidate và background trong cùng video

Với từng video Abnormal, chọn H là các score cao nhất và L là các score
thấp nhất. Công thức tài liệu:

\[
L_{bg,i}=\max(0,m+\max(L_i)-\min(H_i)).
\]

Lấy trung bình L_bg trên các video Abnormal đủ điều kiện. H/L là ứng viên
theo dự đoán hiện tại, không phải nhãn thời gian thật. Loss tạo khoảng cách,
nhưng không tự xác nhận vị trí đã chọn là bất thường đúng.

Tài liệu dùng `K_aux=max(1,floor(r*T))`, ví dụ r=0,15. Đây là K riêng của
loss phụ: T=256 cho K_aux=38, trong khi K_MIL gốc là 17. Không thay K của
BCE/cross-entropy bằng K_aux nếu mục tiêu là chỉ thêm một cơ chế.

Nếu giữ công thức biên min/max, cần loại padding, bỏ video T<2 và giới hạn
K_aux <= floor(T/2) để H/L không chồng lên nhau. Nếu H=L chỉ có một vị trí,
loss bằng margin nhưng gradient của chênh lệch có thể triệt tiêu.

Theo nhận xét của thầy về dùng average, có thể thử biến thể riêng:

\[
L_{bg,mean}=\max(0,m+\operatorname{mean}(L)-\operatorname{mean}(H)).
\]

Bản min/max ràng buộc biên hai nhóm; bản mean chỉ ràng buộc trung bình nên
có thể còn các cặp biên chưa đạt margin. Không coi hai công thức tương đương.

## 3. Đối chiếu với các margin loss đã có trong code

### `ranking_loss.py::c_pairwise_ranking`

Code hiện tại tính:

\[
L_{old}=\operatorname{mean}_{i\in A,j\in N}\max(0,m-a_i+a_j).
\]

Khác mục 4 của Word, vốn tính hinge sau khi lấy trung bình hai nhóm.
Đã kiểm tra bằng ví dụ CPU: Abnormal=[0,7; 0,5], Normal=[0,6; 0,0], m=0,1.
Công thức mục 4 cho 0,00; code all-pairs hiện tại cho 0,05. Cặp khó vẫn vi
phạm dù trung bình toàn nhóm đã đạt margin.

Ngoài ra `validate_ranking_config` hiện chặn `--c-ranking-loss` khi
`--topk-pooling mean`, yêu cầu `soft`, đồng thời cấm các cờ Temporal-A/
smoothing. Đã gọi parser/validator và xác nhận
lỗi `--c-ranking-loss requires --topk-pooling soft`. Cờ cũ vẫn giữ nguyên
ý nghĩa và giới hạn. Bản chuyển mới dùng `--finetune-margin ranking` để
thực hiện đúng hinge giữa hai trung bình nhóm trên baseline R; không sửa
validator hoặc công thức của loss cũ.

### `snippet_pca_loss.py::snippet_score_ranking`

Code này dùng score Top-K của video Abnormal so với score lớn nhất của
các video Normal khác trong batch. Nó không lấy Bottom-K trong cùng
video Abnormal nên khác mục 2. Chỉ dùng `--snippet-ranking-loss` cũng không
thực hiện Abnormal Background Separation như tài liệu mới.

## 4. Cả 5 nhận xét của thầy ảnh hưởng gì đến cách thử

1. **Average vùng abnormal so với average video Normal:** khả thi dưới dạng
   một biến thể. Với nhãn video, vùng abnormal phải do model chọn; không lấy
   annotation thời gian của tập test. Top-K có thể rời rạc, chưa phải một
   đoạn liên tục. Mean toàn bộ video Normal cũng khác mean Top-K Normal
   trong mục 4; nên đặt thành ablation riêng.
2. **Xem xét min/max/average:** lựa chọn thay đổi mức chặt của ràng buộc;
   thử riêng, không thay công thức rồi gộp kết quả dưới cùng một tên.
3. **Warm-up cố định hoặc động:** lần đầu nên dùng lịch cố định để dễ tái
   hiện. Nếu dùng ngưỡng validation thì phải có validation riêng, không dùng
   test AUC hiện đang theo dõi để bật/tắt loss. Tín hiệu loss train là một
   hướng khác cần định nghĩa rõ trước khi chạy.
4. **Normal suppression không ép quá mức:** gợi ý ngưỡng có thể triển khai
   bằng `relu(mean(topk(score))-tau)` hoặc trung bình `relu(score-tau)` trên
   Top-K. Hai cách khác nhau; cách thứ hai chỉ phạt từng điểm vượt ngưỡng.
   Chưa nên thêm cùng margin ngay ở run đầu vì BCE Normal đã phạt score cao.
5. **Warm-up cho Ranking Margin:** áp dụng lịch đã định nghĩa ở mục 3 cho
   cả run và ghi rõ epoch kích hoạt trong log/checkpoint.

## 5. Thí nghiệm tối thiểu đề xuất

| Run | Phần giữ cố định | Thay đổi duy nhất |
| --- | --- | --- |
| R0 | Baseline R: C Hard Top-K, A segment + k3 + TV 0,05 | Đối chứng cùng cấu hình log 88,1147% |
| R1 | Như R0 | Ranking Margin nguồn, tính riêng C/A rồi trung bình (`both`) |
| R2 | Như R0 | Abnormal Background Separation nguồn, `both` |

Nên chạy R0/R1 trước nếu muốn giữ baseline cao nhất và thêm ít thay đổi nhất. R2 trả
lời câu hỏi khác: có tách background trong video Abnormal tốt hơn không.
Chỉ thử kết hợp hai margin sau khi đã biết tác dụng riêng của từng cái.

Cell chạy hiện tại dùng lambda 0,05; margin Ranking 0,20 hoặc Background
0,15; ratio 0,15; epoch 1 chưa cộng loss, bật từ epoch 2, như notebook
nguồn. Chưa có bằng chứng đây là thông số tối ưu cho baseline R.
Giữ K của C và độ dài đoạn A gốc, kernel 3, TV-A 0,05,
seed, CSV/features/order, LR, batch size, số epoch, lịch evaluate và chọn
checkpoint như nhau giữa R0/R1/R2. Không thay baseline bằng E0 Hard Top-K thuần.

Mới đặt margin trên C không có nghĩa AUC2 cố định: gradient C vẫn có thể
cập nhật LGT dùng chung và các tham số vốn liên kết với A. Nếu thử thêm
margin trên A, dùng anomaly probability `1-softmax(logits_A)[Normal]`,
không đưa nguyên ma trận logits 14 lớp vào công thức binary margin.

Inference/evaluate vẫn dùng sigmoid(C), 1-softmax(A)[Normal], repeat 16 và
mAP như evaluator cũ; không tính margin, không biết trước nhãn video test.
Log nên ghi loss margin thô, lambda*loss, gap và tỷ lệ vi phạm để biết loss
còn hoạt động hay đã về 0. Đánh giá AUC1/AP1, AUC2/AP2 và mAP ở cùng
checkpoint, phân biệt best-test với validation độc lập.

## Trạng thái kiểm chứng

- Đã đọc Word cùng 5 comment và xem hình kiến trúc được nhúng.
- Đã đối chiếu loss, validator, vị trí cộng loss và pooling của code hiện tại.
- Đã đối chiếu header, các dòng kích hoạt và đỉnh AUC1 của log R; xác nhận
  đoạn liên tiếp chỉ ở A, C vẫn là Hard Top-K rời rạc.
- Đã tính ví dụ CPU về batch-mean/all-pairs, K=17 so với K_aux=38 và chiều
  gradient của hinge tách nhóm. Đây là kiểm tra công thức, không phải train.
- Đã thêm hai mode riêng `--finetune-margin ranking|background`; mặc định
  `none`. Không cho ghép chung hoặc trộn với các auxiliary cũ.
- Cả 116 kiểm tra CPU Top-K đã qua, gồm 14 kiểm tra mới; đối chiếu AST,
  giá trị loss và gradient với Finetune khớp trực tiếp. Khi tắt loss mới,
  trajectory weights/optimizer/scheduler/RNG của đối chứng CPU giữ nguyên.
- Ba cell Kaggle đã qua parser, IPython transform và Bash syntax; 146 file
  được bảo vệ giữ nguyên hash, gồm `src/`, notebook, CNN và nguồn Finetune.
- Chưa chạy GPU/Kaggle/UCF-Crime và chưa có AUC mới cho hai kết hợp này.
