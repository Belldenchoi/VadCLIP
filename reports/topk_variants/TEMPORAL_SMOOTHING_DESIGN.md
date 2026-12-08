# Thiết kế ngắn: làm trơn thời gian và Top-K liên tiếp

Các đường dẫn code và lệnh chạy trong tài liệu được tính từ gốc repository. Log đã lưu nằm trong [logs/](../../logs/); xem [mục lục báo cáo](../README.md).

Tài liệu này mô tả đúng đường chạy hiện tại của `train_ucf.py` tại commit
`2159963`. Mục tiêu là tách ba cơ chế dễ bị gọi chung là "làm trơn":

1. **Fixed Conv1D**: lấy trung bình cục bộ trước MIL pooling.
2. **Temporal Segment Top-K**: buộc K snippet được chọn phải liên tiếp.
3. **Temporal Smoothness Loss**: phạt độ biến thiên của xác suất liền kề.

Ba cơ chế tác động ở ba vị trí khác nhau và phải được ablation riêng trước khi
kết hợp.

## 1. Ký hiệu và baseline

### 1.1. Cách đọc ký hiệu

Với video thứ `b`:

- `B`: số video trong batch.
- `T_b`: số snippet hợp lệ; padding sau `T_b` luôn bị loại.
- `C`: số lớp, lớp Normal có chỉ số `0`.
- `t`: vị trí thời gian, chạy từ `0` đến `T_b-1`.
- `c`: chỉ số lớp, chạy từ `0` đến `C-1`.
- `u_{b,t}`: C-branch logit (`logits1`, kích thước `B x T x 1`).
- `v_{b,t,c}`: A-branch logit (`logits2`, kích thước `B x T x C`).
- `H_C`, `H_A`: kích thước kernel Conv1D của C/A-branch.
- `z^C_b`, `z^A_{b,c}`: score/logit cấp video sau khi pooling.

Số snippet được chọn từ video `b` là:

```math
K_b=\min\left(T_b,\left\lfloor\frac{T_b}{16}\right\rfloor+1\right).
```

Ví dụ: `T_b=256` thì `K_b=17`; `T_b=50` thì `K_b=4`.

### 1.2. Hard Top-K của C-branch

C-branch đổi logit thành xác suất bất thường:

```math
p^C_{b,t}=\sigma(u_{b,t}),
```

trong đó `sigma` là sigmoid, nên `p^C` nằm trong khoảng `[0,1]`.

Đầu tiên lấy tập chỉ số của `K_b` xác suất lớn nhất:

```math
\mathcal I^C_b=\operatorname{TopKIndices}(p^C_{b,:},K_b).
```

Sau đó lấy trung bình các xác suất đã chọn:

```math
z^C_b=\frac{1}{K_b}\sum_{t\in\mathcal I^C_b}p^C_{b,t}.
```

Ví dụ, với `p^C=[0.10,0.90,0.20,0.80]` và `K=2`, Hard Top-K chọn
`0.90` và `0.80`, nên `z^C=(0.90+0.80)/2=0.85`.

### 1.3. Hard Top-K của A-branch

A-branch làm riêng cho từng lớp `c`. Tập vị trí được chọn và logit video là:

```math
\mathcal I^A_{b,c}=\operatorname{TopKIndices}(v_{b,:,c},K_b),
```

```math
z^A_{b,c}=\frac{1}{K_b}\sum_{t\in\mathcal I^A_{b,c}}v_{b,t,c}.
```

Mỗi lớp có thể chọn các vị trí khác nhau. Các vị trí trong một tập Top-K cũng
không cần nằm cạnh nhau.

### 1.4. Hai MIL loss cơ sở

Với nhãn bất thường nhị phân `y^C_b` của video `b`, C-loss cho một video là:

```math
\ell^C_b=-\left[y^C_b\log z^C_b+(1-y^C_b)\log(1-z^C_b)\right].
```

Loss của batch là `L_C = mean_b(ell^C_b)`.

Với A-branch, trước tiên đổi vector logit video thành xác suất lớp:

```math
q^A_{b,c}=\frac{\exp(z^A_{b,c})}{\sum_{j=0}^{C-1}\exp(z^A_{b,j})}.
```

Sau đó dùng cross-entropy:

```math
\ell^A_b=-\sum_{c=0}^{C-1}y^A_{b,c}\log q^A_{b,c},
\qquad
\mathcal L_A=\frac{1}{B}\sum_{b=1}^{B}\ell^A_b.
```

Trong code, `y^A` được chuẩn hóa để tổng theo lớp bằng `1`. Baseline công bằng
dùng `--topk-pooling mean`, hai kernel bằng `1`, không Temporal Segment và
`--temporal-smoothness-branch none`.

## 2. Fixed Conv1D: trung bình trượt cố định

Với kernel lẻ `H=2r+1`, điểm tại thời gian `t` được thay bằng trung bình của
chính nó và `r` điểm ở mỗi bên:

```math
\bar x_{b,t,c}
=\frac{x_{b,t-r,c}+\cdots+x_{b,t,c}+\cdots+x_{b,t+r,c}}{H}.
```

Nếu cửa sổ đi ra ngoài video, giá trị biên được lặp lại. Viết đầy đủ bằng hàm
giới hạn chỉ số:

```math
\bar x_{b,t,c}=\frac{1}{H}\sum_{j=-r}^{r}x_{b,\pi(t+j),c},
\qquad
\pi(q)=\min(T_b-1,\max(0,q)).
```

Ví dụ với `x=[0.90,0.30,0.00]` và `H=3`:

```text
bar_x[0] = (0.90 + 0.90 + 0.30) / 3 = 0.70
bar_x[1] = (0.90 + 0.30 + 0.00) / 3 = 0.40
bar_x[2] = (0.30 + 0.00 + 0.00) / 3 = 0.10
```

Kernel có trọng số cố định `1/H`, chạy độc lập cho từng channel và không có
tham số học. `H=1` trả lại đúng đầu vào, tức là không làm trơn.

- **C-branch**: làm trơn `p^C`, sau đó dùng Hard Top-K gốc nếu không bật
  C Temporal Segment:

```math
\bar p^C_b=\operatorname{MeanConv1D}(p^C_b,H_C),
\qquad
z^{C,H}_b=\operatorname{MeanTopK}(\bar p^C_b,K_b).
```

- Nếu bật C Temporal Segment, C-branch tìm cửa sổ liên tiếp tốt nhất trên
  `bar(p^C)` thay cho Hard Top-K rời rạc.

- **A-branch**: làm trơn raw logits `v` trước khi tìm đoạn liên tiếp. Trong
  code hiện tại, `--temporal-smoothing-kernel` chỉ có tác dụng khi Temporal
  Segment đã active.

CLI: `--c-temporal-smoothing-kernel H` cho C và
`--temporal-smoothing-kernel H` cho A; `H` phải là số nguyên dương lẻ.

## 3. Temporal Segment Top-K: chọn K snippet liên tiếp

Mặc định, `--temporal-segment-topk` chỉ thay A-branch và C-branch tiếp tục Hard
Top-K. Commit hiện tại còn cho phép bật `--c-temporal-segment-topk` để C-branch
cũng chọn một đoạn liên tiếp. Với A-branch, đặt `x=v` nếu `H_A=1`, ngược lại
`x=bar(v)` sau Fixed Conv1D.

**Bước 1 — tính điểm cho mọi cửa sổ dài `K_b`.** Với cửa sổ bắt đầu tại `s`:

```math
m_{b,s,c}
=\frac{x_{b,s,c}+x_{b,s+1,c}+\cdots+x_{b,s+K_b-1,c}}{K_b}.
```

`s` chạy từ `0` đến `T_b-K_b`, nên không cửa sổ nào đi vào padding.

**Bước 2 — chọn cửa sổ có điểm trung bình lớn nhất.**

```math
s^*_{b,c}=\operatorname*{arg\,max}_{s}m_{b,s,c}.
```

`arg max` ở đây trả về **vị trí bắt đầu** của cửa sổ tốt nhất. Logit video cho
lớp `c` chính là trung bình của cửa sổ đó:

```math
z^{A,seg}_{b,c}=m_{b,s^*_{b,c},c}.
```

Khi bật C Temporal Segment, phép tính tương tự nhưng C chỉ có một score cho mỗi
thời điểm:

```math
m^C_{b,s}=\frac{1}{K_b}\sum_{j=0}^{K_b-1}\bar p^C_{b,s+j},
\qquad
z^{C,seg}_b=\max_s m^C_{b,s}.
```

Mỗi lớp chọn một cửa sổ riêng. Khác Hard Top-K, tập chỉ số luôn là
`{s*, s*+1, ..., s*+K_b-1}` nên không thể lấy các peak rời rạc.

Ví dụ với score của một lớp là `[0.10,0.90,0.20,0.80,0.70]` và `K=2`:

```text
cửa sổ [0.10, 0.90] -> mean = 0.50
cửa sổ [0.90, 0.20] -> mean = 0.55
cửa sổ [0.20, 0.80] -> mean = 0.50
cửa sổ [0.80, 0.70] -> mean = 0.75  <- được chọn
```

Hard Top-K sẽ chọn hai peak rời rạc `0.90` và `0.80`; Temporal Segment chọn
đoạn liên tiếp `[0.80,0.70]`.

A-branch chỉ active khi đồng thời bật `--temporal-segment-topk` và epoch hiện
tại lớn hơn hoặc bằng `--temporal-segment-start-epoch` (mặc định `6`). C-branch
chỉ active khi bật `--c-temporal-segment-topk` và đạt
`--c-temporal-segment-start-epoch` (mặc định `1`).

## 4. L1 Temporal Smoothness Loss

Regularizer được tính trực tiếp từ raw logits, không dùng đầu ra Conv1D và
không thay phép pooling.

Xác suất đưa vào regularizer là:

```math
p^C_{b,t}=\sigma(u_{b,t}),
\qquad
p^A_{b,t}=1-P(\mathrm{Normal}\mid v_{b,t,:}).
```

Nói cách khác, C dùng sigmoid score; A lấy `1` trừ xác suất của lớp Normal.

Với mỗi cặp thời gian liền kề, tính độ nhảy tuyệt đối:

```math
d_{b,t}=|p_{b,t+1}-p_{b,t}|.
```

Smoothness loss của một video là trung bình tất cả độ nhảy:

```math
\operatorname{TV}(p_b)=\frac{1}{T_b-1}
\sum_{t=0}^{T_b-2}|p_{b,t+1}-p_{b,t}|.
```

Ví dụ, với `p=[0.10,0.40,0.50]`:

```text
TV(p) = (|0.40-0.10| + |0.50-0.40|) / 2
      = (0.30 + 0.10) / 2
      = 0.20
```

Score thay đổi càng gắt thì TV càng lớn; score ổn định theo thời gian thì TV
càng nhỏ.

Mỗi video được mean riêng trước khi mean batch, để video dài không lấn át
video ngắn. Gọi `V={b | T_b>1}`:

```math
\mathcal L_{TV}^C=\frac{1}{|V|}\sum_{b\in V}\operatorname{TV}(p^C_b),
\qquad
\mathcal L_{TV}^A=\frac{1}{|V|}\sum_{b\in V}\operatorname{TV}(p^A_b).
```

`V` chỉ chứa các video có ít nhất hai snippet hợp lệ. Nếu `V` rỗng, loss bằng
zero nhưng vẫn giữ được gradient. Tổng loss là:

```math
\boxed{
\mathcal L_{total}
=\mathcal L_C+\mathcal L_A+\mathcal L_{text}
+\lambda_C\mathcal L_{TV}^C
+\lambda_A\mathcal L_{TV}^A
}
```

Trong đó:

- Nếu chọn branch `none`, cả hai thành phần TV bằng `0`.
- Nếu chọn `c`, chỉ giữ `lambda_C * L_TV^C`.
- Nếu chọn `a`, chỉ giữ `lambda_A * L_TV^A`.
- Nếu chọn `both`, giữ cả hai.
- Trước `--temporal-smoothness-start-epoch`, hai thành phần TV cũng bằng `0`.

Giá trị mặc định là `lambda_C=0.01`, `lambda_A=0.05`; branch mặc định là
`none`.

## 5. Thiết kế ablation

Giữ cùng seed, data split, batch size, learning rate, số epoch và evaluator.
Không bật AIS, Soft Top-K hoặc Multi-K trong nhóm ablation làm trơn.

| Phương pháp | C-branch | A-branch | Loss làm trơn | Mục đích |
|---|---|---|---|---|
| Baseline gốc | Hard Top-K, `H_C=1` | Hard Top-K | Không | Mốc so sánh |
| Top-K liên tiếp trên A | Hard Top-K, `H_C=1` | Đoạn liên tiếp, `H_A=1` | Không | Riêng ràng buộc K liên tiếp |
| Top-K liên tiếp và Conv1D trên A | Hard Top-K, `H_C=1` | Đoạn liên tiếp, `H_A=3` | Không | Thêm Conv1D riêng trên A |
| Conv1D trên C | Hard Top-K, `H_C=3` | Hard Top-K | Không | Conv1D riêng trên C |
| Conv1D trên C và Top-K liên tiếp + Conv1D trên A | Hard Top-K, `H_C=3` | Đoạn liên tiếp, `H_A=3` | Không | Làm trơn cả C và A, chỉ A lấy K liên tiếp |
| Top-K liên tiếp + Conv1D trên cả C và A | Đoạn liên tiếp, `H_C=3` | Đoạn liên tiếp, `H_A=3` | Không | Cả hai branch cùng Conv1D và K liên tiếp |
| Làm trơn chỉ trên C | Hard Top-K, `H_C=1` | Hard Top-K | Chỉ C | Riêng loss làm trơn trên C |
| Làm trơn chỉ trên A | Hard Top-K, `H_C=1` | Hard Top-K | Chỉ A | Riêng loss làm trơn trên A |
| Làm trơn trên cả C và A | Hard Top-K, `H_C=1` | Hard Top-K | C và A | Chạy sau hai thử nghiệm làm trơn riêng lẻ |
| Kết hợp các cấu hình đơn tốt nhất | Cấu hình đơn tốt nhất | Cấu hình đơn tốt nhất | branch tốt nhất | Kiểm tra tương tác cuối cùng |

Các so sánh có thể quy nguyên nhân:

```text
Baseline -> Top-K liên tiếp A : tác động của K liên tiếp
Top-K liên tiếp A -> thêm Conv1D A : tác động riêng của Conv1D A
Baseline -> Conv1D C : tác động riêng của Conv1D C
Conv1D A -> thêm Conv1D C : tác động thêm của Conv1D C
C Conv1D + A liên tiếp -> cả C và A liên tiếp : tác động của K liên tiếp trên C
Baseline -> TV chỉ C : tác động riêng của TV C
Baseline -> TV chỉ A : tác động riêng của TV A
TV riêng từng branch -> TV cả hai branch : tương tác TV giữa C và A
```

Với các ablation TV, bắt buộc để hai kernel bằng `1` nhằm tránh double
smoothing. Với các ablation Conv1D/Top-K liên tiếp, để
`--temporal-smoothness-branch none`.

Mỗi run phải ghi `AUC1/AP1`, `AUC2/AP2`, `mAP@IoU`, `average_mAP`, config và
epoch kích hoạt. A-only vẫn có thể làm metric C thay đổi vì hai branch dùng
chung temporal features; vì vậy không chỉ đọc AUC2/AP2.

## 6. Biên train/evaluation và trạng thái implementation

Tất cả ba cơ chế trên chỉ tác động trong **training** (pooling hoặc auxiliary
loss). Evaluator hiện tại luôn dùng raw scores:

```math
\text{C-score}_t=\sigma(u_t),
\qquad
\text{A-score}_t=1-P(\mathrm{Normal}\mid v_{t,:}).
```

Không Conv1D, không Segment Top-K và không TV post-processing lúc test; log xác
nhận `temporal_eval_active=False evaluation_mode=original`.

Các tài liệu cũ có nhắc `--temporal-segment-weighted` và
`--temporal-segment-temperature`, nhưng hai flag này không tồn tại trong parser
ở commit hiện tại. Vì vậy thiết kế thực thi hiện tại chỉ dùng arithmetic mean
trong cửa sổ liên tiếp; Weighted Segment phải được xem là biến thể lịch sử hoặc
đề xuất, không phải cấu hình chạy hợp lệ hiện nay.

## 7. Kết quả AUC1 từ log hiện có — cập nhật 2026-09-05

### 7.1. Quy ước đọc và phạm vi so sánh

- `Peak AUC1` là AUC1 lớn nhất trong toàn bộ 120 lần evaluation của một run.
- `AUC1 tại epoch e` là AUC1 lớn nhất trong 12 lần evaluation thuộc epoch `e`,
  không phải lần evaluation cuối epoch.
- AUC1 được đổi sang phần trăm; `Delta baseline` là chênh lệch điểm phần trăm so với
  AUC1 tốt nhất của baseline **tại đúng epoch mà phương pháp đạt peak**.
- Các log chính đều ghi 10 epoch và batch size 64. Parser hiện tại mặc định seed
  234, nhưng dòng cấu hình trong log không ghi seed nên log tự nó không chứng
  minh được seed thực tế.
- Log baseline dùng định dạng cũ. Các phương pháp còn lại, trừ Weighted Temporal
  Segment lịch sử, dùng raw-score evaluator. [dual_k_diagnostic.log](../../logs/dual_k_diagnostic.log) không đưa vào
  báo cáo này.

Tên phương pháp và log tương ứng:

| Phương pháp | Cấu hình | Log |
|---|---|---|
| Baseline gốc | Hard Top-K gốc trên C và A | [ucf_mean.txt](../../logs/ucf_mean.txt) |
| A liên tiếp + Conv1D k3 | C Hard Top-K; A Segment + Conv1D `H_A=3` | [ucf_segment_conv1d_k3.txt](../../logs/ucf_segment_conv1d_k3.txt) |
| C Conv1D k3 + A liên tiếp Conv1D k3 | C Conv1D `H_C=3` + Hard Top-K; A Segment + Conv1D `H_A=3` | [ucf_ca_conv1d_k3.txt](../../logs/ucf_ca_conv1d_k3.txt) |
| C+A liên tiếp + Conv1D k3 | C và A đều Segment + Conv1D kernel 3 | [ucf_contiguous_conv1d_k3_both.txt](../../logs/ucf_contiguous_conv1d_k3_both.txt) |
| Làm trơn chỉ trên A | Hard Top-K gốc + loss làm trơn chỉ trên A, `lambda_A=0.05` | [smooth_a_only.txt](../../logs/smooth_a_only.txt) |
| Top-K mềm + làm trơn A | Top-K mềm + loss làm trơn chỉ trên A, `lambda_A=0.05` | [ucf_soft_smooth_a.txt](../../logs/ucf_soft_smooth_a.txt) |
| A liên tiếp Conv1D k3 + làm trơn A | A liên tiếp + Conv1D k3 và loss làm trơn chỉ trên A, `lambda_A=0.05` | [segment_conv3_smooth_a.txt](../../logs/segment_conv3_smooth_a.txt) |
| Top-K đoạn liên tiếp có trọng số (lịch sử) | Đoạn liên tiếp có trọng số, kernel 1 | [t1_weighted_temporal.txt](../../logs/t1_weighted_temporal.txt) |
| Top-K mềm | Soft Top-K trên C và A | [ucf_soft.txt](../../logs/ucf_soft.txt) |
| Multi-K | Multi-K trên C và A | [ucf_multi_k.txt](../../logs/ucf_multi_k.txt) |
| AIS | Adaptive Instance Selection với Top-K trung bình | [ucf_ais.txt](../../logs/ucf_ais.txt) |

### 7.2. Peak của từng phương pháp

| Hạng | Phương pháp | Peak AUC1 | Epoch / batch | Delta baseline cùng epoch |
|---:|---|---:|---:|---:|
| 1 | Top-K mềm | **87.9186%** | 6 / 10 | +0.7960 pp |
| 2 | C+A liên tiếp + Conv1D k3 | 87.8478% | 10 / 10 | +0.6776 pp |
| 3 | Làm trơn chỉ trên A | 87.8428% | 10 / 10 | +0.6726 pp |
| 4 | Top-K đoạn liên tiếp có trọng số (lịch sử) | 87.7259% | 5 / 10 | +0.6484 pp |
| 5 | C Conv1D k3 + A liên tiếp Conv1D k3 | 87.7132% | 5 / 60 | +0.6357 pp |
| 6 | A liên tiếp + Conv1D k3 | 87.7113% | 8 / 10 | +0.6043 pp |
| 7 | Top-K mềm + làm trơn A | 87.6296% | 10 / 10 | +0.4594 pp |
| 8 | Multi-K | 87.5770% | 9 / 20 | +0.4192 pp |
| 9 | AIS | 87.5305% | 10 / 10 | +0.3603 pp |
| 10 | A liên tiếp Conv1D k3 + làm trơn A | 87.3506% | 8 / 120 | +0.2436 pp |
| 11 | Baseline gốc | 87.1721% | 2 / 50 | 0.0000 pp |

Top-K đoạn liên tiếp có trọng số chỉ là kết quả tham khảo: log dùng
`--temporal-segment-weighted`, một flag đã
bị bỏ khỏi parser hiện tại. Log này ghi `temporal_eval_active=True` với kernel 1;
kernel 1 là phép đồng nhất, nhưng đường code/evaluator vẫn không được audit giống
các run mới nên không dùng phương pháp này để chọn cấu hình hiện tại.

### 7.3. So sánh chéo tại đúng epoch xuất hiện peak

Mỗi ô dưới đây là AUC1 tốt nhất của phương pháp tương ứng trong epoch ở đầu
hàng. Các epoch được chọn là những epoch xuất hiện peak của các run trong ma trận.
Giá trị lớn nhất trong mỗi hàng được in đậm.

| Epoch (run đạt peak) | Gốc | Top-K mềm | Multi-K | AIS | A liên tiếp + Conv1D k3 | C Conv1D + A liên tiếp Conv1D | C+A liên tiếp + Conv1D k3 | Làm trơn A | Top-K mềm + làm trơn A | A liên tiếp Conv1D + làm trơn A | Có trọng số (cũ) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 (Baseline) | 87.1721 | **87.7646** | 87.1026 | 86.7053 | 87.1685 | 87.3848 | 87.1695 | 87.3666 | 86.9683 | 86.9415 | 87.1348 |
| 5 (C Conv + A liên tiếp; có trọng số) | 87.0775 | 87.6674 | 87.5739 | 87.5173 | 87.6931 | 87.7132 | **87.8365** | 87.8168 | 87.5556 | 87.3253 | 87.7259 |
| 6 (Top-K mềm) | 87.1226 | **87.9186** | 87.5757 | 87.5120 | 87.6701 | 87.6532 | 87.8074 | 87.7500 | 87.6290 | 87.2741 | 87.4495 |
| 8 (A liên tiếp; A liên tiếp + làm trơn A) | 87.1070 | 87.8177 | 87.5649 | 87.5114 | 87.7113 | 87.6207 | 87.8136 | **87.8363** | 87.6013 | 87.3506 | 87.3523 |
| 9 (Multi-K) | 87.1578 | **87.8984** | 87.5770 | 87.5232 | 87.7063 | 87.7066 | 87.8424 | 87.8325 | 87.6238 | 87.3484 | 87.2518 |
| 10 (C+A liên tiếp; làm trơn A; AIS) | 87.1702 | **87.9045** | 87.5753 | 87.5305 | 87.7109 | 87.7130 | 87.8478 | 87.8428 | 87.6296 | 87.3500 | 87.2525 |

Đơn vị của bảng là `% AUC1`, không phải tỉ lệ `[0,1]`.

### 7.4. Kết luận từ một seed

1. Top-K mềm đạt peak cao nhất ở `87.9186%` tại epoch 6.
2. So với baseline ở đúng epoch 6, Top-K mềm cao hơn `0.7960 pp`.
3. Top-K liên tiếp + Conv1D trên cả C và A và làm trơn chỉ trên A lần lượt đứng
   thứ hai và thứ ba.
4. Multi-K và AIS đạt peak thấp hơn các cấu hình đứng đầu trong các log hiện có.
5. Không run nào đạt mốc công bố 88.02%; phương pháp tốt nhất còn thiếu `0.1014 pp`.

### 7.5. Hai log delayed-start và các ô ablation còn thiếu

Hai log cũ dưới đây không có dòng audit `temporal_eval_active`, nên chỉ dùng làm
tham khảo, không đưa vào ma trận chính:

| Cấu hình lịch sử | Peak AUC1 | Epoch / batch | Delta baseline cùng epoch |
|---|---:|---:|---:|
| A Segment `H_A=1`, start epoch 6 ([t2_temporal_start6.txt](../../logs/t2_temporal_start6.txt)) | 87.4660% | 9 / 50 | +0.3082 pp |
| A Segment + Conv1D `H_A=3`, start epoch 6 ([ucf_temporal_k_log.txt](../../logs/ucf_temporal_k_log.txt)) | 87.6915% | 8 / 10 | +0.5845 pp |

Chưa có log khớp chính xác cho Top-K liên tiếp trên A bắt đầu từ epoch 1,
Conv1D chỉ trên C, TV chỉ trên C và TV trên cả hai branch. Vì vậy bảng hiện tại
chưa thể tách riêng hoàn toàn tác động của Conv1D C hay TV C.
