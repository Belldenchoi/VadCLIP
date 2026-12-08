# CNN Feature Enhancement with Gated Residual Fusion for VadCLIP

**Tài liệu thiết kế phương pháp – phiên bản baseline v1**  
**Ngày cập nhật:** 02/11/2026  
**Bài toán:** Weakly Supervised Video Anomaly Detection (WSVAD)

## 1. Mục tiêu

Bổ sung một nhánh **Temporal CNN Feature Enhancement** vào sau **LGT Adapter** của VadCLIP để khai thác thêm các mẫu đặc trưng cục bộ theo thời gian (*local temporal patterns*) từ video features đã được ngữ cảnh hóa.

Nhánh CNN **không** dự đoán anomaly độc lập. Thay vào đó, nó tăng cường feature dùng bởi **Binary Classifier của C-branch** thông qua **Gated Residual Fusion (GRF)**.

Các nguyên tắc được chốt cho bản đầu tiên:

1. **Giữ nguyên nhiệm vụ và đường xử lý A-branch** (video–text alignment). A-branch vẫn sử dụng video features gốc sau LGT.
2. **Giữ lại Binary Classifier hiện tại của C-branch** và chỉ thay đổi feature đầu vào của classifier bằng biểu diễn đã fusion.
3. **Chỉ dùng một lớp Conv1D** áp dụng lên **Original LGT Features**; không dùng Temporal Difference hoặc Local Deviation trong baseline này.
4. **Không sử dụng multi-scale CNN** (không có ba nhánh `k=[3,5,7]`), **không dùng dilation mở rộng** (`dilation=1`).
5. **Không tạo `logits_aux` hay auxiliary classification head**.
6. **Ban đầu giữ nguyên toàn bộ hàm loss gốc của VadCLIP**; chưa thêm auxiliary loss.
7. Đánh giá tác dụng của CNN + GRF trước, sau đó mới cân nhắc mở rộng.

> **Giả thuyết nghiên cứu:** Conv1D có thể học thêm các mẫu biến đổi cục bộ hữu ích cho việc phân biệt normal/anomalous snippets, ngay cả khi LGT đã mô hình hóa ngữ cảnh thời gian. Đây là giả thuyết cần xác minh thực nghiệm; không mặc định rằng CNN sẽ cải thiện kết quả.

---

## 2. Sơ đồ kiến trúc

```mermaid
flowchart TD
    A[CLIP Image Encoder] --> B[LGT Adapter]
    B --> H[Original LGT Features H\nB × T × 512]

    H --> C0[Original H]
    H --> C1[Temporal Conv1D\nk=3, s=1, d=1, p=1\n512 → 128]
    C1 --> P[Linear Projection\n128 → 512]
    P --> FC[F_CNN'\nB × T × 512]

    C0 --> G[Gate = sigmoid Linear concat H F_CNN']
    FC --> G
    FC --> M[Element-wise Multiplication]
    G --> M
    C0 --> R[Residual Addition]
    M --> R

    R --> ENH[Enhanced Features H'\nB × T × 512]
    ENH --> CL[C-branch Binary Classifier - giữ nguyên]
    CL --> LC[logits_C\nB × T × 1]

    H --> ALIGN[A-branch - giữ nguyên\nVideo–Text Alignment]
```

Sơ đồ thể hiện riêng phép fusion trên C-branch. Các thành phần và loss còn lại trong kiến trúc VadCLIP gốc tiếp tục hoạt động như trước.

---

## 3. Ký hiệu và kích thước dữ liệu

Đầu vào module là feature tensor sau LGT:

\[
H \in \mathbb{R}^{B \times T \times D}, \qquad D=512
\]

| Ký hiệu | Ý nghĩa | Ví dụ minh họa |
|---|---|---|
| `B` | Batch size: số video được xử lý cùng một batch | `16` |
| `T` | Temporal length: số temporal snippets/features trong mỗi video sau bước lấy mẫu/chia đoạn | `256` |
| `D` | Feature dimension: số chiều vector feature cho mỗi snippet | `512` |
| `H` | LGT video features gốc | `[B, T, 512]` |
| `F_CNN` | Kết quả Conv1D | `[B, T, 128]` |
| `F'_CNN` | CNN features sau projection | `[B, T, 512]` |
| `g` | Giá trị gate theo từng chiều feature | `[B, T, 512]` |
| `H'` | Video features đã fusion cho C-branch | `[B, T, 512]` |
| `logits_C` | Binary anomaly logits cho từng snippet | `[B, T, 1]` |

**Lưu ý:** `T=256` là ví dụ/cấu hình có thể gặp, **không** có nghĩa một snippet tương ứng đúng một giây. Thời lượng thực của snippet phụ thuộc vào tiền xử lý và sampling của dữ liệu.

---

## 4. Các bước của phương pháp

### 4.1. Original Features sau LGT

Lấy trực tiếp feature:

\[
H = \operatorname{LGT}(F_{\text{CLIP}})
\]

`H` đã chứa visual-semantic features có thông tin ngữ cảnh theo thời gian do LGT học được. Ở baseline này, **không sinh thêm** hai feature thủ công `Temporal Difference` và `Local Deviation`.

### 4.2. Một lớp Temporal Conv1D

Dùng Conv1D theo trục thời gian `T` để thu nhận quan hệ cục bộ giữa các snippets lân cận:

\[
F_{\mathrm{CNN}} = \operatorname{GELU}\bigl(\operatorname{Conv1D}(H)\bigr)
\]

Cấu hình ban đầu:

| Tham số | Giá trị |
|---|---:|
| `in_channels` | 512 |
| `out_channels` | 128 |
| `kernel_size` | 3 |
| `stride` | 1 |
| `dilation` | 1 |
| `padding` | 1 |

Với một lớp Conv1D duy nhất, `kernel_size=3` xử lý 3 vị trí liên tiếp trong chuỗi feature đã qua LGT. Do `stride=1`, `padding=1`, `dilation=1`, độ dài chuỗi đầu ra vẫn là `T`:

\[
[B,T,512] \rightarrow [B,T,128]
\]

Trong PyTorch, `nn.Conv1d` dùng bố cục `[B, channels, T]`, nên cần `transpose` trước và sau convolution.

### 4.3. Linear Projection

Chiếu feature từ 128 về 512 chiều để có thể thực hiện phép cộng residual với `H`:

\[
F'_{\mathrm{CNN},t}=W_pF_{\mathrm{CNN},t}+b_p
\]

\[
F'_{\mathrm{CNN}}\in\mathbb{R}^{B\times T\times512}
\]

### 4.4. Gated Residual Fusion

Tính gate từ feature gốc và feature CNN đã projection:

\[
g_t=\sigma\left(W_g[H_t;F'_{\mathrm{CNN},t}]+b_g\right)
\]

Trong đó `[ ; ]` biểu diễn phép concatenate theo chiều feature. Mỗi phần tử của `g_t` nằm trong `(0,1)`.

Kết hợp feature bằng phép nhân từng phần tử và cộng residual:

\[
\boxed{H'_t=H_t+g_t\odot F'_{\mathrm{CNN},t}}
\]

- **Residual path (`H_t`)** giữ lại feature gốc sau LGT.
- **CNN path (`F'_CNN,t`)** cung cấp feature được học bằng convolution theo thời gian.
- **Gate (`g_t`)** điều chỉnh mức độ đóng góp của CNN theo từng snippet và từng chiều feature.

**Gợi ý ổn định:** Có thể khởi tạo bias của gate ở giá trị âm, ví dụ `-2`, để CNN đóng góp ít trong giai đoạn training đầu. Đây là lựa chọn kỹ thuật có thể ablate, không phải điều kiện bắt buộc.

### 4.5. C-branch giữ Binary Classifier hiện tại

Truyền `H'` vào classifier gốc (giữ nguyên cấu trúc classifier của repository đang sử dụng):

\[
\boxed{z_t^C=\operatorname{BinaryClassifier}_{\mathrm{original}}(H'_t)}
\]

\[
\mathrm{logits}_C\in\mathbb{R}^{B\times T\times1}
\]

Nhánh CNN **không** sinh `logits_aux`. Chỉ còn một bộ anomaly logits từ C-branch như trước.

### 4.6. A-branch giữ nguyên

A-branch vẫn nhận `H` **trước fusion** để thực hiện visual–text alignment với đường đi và cơ chế supervision của VadCLIP gốc:

\[
\mathrm{A\text{-}branch\ input}=H
\]

**Phân biệt:** Ta giữ nguyên **đường dữ liệu, module và loss của A-branch**, nhưng nếu LGT được train end-to-end thì gradient mới từ CNN/C-branch vẫn có thể khiến shared LGT weights thay đổi, qua đó ảnh hưởng gián tiếp đến A-branch.

---

## 5. Cài đặt PyTorch tối giản

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNFeatureEnhancement(nn.Module):
    """Nhận [B, T, 512] và trả về [B, T, 512]."""

    def __init__(self, dim: int = 512, cnn_channels: int = 128):
        super().__init__()

        self.conv = nn.Conv1d(
            in_channels=dim,
            out_channels=cnn_channels,
            kernel_size=3,
            stride=1,
            dilation=1,
            padding=1,
        )
        self.proj = nn.Linear(cnn_channels, dim)
        self.gate = nn.Linear(dim * 2, dim)

        # Tuỳ chọn: ưu tiên residual path ở giai đoạn khởi tạo.
        nn.init.constant_(self.gate.bias, -2.0)

    def forward(self, H: torch.Tensor) -> torch.Tensor:
        # H: [B, T, 512]
        x = H.transpose(1, 2)           # [B, 512, T]
        x = F.gelu(self.conv(x))         # [B, 128, T]
        x = x.transpose(1, 2)           # [B, T, 128]

        F_cnn = self.proj(x)             # [B, T, 512]
        concat = torch.cat([H, F_cnn], dim=-1)  # [B, T, 1024]
        g = torch.sigmoid(self.gate(concat))    # [B, T, 512]

        H_enhanced = H + g * F_cnn       # [B, T, 512]
        return H_enhanced
```

**Cách sử dụng (minh họa):**

```python
# visual_features = model.encode_video(...)  # [B, T, 512], sau LGT
# enhanced_features = model.cnn_enhancement(visual_features)
#
# logits_C = model.classifier(
#     enhanced_features + model.mlp2(enhanced_features)
# )
#
# A-branch tiếp tục sử dụng visual_features (không phải enhanced_features).
```

> Đoạn sử dụng ở trên chỉ minh họa **vị trí can thiệp**. Cần đối chiếu `forward()`, tên biến và lớp classifier trong đúng commit của mã nguồn VadCLIP trước khi tích hợp. Nếu implementation gốc dùng residual MLP trước classifier, phải giữ đúng logic đó và chỉ thay input `H` bằng `H'` trong đường C-branch.

### Xử lý padding / variable-length videos

- Phải đảm bảo các vị trí padding không được đưa vào Top-K selection hoặc loss của video.
- Nếu CNN chạy trên chuỗi có padding, các snippet hợp lệ gần biên có thể bị ảnh hưởng bởi giá trị padding. Với batch có `lengths` khác nhau, cân nhắc chạy convolution trên từng valid segment hoặc dùng biện pháp mask phù hợp và kiểm chứng bằng test.
- Khi huấn luyện trên các snippet có độ dài thay đổi, dùng chính `lengths`/`padding_mask` của pipeline VadCLIP gốc.

---

## 6. Training và hàm loss

### Giai đoạn baseline: không thêm auxiliary loss

Giữ nguyên objective đầy đủ của VadCLIP gốc:

\[
\boxed{\mathcal{L}_{\mathrm{total}}=\mathcal{L}_{\mathrm{VadCLIP\ original}}}
\]

Loss của C-branch truyền gradient qua `Binary Classifier → Gated Residual Fusion → Conv1D` và qua residual path về LGT (nếu các tham số này được cho phép cập nhật). Các loss gốc khác tiếp tục được tính như bình thường.

**Không có**:

- `logits_aux`;
- classifier thứ hai;
- `L_aux` mới;
- temporal difference và local deviation trong bản đầu.

Nếu sau này kiểm chứng được CNN + GRF cải thiện chất lượng, mới xem xét bổ sung self-supervised/normality-aware regularization và kiểm tra lợi ích của nó bằng ablation riêng.

---

## 7. Kế hoạch thí nghiệm và ablation

| Thí nghiệm | Cấu hình | Loss | Ý nghĩa |
|---|---|---|---|
| **E0 – Baseline** | VadCLIP gốc, không thêm CNN | Original | Mốc tham chiếu |
| **E1 – CNN only** | LGT → Conv1D → Projection → residual addition *(không gate)* → C-classifier | Original | Kiểm tra tác dụng CNN đơn thuần |
| **E2 – CNN + GRF** | LGT → Conv1D → Projection → gated residual fusion → C-classifier | Original | Kiểm tra tác dụng gate; kiến trúc đề xuất |
| **E3 – Kernel ablation** | Như E2, thay `k=3` bằng `k=5` hoặc `k=7` (padding phù hợp) | Original | Kiểm tra độ dài receptive field |
| **E4 – Width ablation** | Như E2, `cnn_channels=64/128/256` | Original | Kiểm tra trade-off khả năng biểu diễn/chi phí |

Đảm bảo **cùng train/validation/test split, preprocessing, sampling, random seeds hợp lý, số epoch, optimizer và protocol đánh giá** để so sánh công bằng. Kết quả nên được báo cáo trung bình và độ lệch chuẩn qua nhiều seeds nếu khả thi.

Các chỉ số nên theo protocol dataset/repository:

- **Frame-level ROC-AUC** nếu dùng UCF-Crime.
- **Frame-level AP** nếu dùng XD-Violence.
- Có thể bổ sung inference latency, số parameters, FLOPs, và false positives trên normal videos.
- Quan sát per-category performance nếu protocol/dataset hỗ trợ.

Chú ý: dùng video-level labels cho training trong thiết lập weak supervision; không dùng frame-level test annotations để huấn luyện hoặc lựa chọn hyperparameter.

---

## 8. Ưu điểm, giới hạn và câu hỏi nghiên cứu

### Ưu điểm kỳ vọng

- Module nhỏ, dễ chèn vào kiến trúc đang có.
- Có thể học thêm local temporal patterns trên biểu diễn sau LGT.
- GRF cho phép điều tiết đóng góp của CNN trong khi vẫn giữ nguyên residual feature.
- **Không tăng số prediction heads**, tránh phải thiết kế thêm binary supervision bị trùng nhiệm vụ.
- Giữ nguyên interface `[B,T,512]` của C-branch classifier.

### Giới hạn / rủi ro

- LGT đã có temporal modeling; CNN có thể chỉ lặp lại thông tin cũ.
- `kernel_size=3` chỉ học cục bộ trực tiếp trên đầu vào đã được LGT contextualize; không tương đương với học motion trên raw frames.
- CNN/GRF có thể gây overfitting, làm tăng false positives hoặc khiến gate học đóng hoàn toàn.
- Phần fusion bổ sung chi phí tính toán tại inference.
- Chưa thể xem thiết kế là một contribution nghiên cứu mới mạnh trước khi có đối chiếu với các phương pháp tương tự và kết quả thực nghiệm đủ tốt.

### Câu hỏi cần trả lời qua thí nghiệm

1. CNN có cải thiện chất lượng của **C-branch** so với VadCLIP gốc không?
2. Gated fusion có tốt hơn cộng residual thông thường không?
3. CNN giúp ở những video/category bất thường nào và gây lỗi ở đâu?
4. Gate thực sự sử dụng feature CNN hay thường xuyên cho giá trị gần 0?
5. Thay đổi shared LGT do C-branch có ảnh hưởng tích cực hay tiêu cực đến A-branch?

---

## 9. Hướng mở rộng sau baseline (chưa triển khai)

Chỉ thử khi E2 đã cho tín hiệu tích cực hoặc khi cần làm rõ nguyên nhân:

- Bổ sung **Temporal Difference**: `D_t=H_t-H_(t-1)`.
- Bổ sung **Local Deviation**: `R_t=H_t-AvgPool(H)_t`.
- Thử **multi-kernel CNN**: `k=[3,5,7]`, các nhánh Conv1D chạy song song.
- Thử **dilated CNN**, nếu cần mở rộng temporal receptive field mà không tăng kernel size.
- Xem xét **normality-aware/contrastive auxiliary loss** sau khi đã thiết lập lợi ích rõ ràng của feature fusion; không cần `logits_aux` nếu loss được áp dụng trực tiếp trên representation.

---

## 10. Tóm tắt phương pháp đã chốt

```text
CLIP Image Encoder
        |
    LGT Adapter
        |
   H [B,T,512]
        |
        +---------------------> A-branch (giữ nguyên, dùng H)
        |
        +--------> Original residual H --------------------+
        |                                                  |
        +--------> Conv1D(k=3, s=1, d=1, p=1)             |
                          512 → 128                        |
                              |                            |
                         GELU + Projection                 |
                           128 → 512                       |
                              |                            |
                            F'_CNN                         |
                              |                            |
                   Gate(H, F'_CNN)                         |
                              |                            |
                   g ⊙ F'_CNN ----------------------------> +
                                                           |
                                             H' = H + g ⊙ F'_CNN
                                                           |
                                         Original C-branch Classifier
                                                           |
                                              logits_C [B,T,1]
```

**Kết luận:** Baseline v1 = **Original LGT Features → 1 Conv1D (`k=3`) → Linear Projection → Gated Residual Fusion → Binary Classifier gốc**. A-branch và các loss gốc không thay đổi. **Không có auxiliary logits, auxiliary loss, dilation mở rộng, Temporal Difference, Local Deviation hoặc multi-scale CNN** trong bản đầu tiên.
