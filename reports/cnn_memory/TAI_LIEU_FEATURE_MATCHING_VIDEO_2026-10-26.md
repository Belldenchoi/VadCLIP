# Tận dụng feature để tìm mẫu tương tự giữa các video

Ngày đối chiếu tài liệu: 26/10/2026. Các đề xuất ghép vào VadCLIP dưới đây là hướng thử nghiệm, chưa phải kết quả cải thiện AUC đã được kiểm chứng.

## 1. Hướng nào sát bài toán hiện tại?

Có ba cách khai thác feature đã trích xuất:

| Hướng | So khớp với gì? | Tín hiệu thu được |
|---|---|---|
| Truy hồi mẫu tham chiếu | Feature của những đoạn video huấn luyện đã lưu | Đoạn mới giống mẫu nào, thuộc video nào, ở thời điểm nào |
| So khớp chuỗi theo thời gian | Hai chuỗi feature của hai video | Một hành động/đoạn hình ảnh có khớp liên tục theo thời gian hay chỉ giống một frame |
| Bộ nhớ prototype | Những vector đại diện được học hoặc cập nhật từ dữ liệu | Feature gần mẫu bình thường hay bất thường hơn |

Trong [CNNVisualMemory hiện tại](../../experiments/cnn_memory/cnn_memory.py), `self.prototypes` là `nn.Parameter` khởi tạo ngẫu nhiên rồi học bằng gradient. Nó chưa lưu danh sách feature của các đoạn video tham chiếu thật. Nếu muốn truy ngược về video và đoạn đã gặp, cần một bộ nhớ mẫu có thêm `video_id`, vị trí thời gian và nguồn nhãn.

Feature đang dùng là chuỗi vector toàn cục `[T, 512]`. Có thể so khớp các vị trí thời gian bằng cosine hoặc attention; không thể khôi phục vị trí vùng ảnh chỉ bằng cách đổi shape vector này. Để tìm một vùng cụ thể trong frame, cần trích xuất lại feature patch/region. Xem thêm [ghi chú frame/snippet](../GIAI_THICH_VIDEO_FEATURE_FRAME_SNIPPET_VADCLIP_2026-10-22.md).

## 2. Những bài nên đọc

### 2.1. ViSiL — sát nhất với ý tưởng CNN nhận ra mẫu lặp

**ViSiL: Fine-grained Spatio-Temporal Video Similarity Learning — ICCV 2019.**

[Bài báo](https://arxiv.org/abs/1908.07410) · [PDF](https://arxiv.org/pdf/1908.07410) · [Code tác giả](https://github.com/MKLab-ITI/visil)

ViSiL so khớp feature vùng để tạo ma trận tương đồng frame–frame giữa hai video, rồi dùng CNN bốn lớp học mẫu tương đồng theo thời gian. Đầu ra phục vụ truy hồi video.

**Gợi ý áp dụng:** tạo ma trận cosine từ chuỗi feature VadCLIP rồi học độ khớp của những đoạn liên tiếp. Đây là biến thể dùng vector toàn cục; tái hiện đầy đủ ViSiL cần feature vùng. Bài không trực tiếp cung cấp điểm bất thường.

### 2.2. VideoPatchCore — sát với việc lưu và tìm lại feature mẫu thật

**VideoPatchCore: An Effective Method to Memorize Normality for Video Anomaly Detection — ACCV 2024.**

[Bài báo](https://arxiv.org/abs/2409.16225) · [Toàn văn](https://arxiv.org/html/2409.16225v5) · [PDF](https://arxiv.org/pdf/2409.16225) · [Code tác giả](https://github.com/SkiddieAhn/Paper-VideoPatchCore)

Bài xây dựng bộ nhớ bình thường cho thông tin không gian, thời gian và ngữ nghĩa; dùng khoảng cách đến mẫu gần nhất để phát hiện bất thường. Phương pháp dùng encoder đóng băng, chọn tập đại diện và không cần huấn luyện encoder.

**Gợi ý áp dụng:** thử bộ nhớ feature Normal và nearest neighbor trước. Bản đầy đủ dùng feature trung gian CLIP ResNet-101 và luồng vùng/đối tượng; `.npy` toàn cục hiện tại chỉ đủ cho một biến thể đơn giản.

### 2.3. UR-DMU — sát nhất với bài toán weakly supervised VAD

**Dual Memory Units with Uncertainty Regulation for Weakly Supervised Video Anomaly Detection — AAAI 2023.**

[Bài báo](https://arxiv.org/abs/2302.05160) · [PDF](https://arxiv.org/pdf/2302.05160) · [Code tác giả](https://github.com/henrryzh1/UR-DMU)

Bài dùng hai bộ nhớ prototype Normal/Abnormal, attention thời gian và mô hình hóa bất định của dữ liệu bình thường. Có đánh giá trên UCF-Crime và XD-Violence.

**Gợi ý áp dụng:** tham khảo cách phân biệt hai nhóm mẫu và xử lý nhiễu. Thí nghiệm `cnn_memory` hiện tại có ý tưởng hai nhóm prototype nhưng chưa tái hiện đầy đủ UR-DMU; không thể gán kết quả bài báo cho nhánh hiện tại.

### 2.4. TransVCL — khi cần biết đoạn khớp nằm ở đâu

**TransVCL: Attention-enhanced Video Copy Localization Network with Flexible Supervision — AAAI 2023.**

[Bài báo](https://arxiv.org/abs/2211.13090) · [PDF](https://arxiv.org/pdf/2211.13090) · [Code tác giả](https://github.com/transvcl/TransVCL)

TransVCL nhận chuỗi feature frame của hai video, tăng cường bằng self/cross attention, tạo ma trận tương đồng rồi định vị các đoạn sao chép.

**Gợi ý áp dụng:** học căn chỉnh query–reference và tìm khoảng thời gian khớp. Nhiệm vụ gốc là tìm nội dung sao chép; nhận ra hai hành động cùng loại trong những cảnh quay khác nhau cần mục tiêu huấn luyện và dữ liệu phù hợp hơn.

### 2.5. TRX — khi “tương tự” là cùng hành động

**Temporal-Relational CrossTransformers for Few-Shot Action Recognition — CVPR 2021.**

[Bài báo](https://arxiv.org/abs/2101.06184) · [PDF](https://arxiv.org/pdf/2101.06184) · [Code tác giả](https://github.com/tobyperrett/trx)

TRX dùng cross-attention để so khớp những bộ frame có thứ tự giữa video query và các video support. Prototype lớp phụ thuộc query được tạo từ những đoạn support liên quan, hỗ trợ hành động khác tốc độ hoặc lệch thời điểm.

**Gợi ý áp dụng:** tham khảo đối sánh hành động với các đoạn mẫu đã xác nhận. Thiết lập few-shot có support được gán nhãn khác với nhãn cấp video của UCF-Crime.

### 2.6. MNAD — để học bộ nhớ prototype rõ hơn

**Learning Memory-guided Normality for Anomaly Detection — CVPR 2020.**

[Bài báo](https://arxiv.org/abs/2003.13228) · [PDF](https://arxiv.org/pdf/2003.13228) · [Code tác giả](https://github.com/cvlab-yonsei/MNAD)

MNAD học các mẫu bình thường trong bộ nhớ, với hai loss compactness và separateness để feature gần mẫu phù hợp, đồng thời duy trì tính phân biệt giữa các mẫu. Phương pháp gắn với tái tạo/dự đoán frame.

**Gợi ý áp dụng:** tham khảo ràng buộc cho prototype để giảm việc các slot học cùng một mẫu. Chỉ đưa loss vào feature VadCLIP là một biến thể, cần kiểm tra riêng.

### 2.7. MRAD — tham khảo thêm về CLIP và feature–label memory

**MRAD: Zero-Shot Anomaly Detection with Memory-Driven Retrieval — arXiv 2026.**

[Bài báo](https://arxiv.org/abs/2602.00522) · [PDF](https://arxiv.org/pdf/2602.00522)

Bản MRAD-TF đóng băng CLIP và lưu cặp feature–label ở mức ảnh/pixel, sau đó truy hồi bằng độ tương đồng. Các biến thể bổ sung học metric hoặc dùng tín hiệu truy hồi hỗ trợ prompt.

**Giới hạn:** bài đánh giá trên ảnh công nghiệp/y tế, chưa chứng minh hiệu quả trên video UCF-Crime. Nguồn đã kiểm tra là bản arXiv; không khẳng định tình trạng chấp nhận hội nghị hoặc code đã phát hành.

## 3. Cách chuyển ý tưởng sang VadCLIP

Phần này là đề xuất thử nghiệm của chúng ta, không phải mô tả nguyên bản của một bài báo.

### A. Truy hồi từ bộ nhớ feature thật

Lưu feature từ tập train vào `M_N` (Normal); chỉ thêm `M_A` (Abnormal) khi có các đoạn đủ tin cậy. Mỗi mẫu cần đi kèm video và vị trí thời gian để kiểm tra lại bằng hình ảnh.

Với feature đã chuẩn hóa, một tín hiệu đối chiếu đơn giản là:

\[
r_t=\max_{a\in M_A}\cos(z_t,a)-\max_{n\in M_N}\cos(z_t,n).
\]

`r_t` dương cho biết mẫu gần bộ nhớ Abnormal hơn Normal. Đây là điểm đối chiếu, chưa phải xác suất bất thường được hiệu chỉnh. Khi chỉ có `M_N`, có thể thử độ mới `1 - max cosine(z_t, M_N)` làm baseline.

Tín hiệu nhị phân này phù hợp để thử hỗ trợ nhánh C trước. Để hỗ trợ từng nhãn ở nhánh A, cần bộ nhớ theo lớp hoặc một head được học từ tín hiệu truy hồi; độ tương đồng Normal/Abnormal đơn thuần chưa cho biết loại sự kiện.

### B. CNN trên ma trận tương đồng giữa hai đoạn

Với đoạn cần xét có `T_q` feature và đoạn tham chiếu có `T_r` feature:

\[
S_{t,j}=\cos(z_t^{query},z_j^{reference}),\qquad S\in\mathbb{R}^{T_q\times T_r}.
\]

Đưa `S` qua CNN 2D để học những vùng khớp liên tục, rồi thiết kế phép tổng hợp trả lại tín hiệu theo `T_q`. Hai chiều của CNN là hai trục thời gian query/reference. Khác với Conv1D hiện tại, CNN này xử lý quan hệ giữa hai chuỗi.

Có thể truy hồi một số đoạn ứng viên trước rồi mới tính ma trận, nhằm giảm chi phí so khớp với toàn bộ tập train. Ghép điểm hỗ trợ vào C hoặc A cần ablation riêng, với cùng trainer và cấu hình baseline.

## 4. Những điểm quyết định ý nghĩa của phép so khớp

- **Giống nhau chưa đủ để kết luận bất thường.** Mẫu giống cảnh bình thường nên giảm báo động; mẫu giống sự kiện bất thường đã xác nhận có thể tăng bằng chứng. Mẫu bất thường mới cũng có thể chưa gần bất kỳ mẫu Abnormal nào.
- **Nhãn cấp video không phải nhãn từng frame.** Video Abnormal vẫn chứa nhiều đoạn Normal; đưa toàn bộ feature của video đó vào `M_A` sẽ làm nhiễu bộ nhớ.
- **Query và memory phải cùng không gian feature.** Có thể bắt đầu bằng CLIP `.npy` cố định. Nếu lưu feature sau LGT/CNN trong lúc các lớp này tiếp tục học, cần tạo lại memory theo checkpoint hoặc có cơ chế cập nhật nhất quán.
- **Bộ nhớ chỉ dùng tập train.** Không dùng video test/nhãn test để chọn mẫu. Khi kiểm tra khả năng tìm mẫu ở video khác, loại chính video query và các crop/bản trùng nguồn khỏi kết quả truy hồi.
- **Kiểm tra mẫu được tìm lại.** Ngoài AUC1/AUC2, cần xem đoạn nào được truy hồi để biết mô hình học hành động hay chỉ nhớ bối cảnh/camera.

## 5. Thứ tự đọc và thử phù hợp

1. **ViSiL:** hiểu CNN trên ma trận tương đồng và cách khai thác chuỗi khớp.
2. **VideoPatchCore:** hiểu bộ nhớ feature thật, chọn tập đại diện và nearest neighbor.
3. **UR-DMU:** hiểu cách đặt Normal/Abnormal memory vào đúng bài toán weakly supervised VAD.

Thử nghiệm đầu tiên nên là bộ nhớ Normal từ feature CLIP cố định, chưa thêm CNN mới, để kiểm tra feature hiện tại có tạo được tín hiệu truy hồi hữu ích hay không. Sau đó mới thử bộ nhớ Abnormal có chọn lọc hoặc CNN so khớp chuỗi. Giữ các phép thử trong `experiments/`, giữ nguyên LGT và `src/`.
