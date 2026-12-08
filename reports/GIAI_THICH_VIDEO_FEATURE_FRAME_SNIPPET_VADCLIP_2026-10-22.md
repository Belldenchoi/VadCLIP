# Video feature của VadCLIP: frame, snippet và đầu ra sau LGT

Đối chiếu ngày 22/10/2026 với bài báo, repo chính thức và code tại `D:\VAD-CLIP\VadCLIP`.

Đã kiểm tra trực tiếp code nền bạn giữ trong `src/`: `crop.py`, `clip/model.py`, `utils/dataset.py`, `utils/tools.py`, `model.py`, `utils/layers.py`, hai trainer và hai evaluator UCF/XD. Không sửa file nào trong `src/`. Các số dòng local dưới đây thuộc bản đang lưu trong workspace, có thể khác số dòng của repo upstream.

**Kết luận:** CLIP image encoder mã hóa từng ảnh/crop thành vector 512 chiều. Pipeline VadCLIP xử lý một chuỗi vector theo thời gian; đầu ra sau LGT vẫn có một vector cho mỗi vị trí của chuỗi đầu vào, nhưng mỗi vector đã có ngữ cảnh từ các vị trí khác. Không nên hiểu đó là một vector độc lập cho mọi frame gốc, hoặc khẳng định encoder nhận 16 frame ghép chung để tạo một vector.

| Vị trí trong pipeline | Kích thước thông thường, bỏ qua batch | Đơn vị thực sự |
| --- | --- | --- |
| Một lần mã hóa ảnh bằng CLIP | `512` | Một ảnh/crop đầu vào |
| Một file feature `.npy` | `M × 512` | M vị trí thời gian được lưu offline |
| Đầu vào train sau `process_feat` | `256 × 512` mặc định | Các bin feature được lấy trung bình nếu M > 256, hoặc feature gốc và padding nếu M <= 256 |
| Đầu vào test sau `process_split` | Các chunk `256 × 512` | Chia chuỗi feature thành chunk, không resample cả video về 256 vị trí |
| `visual_features` sau `encode_video` | `T × 512` | T vector có ngữ cảnh trong chuỗi/chunk hiện tại |
| Logits C / A | `T × 1` / `T × K` | Một điểm C hoặc K logits A tại mỗi vị trí |
| Score dùng đánh giá frame-level | `16M` giá trị cho M vị trí hợp lệ | Mỗi score tại một vị trí feature được lặp 16 lần |

M là số hàng thực tế trong `.npy`; T là độ dài chuỗi đưa vào một lượt model, mặc định 256; K=14 với UCF-Crime. Các kích thước và đơn vị ở trên được suy ra từ [dataset loader](../src/utils/dataset.py), [tiền xử lý](../src/utils/tools.py), [model](../src/model.py) và [evaluator](../src/ucf_test.py).

**Dẫn chứng trực tiếp từ code trong `src/`.**

| File và dòng local | Thao tác đã kiểm tra | Ý nghĩa |
| --- | --- | --- |
| `crop.py:101`, `108–115` | Tạo video giả lập 3 ảnh; vòng lặp gọi `encode_image` trên từng ảnh rồi `cat(dim=0)` | Script minh họa cho 3 ảnh ra 3 hàng feature; không có bước gom cố định 16 ảnh |
| `clip/model.py:211`, `223–240` | `Conv2d` tạo patch trong ảnh; lấy token `x[:, 0, :]` và chiếu sang embedding | Image encoder tạo vector tổng hợp của một ảnh/crop, không giữ bản đồ vị trí không gian ở đầu ra này |
| `utils/dataset.py:25–29`, `46–50` | `np.load` rồi `process_feat` khi train hoặc `process_split` khi test | Mô hình được cấp feature đã lưu, không nhận video thô trong trainer |
| `utils/tools.py:60–90` | Chia bin bằng `linspace`, lấy `mean` các hàng feature khi M > 256 | Token train có thể là trung bình nhiều vị trí feature |
| `utils/tools.py:92–106` | Cắt các chunk liên tiếp và pad | Test giữ các hàng feature hợp lệ, không trung bình cả video về 256 hàng |
| `model.py:161–183` | Transformer, hai nhánh GCN, nối theo chiều feature rồi linear | `B×T×512 → B×T×512`; T được giữ nguyên sau LGT |
| `utils/layers.py:89–104` | `adj @ (input @ weight)` cộng residual | GCN tổng hợp giữa các vị trí thời gian mà không giảm số vị trí |
| `model.py:218–236` | Classifier C và phép nhân video-text của A | Logits vẫn gắn với T vị trí feature |
| `ucf_test.py:48–73`, `xd_test.py:48–72` | Loại hàng padding bằng `len_cur`, sau đó repeat score 16 lần | Đánh giá theo frame bằng score mở rộng, không có thêm dự đoán độc lập cho từng frame gốc |

Tên tham số `images` trong `encode_video` không có nghĩa hàm nhận ảnh thô. Theo luồng gọi thực tế từ loader và trainer, nó là tensor feature 3 chiều `B×T×512`.

Lưu ý phạm vi: bản `src/model.py` hiện có thêm giao diện `encode_c_features`, `return_visual_features` và `return_c_features` hỗ trợ trả feature cho thí nghiệm. Vì vậy không gọi toàn bộ file này là bản upstream nguyên trạng; các kết luận ở đây được đối chiếu trên code đang lưu, tập trung vào luồng feature và LGT.

**Bài báo dùng thuật ngữ frame-level ở cấp biểu diễn.**

Mục Method → Local and Global Temporal Adapter → Local Module mô tả `X_clip ∈ R^(n×d)` là “frame-level features”, với d=512. Mô hình dùng image encoder rồi mới bổ sung quan hệ thời gian bằng LGT. Thuật ngữ này không tự chứng minh rằng toàn bộ frame của video gốc đều được lưu thành feature riêng. Nguồn: [VadCLIP, phần LGT](https://arxiv.org/html/2308.11681#S3.SS2); [PDF bài báo](https://arxiv.org/pdf/2308.11681).

**Con số 16 mô tả độ phân giải thời gian của feature/score.**

Trong Issue #1, chủ repo `nwpu-zxr` trả lời ngày 02/01/2024: “we also sample features every 16 frames.” Đây là xác nhận trực tiếp về khoảng lấy mẫu. Vì vậy, M thường ở quy mô số frame gốc chia 16; khi nói về pipeline thực thi, gọi mỗi hàng là một token/vị trí thời gian giúp tránh nhầm với mọi frame gốc. Nguồn: [trả lời của chủ repo trong Issue #1](https://github.com/nwpu-zxr/VadCLIP/issues/1).

**Xếp các feature theo thời gian khác với ghép nhiều frame vào một feature.**

Trong `src/crop.py`, ảnh thứ i được đưa riêng vào `encode_image`; vector mới được nối vào chiều thời gian:

```python
feature = model.encode_image(img)
video_features = torch.cat([video_features, feature], dim=0)
```

Với M ảnh, thao tác này tạo M hàng feature, mỗi hàng 512 chiều. Nó không biến 16 hàng thành một hàng 8192 chiều, cũng không ghép 16 ảnh thành một ảnh. Đây là script minh họa crop/encode, sử dụng video giả lập; nó không phải mã đầy đủ của quá trình đọc video và chọn frame offline. Nguồn: [crop.py local, dòng 100–115](../src/crop.py); [crop.py chính thức, dòng 97–110 tại lần đối chiếu](https://github.com/nwpu-zxr/VadCLIP/blob/main/src/crop.py#L97-L110).

Trong CLIP ViT đang dùng, image encoder lấy token tổng hợp của mỗi ảnh. `16` trong tên ViT-B/16 là kích thước patch ảnh 16×16, khác với khoảng lấy mẫu 16 frame theo thời gian. Có thể đối chiếu `Conv2d` và token tổng hợp trong [VisionTransformer local](../src/clip/model.py).

**Có bước gộp feature rõ ràng khi chuẩn bị dữ liệu train.**

`UCFDataset` tải `.npy`, sau đó gọi `process_feat`. Với M > 256, hàm `uniform_extract` chia các hàng feature thành 256 khoảng và lấy trung bình theo từng khoảng. Với M <= 256, code giữ các hàng hợp lệ và thêm padding. Ví dụ minh họa: 1024 hàng feature được đưa về 256 bin, mỗi bin trung bình 4 hàng. Đây là gộp vector đã trích xuất, không phải một encoder nhận 4 hoặc 16 ảnh thô đồng thời. Nguồn: [tools.py local, dòng 60–90](../src/utils/tools.py); [tools.py chính thức](https://github.com/nwpu-zxr/VadCLIP/blob/main/src/utils/tools.py).

Ở test, `process_split` chia chuỗi thành các chunk và pad chunk cần thiết; không áp dụng việc lấy trung bình toàn bộ video về 256 vị trí. Nguồn: [tools.py local, dòng 92–106](../src/utils/tools.py).

Đã chạy riêng các hàm NumPy nguyên bản trên dữ liệu giả lập `1024×512`: train cho `256×512`, mỗi bin trung bình đúng 4 hàng; test giữ nguyên 1024 hàng hợp lệ. Code hiện tại tạo 5 chunk `256×512` trong trường hợp này, trong đó chunk cuối toàn padding do `split_num = int(clip_length / length) + 1`. Evaluator chỉ lấy `len_cur` hàng hợp lệ. Đây là kiểm tra tiền xử lý bằng dữ liệu giả lập, không phải chạy model hoặc xác minh bộ feature được phát hành.

**Sau LGT, một vị trí vẫn tồn tại nhưng nội dung đã có quan hệ thời gian.**

`encode_video` chạy Transformer và GCN, giữ chiều T, rồi trả tensor `B×T×512`. Do có attention và graph aggregation, vector ở vị trí t có thể chứa thông tin từ nhiều vị trí trong chuỗi/chunk hiện tại. Đó là sự tổng hợp ngữ cảnh trên các feature; không phải thao tác ghép ảnh thô. Nguồn: [encode_video local, dòng 161–183](../src/model.py); [encode_video chính thức, dòng 146–167 tại lần đối chiếu](https://github.com/nwpu-zxr/VadCLIP/blob/main/src/model.py#L146-L167).

**Frame-level AUC dùng score được mở rộng về trục frame.**

Evaluator dùng `np.repeat(ap1, 16)` và `np.repeat(ap2, 16)` trước khi tính AUC với GT. Ví dụ, ba score `[0.1, 0.8, 0.3]` tạo 48 giá trị: 16 giá trị 0.1, rồi 16 giá trị 0.8, rồi 16 giá trị 0.3. Vì vậy, tên metric frame-level không có nghĩa model đã đưa ra 48 dự đoán độc lập từ 48 ảnh. Nguồn: [ucf_test.py local, dòng 65–73](../src/ucf_test.py); [evaluator chính thức](https://github.com/nwpu-zxr/VadCLIP/blob/main/src/ucf_test.py).

**Điều chưa thể khẳng định về bộ feature được phát hành.**

Các nguồn đã kiểm tra chưa cung cấp đầy đủ cách chọn một frame trong mỗi khoảng 16 frame, hay có thêm bước lấy trung bình feature của 16 frame ở giai đoạn tạo `.npy` hay không. Issue #29 nêu rõ người dùng đã thử cả lấy một frame mỗi 16 frame và trung bình feature của 16 frame nhưng đều chưa khớp feature được chia sẻ; trang đã kiểm tra chưa có trả lời giải thích của chủ repo. Nguồn: [Issue #29](https://github.com/nwpu-zxr/VadCLIP/issues/29).

Các bình luận cho rằng chắc chắn lấy trung bình 16 frame trong [Issue #14](https://github.com/nwpu-zxr/VadCLIP/issues/14) và [Issue #17](https://github.com/nwpu-zxr/VadCLIP/issues/17) là ý kiến của người dùng, không phải xác nhận của chủ repo. Chúng không đủ làm căn cứ chốt công thức trích xuất offline. Hình dạng `M×512` và phép repeat 16 cũng không phân biệt được hai cách này.

Trong trao đổi thiết kế/thí nghiệm, cách diễn đạt chính xác là: **feature ảnh từ CLIP → chuỗi feature ở các vị trí thời gian → có thể gộp thành bin khi train → feature có ngữ cảnh sau LGT → score được mở rộng về frame để đánh giá**. Nếu dùng từ snippet, cần nêu rõ đó là đơn vị thời gian của pipeline, chưa mặc định là một clip 16 frame được đưa chung vào image encoder.
