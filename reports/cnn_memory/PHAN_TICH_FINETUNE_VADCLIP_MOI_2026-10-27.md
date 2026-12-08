# Xem xét cách làm của Finetune-VadCLIP mới

Ngày kiểm tra: 27/10/2026. Snapshot được đọc: `D:\VAD-CLIP\Finetune-VadCLIP`, commit `330f3661edde133f09318ae1ed79e8af74894ca6`, origin `VanLinh2801/Finetune-VadCLIP`.

Phạm vi tập trung vào CNN và nhánh hiệu chỉnh điểm vì đây là phần liên quan trực tiếp tới yêu cầu dùng image feature. Đây là phân tích code và artifact có sẵn; không chạy lại UCF-Crime, không thay đổi code trong `src/` của hai repository.

## 1. Có ba cách đưa CNN vào mô hình

| Implementation | Đầu vào CNN | Đầu ra | Tác động tới VadCLIP |
|---|---|---|---|
| `model_temporal_score.py` | `F + MLP2(F)`, với `F` sau LGT | Một giá trị hiệu chỉnh cho mỗi vị trí | Giữ classifier gốc, chỉ cộng vào C; A dùng C gốc để tạo Visual Prompt |
| `model_cnn_vadclip.py` | Feature sau LGT | Logit C cho mỗi vị trí | Xóa classifier và MLP2 gốc; CNN thay toàn bộ đường chấm điểm C |
| `model_cnn_replace_lgt.py` | Feature CLIP `.npy` trước LGT | Feature thời gian và logit C | Xóa LGT, positional embedding và classifier gốc; CNN đảm nhiệm temporal modeling |

Nguồn code: [hiệu chỉnh điểm](../../../Finetune-VadCLIP/VadCLIP/src/model_temporal_score.py), [thay classifier](../../../Finetune-VadCLIP/VadCLIP/src/model_cnn_vadclip.py), [thay LGT](../../../Finetune-VadCLIP/VadCLIP/src/model_cnn_replace_lgt.py).

Không nên gộp ba implementation thành một kiến trúc duy nhất. Với yêu cầu giữ LGT và chỉ bổ trợ dự đoán gốc, nhánh hiệu chỉnh điểm là cấu trúc gần nhất. Bản thay classifier cũng giữ LGT nhưng thay đổi đường chấm điểm mạnh hơn; bản thay LGT vượt ra ngoài yêu cầu giữ LGT.

## 2. Cách CNN học đặc trưng và chấm điểm

Luồng mặc định của `CLIPVADCNN`:

```text
CLIP visual features [B,T,512]
    -> LGT gốc [B,T,512]
    -> Linear 512→128 -> LayerNorm -> GELU
    -> Temporal block 1
    -> Temporal block 2
    -> Linear 128→1
    -> logits C [B,T,1]
```

Mỗi temporal block gồm hai Conv1D cùng kernel, GELU sau mỗi convolution, cộng residual nếu bật rồi LayerNorm. Stride bằng 1, giữ số vị trí thời gian. Code còn cho phép thay projection width, số channel và bật/tắt residual.

CNN áp dụng cùng bộ lọc tại mọi vị trí và mọi video. Việc học được một mẫu hữu ích có thể làm bộ lọc phản hồi ở những đoạn khác có đặc trưng tương tự. Đây là cơ chế dùng chung trọng số của CNN; code không lưu từng đoạn tham chiếu để tìm lại và không có bộ prototype/cosine trong đường CNN tạo score.

Với hai block, mỗi block có hai convolution stride 1, dilation 1, receptive field riêng của CNN là `1 + 4*(kernel_size-1)` vị trí. Kernel 3 tương ứng 9 vị trí; kernel 5 tương ứng 17 vị trí. Nếu giữ LGT, mỗi feature đầu vào CNN vốn đã có thông tin thời gian từ LGT, nên đây không phải giới hạn ngữ cảnh của toàn mô hình. Kernel 1 chỉ tắt tương tác thời gian mới trong CNN, không tắt LGT.

Hai cách tính score:

- **`scoring_head`:** `Linear(hidden_width, 1)` học cách kết hợp toàn bộ channel của feature cuối.
- **`kernel_response`:** lấy giá trị lớn nhất theo channel của response convolution cuối, trước residual/LayerNorm cuối, rồi nhân scale dương và cộng bias học được. Đây là max theo channel tại từng thời điểm, khác với max theo thời gian để tạo video score.

Nguồn: `TemporalConvBlock`, `TemporalCNNClassifier` và `CLIPVADCNN.forward` trong [model_cnn_vadclip.py](../../../Finetune-VadCLIP/VadCLIP/src/model_cnn_vadclip.py).

## 3. Image-only: train có hỗ trợ, evaluator chưa bỏ text

CNN tạo C hoàn toàn từ feature thị giác. Khi bật alignment, C mới còn điều kiện hóa Visual Prompt, rồi A tiếp tục so khớp feature ảnh với feature text đã điều chỉnh. Vì vậy không thể gọi toàn bộ cấu hình mặc định là chỉ dùng ảnh.

Trong trainer CNN:

```python
use_alignment = bool(args.lambda_alignment or args.lambda_text)
```

Đặt cả `--lambda-alignment 0 --lambda-text 0` làm `compute_alignment=False`; forward trả `None, logits1, None`. Lúc đó loss chỉ dùng logit C và nhãn cấp video. `Normal/Abnormal` là nhãn huấn luyện, không phải text embedding được đưa vào CNN. Tuy nhiên constructor kế thừa vẫn tải CLIP pretrained và tạo các module text không được sử dụng trong lượt forward này.

**Điểm cần sửa nếu mục tiêu là train/test hoàn toàn không tính text:** hai evaluator CNN vẫn gọi forward mặc định, không truyền `compute_alignment=False` theo cấu hình no-aux. Do đó chúng vẫn tính A, AUC2/AP2 và mAP từ nhánh không được huấn luyện alignment. Cờ `alignment_trained=False` chỉ hạn chế việc chọn `best_branch`; không chặn những phép tính trên.

- `ucf_evaluate_cnn_vadclip.py`: đọc cờ ở dòng 90, gọi model ở dòng 120 và tính mAP ở dòng 188.
- `ucf_evaluate_cnn_replace_lgt.py`: đọc cờ ở dòng 102, gọi model ở dòng 132 và tính mAP ở dòng 200.

Trong no-aux, AUC1/AP1 vẫn là metric có ý nghĩa cho classifier. AUC2/AP2/mAP alignment không phải bằng chứng hiệu quả của mô hình thuần ảnh. Tài liệu kết quả của repo cũng đã loại những số này khỏi bảng no-aux.

Nguồn: [trainer](../../../Finetune-VadCLIP/VadCLIP/src/ucf_train_cnn_vadclip.py), [evaluator](../../../Finetune-VadCLIP/VadCLIP/src/ucf_evaluate_cnn_vadclip.py), [tài liệu kết quả](../../../Finetune-VadCLIP/docs/VadCLIP_Temporal_CNN_Training_Results.md).

## 4. Loss và pooling thay đổi so với bản gốc

Trainer CNN lấy trung bình Top-K **logit**, với `K=max(1, ceil(T_valid/16))`, hoặc lấy max logit theo thời gian. Sau đó dùng `BCEWithLogitsLoss` với nhãn video.

Trong khi đó `CLAS2` gốc lấy sigmoid trước, chọn `floor(T_valid/16)+1` điểm cao nhất, trung bình xác suất rồi tính BCE. Với `T_valid=256`, K của CNN là 16, K gốc là 17. Nói chung `sigmoid(mean(logit))` khác `mean(sigmoid(logit))`.

Đây là thiết kế được ghi rõ trong repo, không phải lỗi gọi loss. Nhưng nó có nghĩa là kết quả CNN không chỉ phản ánh việc thay một lớp MLP bằng convolution: classifier, cách pooling và objective C đều thay đổi. Cần control cùng loss/pooling nếu muốn đo riêng đóng góp của convolution.

Loss mặc định:

```text
L = BCEWithLogits(video_C, video_label)
    + lambda_alignment * alignment_MIL
    + lambda_text * text_regularization
```

Text regularization tự chứa hệ số 0.1. Pooling A vẫn dùng `floor(T/16)+1` như gốc. Khi đánh giá frame, evaluator dùng raw sigmoid C và `1-softmax(A)[Normal]`, repeat 16; Top-K/Max video pooling không được áp dụng lên AUC1.

Nguồn: [common dataset/loss](../../../Finetune-VadCLIP/VadCLIP/src/ucf_cnn_common.py), [CLAS2 trong trainer gốc](../../../Finetune-VadCLIP/VadCLIP/src/ucf_train.py).

## 5. Kết quả thực sự có trong snapshot

Các giá trị dưới đây được đọc trực tiếp từ `Result/cnn_vadclip_v1/*/metrics.json`, đơn vị %. Đây là artifact của tác giả repo, không phải kết quả mình chạy lại.

| Run | AUC1 | AUC2 | mAP |
|---|---:|---:|---:|
| Baseline tự train, đánh giá lại | 87.7181 | 86.5196 | 7.5674 |
| k1 head Top-K | 86.2631 | 86.1041 | 6.9116 |
| k3 head Top-K | 85.3785 | 84.6274 | 7.0882 |
| k5 head Top-K | 86.9425 | 85.9300 | 7.0503 |
| k7 head Top-K | 85.3911 | 85.2567 | 7.1368 |
| k9 head Top-K | 86.4550 | 85.7865 | 8.3621 |
| k3 kernel-response Top-K | 85.4256 | 85.9577 | 9.1078 |
| k5 kernel-response Top-K | 86.7490 | 86.1736 | 7.9348 |
| k3 head Max | 85.3654 | 84.5134 | 6.4267 |
| k3 head Max no-aux | 85.6566 | Không đánh giá | Không đánh giá |

Kết luận giới hạn trong bảng:

- AUC1 cao nhất của các run CNN là 86.9425%, thấp hơn baseline khoảng 0.7755 điểm phần trăm.
- mAP cao nhất là 9.1078%, tăng khoảng 1.5403 điểm so với baseline; cùng checkpoint đó AUC1 giảm khoảng 2.2925 điểm. mAP được tạo từ A, không phải metric localization trực tiếp của C.
- No-aux cho thấy cấu hình thuần loss ảnh đã được thử; AUC1 85.6566% chưa vượt baseline. Không suy ra mọi cấu hình CNN thuần ảnh đều sẽ kém.
- Không ghép AUC1 của một run với mAP của run khác thành một kết quả chung.

Tài liệu và notebook khai báo seed 234, 10 epoch, LR 1e-5, báo checkpoint epoch 10 cho lượt CNN v1. Các JSON metric không lưu seed hoặc đầy đủ config; không tìm thấy config/history tương ứng dưới `Result/cnn_vadclip_v1` để xác nhận độc lập toàn bộ provenance. Đây chưa phải bằng chứng nhiều seed hoặc cải thiện ổn định.

Nguồn tiêu biểu: [baseline](../../../Finetune-VadCLIP/Result/cnn_vadclip_v1/baseline_self_trained/metrics.json), [k5 head](../../../Finetune-VadCLIP/Result/cnn_vadclip_v1/k5_head_topk/metrics.json), [k3 kernel](../../../Finetune-VadCLIP/Result/cnn_vadclip_v1/k3_kernel_topk/metrics.json), [no-aux](../../../Finetune-VadCLIP/Result/cnn_vadclip_v1/k3_head_max_no_aux/metrics.json).

Không tìm thấy metric đã lưu cho các notebook thay LGT, projection 256, 64 channel hay tắt residual trong snapshot đã đọc; cả năm notebook CNN có số cell lưu output bằng 0. Điều này không chứng minh tác giả chưa từng chạy chúng, nhưng không đủ dữ liệu để đánh giá kết quả.

## 6. Các điểm kiểm chứng và giới hạn cần lưu ý

### Padding giữa hai convolution

Hai lớp convolution trong mỗi block chạy liên tiếp; mask chỉ áp dụng sau block. Vì vậy response tại vùng padding sau convolution thứ nhất có thể được convolution thứ hai đưa ngược vào vị trí hợp lệ sát biên.

Mình kiểm tra riêng `TemporalCNNClassifier`, seed 234, 8 chiều đầu vào/projection/channel, cùng 5 feature hợp lệ. Một đầu vào dài 5; đầu vào còn lại dài 8 với 3 vị trí đệm 0 và vẫn khai báo valid length bằng 5:

| Kernel | Max chênh lệch tuyệt đối giữa các logit hợp lệ |
|---:|---:|
| 1 | 0 |
| 3 | 0.01578420400619507 |
| 5 | 0.020079970359802246 |

Đây là khác biệt theo lượng padding trong fixture CNN, không phải số đo chênh lệch AUC. Pipeline hiện tại thường dùng tensor dài 256 nên chưa thể quy tác động cụ thể lên kết quả UCF-Crime. Nếu muốn block bất biến với việc thêm padding, cần mask cả feature trung gian giữa các convolution. Test hiện có chỉ kiểm tra thay nội dung vùng pad trong tensor có cùng chiều dài; chưa bắt trường hợp trên.

### Chọn checkpoint và khả năng tái lập

- Trainer `ucf_train_cnn_vadclip.py` lưu state dict từng epoch và model cuối, không chứa optimizer/scheduler/RNG để resume tương đương hoàn toàn.
- Trainer thay LGT có early stopping mặc định patience 5, sử dụng `--test-list` và `--gt-path` để chọn best. Đây là chọn theo test, không phải validation độc lập; khác với báo cáo epoch 10 của CNN v1.
- State dict không tự mô tả toàn bộ kiến trúc. Nên luôn đi cùng config, đặc biệt với residual on/off vì một số cấu hình có cùng tên/shape tham số và vẫn có thể load strict dù forward khác.
- `data_seed` mặc định là `None` trong trainer giữ LGT. Cùng seed mô hình nhưng khác kiến trúc có thể làm thứ tự shuffle khác do dùng chung RNG. Notebook 64 channel đã truyền `--data-seed 234`; không nên suy rộng rằng mọi run cũ đều dùng tùy chọn đó.

### Kiểm thử local đã thực hiện

Đã chạy hai suite có sẵn `test_cnn_vadclip` và `test_cnn_replace_lgt`: tổng 12 case, 11 qua, 1 full-model CUDA smoke bị skip. Chỉ dùng shim `model.CLIPVAD = torch.nn.Module` lúc import để kiểm tra các block CNN, pooling và loss độc lập với CLIP runtime; không khởi tạo hoặc kiểm tra toàn bộ LGT/CLIP pretrained. Không sửa test hay code của repo tham khảo.

## 7. Đối chiếu với yêu cầu ban đầu

Nếu mục tiêu là CNN học từ image feature rồi bổ trợ dự đoán gốc, nên tham khảo `TemporalScoreCorrection` trước: đầu vào là feature thị giác `F+MLP2(F)`, một Conv1D k3 học đặc trưng, Conv1D k1 tạo delta, rồi giới hạn delta bằng `0.5*tanh`. Head delta khởi tạo bằng 0; A vẫn nhận điểm C gốc ở Visual Prompt. Không có prototype và không có cosine trong nhánh phụ này.

Tuy nhiên, artifact bật/tắt delta trên cùng checkpoint cho thấy tác động trực tiếp rất nhỏ:

| Chế độ | AUC1 delta-on | AUC1 delta-off | Chênh lệch điểm phần trăm |
|---|---:|---:|---:|
| feature sequence | 87.1660 | 87.1717 | -0.0056 |
| feature difference | 87.4012 | 87.3914 | +0.0098 |

AUC2 và mAP giữ nguyên khi bật/tắt delta, phù hợp đường A dùng base C. Đây là ablation suy luận trên cùng weights, không đo đầy đủ tác dụng gián tiếp của nhánh trong lúc train.

Nguồn: [sequence delta on/off](../../../Finetune-VadCLIP/Result/temporal_delta_ablation/feature_sequence/metrics_delta_on_off.json), [difference delta on/off](../../../Finetune-VadCLIP/Result/temporal_delta_ablation/feature_difference/metrics_delta_on_off.json).

Cấu trúc này phù hợp để đối chiếu với ý tưởng đang bàn, nhưng các artifact hiện có chưa chứng minh tăng AUC. Nếu muốn kiểm tra CNN thuần ảnh, cần giữ rõ phạm vi: chỉ tắt phần tính text của nhánh bổ sung, hay tắt A/text trong cả train và inference; sau đó dùng control cùng loss, pooling và policy chọn checkpoint.
