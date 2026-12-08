# Phân tích log GRF mới và sửa loại feature đầu vào — 02/11/2026

Đã đọc toàn bộ [logs/train.txt](../../logs/train.txt), đối chiếu code đang chạy,
hai log CNN trước và repo tác giả. Run mới giảm chất lượng, nhưng đã chạy
`post_lgt` trên bộ feature CLIP tải sẵn: **LGT bị bỏ qua**. Đây chưa phải run
GRF bổ sung vào VadCLIP với LGT được giữ nguyên.

## Kết quả tại checkpoint chọn bằng test AUC1

Mỗi hàng dùng các metric của cùng một checkpoint. Đơn vị đều là %.

| Run | AUC1 (C) | AP1 (C) | AUC2 (A) | AP2 (A) | mAP | Epoch / update |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| CNN memory cũ | 87,5759 | 33,6538 | 86,3172 | 29,1967 | 6,5643 | 7 / 870 |
| CNN joint MSE cũ | 87,4284 | 32,0581 | 85,4930 | 26,2342 | 7,1199 | 3 / 300 |
| GRF mới, `post_lgt` | 85,1513 | 26,2451 | 83,9197 | 24,4081 | 5,0854 | 8 / 995 |

So với CNN memory, GRF trong run này giảm AUC1 **2,4246 điểm %**, AP1 **7,4087
điểm %**, AUC2 **2,3975 điểm %**. Đây là so sánh kết quả các run đã có, không
phải phép tách riêng tác dụng của GRF: đầu vào, LGT trainable, nhánh nhận CNN
và các loss phụ khác nhau. Cả ba đều chọn best theo **test AUC1**, không phải
validation độc lập. Không ghép các đỉnh metric khác thời điểm vào cùng một hàng.

Nguồn: `training_complete best_test_metrics` ở dòng 1667 của `train.txt`,
dòng 551 của `cnn_memory.txt`, dòng 1615 của `joint_mse_cnn.txt`.

## Diễn biến và tình trạng run mới

- Log tải về mới nhất: `logs/train.txt`, 114.788 byte, 1.667 dòng.
- Seed 234; Tesla T4; 10 epoch; 125 update/epoch; tổng 1.250 update;
  130 lần evaluate; không resume. Đã có `training_complete`, không thấy
  Traceback, NaN/Inf hoặc OOM trong nội dung log.
- 8.000 mẫu Normal, 8.100 mẫu Abnormal, 290 mẫu test; GT 1.109.888 frame.
  Count/shape không chứng minh được loại feature hoặc danh tính từng file.
- Timestamp nội bộ: 04:17:10–06:39:02 ngày 02/11/2026, không ghi timezone.
- Best AUC1: epoch 8, batch 120, update 995. Cuối epoch 10: AUC1 85,1443%,
  AUC2 83,9099%, mAP khoảng 5,08%.
- AUC2 đỉnh độc lập: 84,8224%, epoch 4/batch 30. mAP đỉnh độc lập: 7,48%,
  epoch 3/batch 30. Chúng không phải metric của `best.pt` chọn bằng AUC1.

| Cuối epoch | AUC1 (%) | AUC2 (%) | mAP (%) |
| ---: | ---: | ---: | ---: |
| 1 | 80,0372 | 81,9033 | 4,47 |
| 2 | 82,9671 | 84,1930 | 7,02 |
| 3 | 84,4148 | 84,1673 | 6,99 |
| 4 | 85,0541 | 84,3776 | 5,15 |
| 8 | 85,1474 | 83,9226 | 5,03 |
| 10 | 85,1443 | 83,9099 | 5,08 |

Loss train trung bình giảm từ 2,3790 xuống 1,1544. Sau epoch 4, AUC1 gần
như chững; train thêm đến epoch 10 không phục hồi mức của các run cũ. mAP
giảm trong khi loss tiếp tục giảm: tối ưu loss mức video không bảo đảm định
vị thời gian tốt hơn. Các số này không đủ xác định một mình GRF gây overfit.

## Lỗi loại đầu vào đã xác định

Người dùng làm rõ ở lượt này: feature được tải theo repo GitHub của tác giả,
không phải đầu ra LGT tự xuất bằng một checkpoint riêng. Notebook local cũng
trỏ `FEATURE_ROOT` tới `ucf-crime-vadclip-features` và tạo hai CSV Kaggle cũ.
Notebook là bằng chứng về setup được lưu, không phải bản chụp filesystem Kaggle
của run mới; kết luận về nguồn feature dựa thêm vào xác nhận của người dùng.

[README repo gốc](https://github.com/nwpu-zxr/VadCLIP#setup) công bố bộ dữ liệu
feature **CLIP** và model thành các mục riêng. Trong
[model.py gốc](https://github.com/nwpu-zxr/VadCLIP/blob/main/src/model.py),
`forward()` gọi `encode_video()` trước C/A; hàm đó chứa temporal Transformer,
graph convolution và Linear của LGT. Do đó feature đã trích bằng CLIP vẫn cần LGT.

Log mới ghi rõ:

```text
input_features=post_lgt lgt_applied=False
cached_lgt_features=True online_lgt=False lgt_trainable=False
```

Với bộ feature tải sẵn, đường chạy thực tế là:

```text
CLIP .npy -> CNN/GRF + C và A, bỏ LGT
```

Đường chạy đúng để giữ kiến trúc đã chốt là:

```text
CLIP .npy -> LGT gốc trainable -> H -> A gốc
                                  -> CNN/GRF -> H_enhanced -> C gốc
```

Cấu hình `post_lgt` được đưa ra trước đây dựa trên cách hiểu sai rằng dữ liệu
đã được tự xuất sau LGT. Mã có chạy đúng nhánh cấu hình đó, nhưng cấu hình
không phù hợp bộ dữ liệu hiện tại. Kiểm tra CPU trước đây xác nhận wiring,
gradient và resume; không xác nhận nguồn feature thực trên Kaggle hoặc AUC.

## Sửa và lần chạy tiếp theo

Đã đổi mặc định parser/model/trainer về `clip`, cập nhật lệnh E0/E2 và thêm
log `online_lgt=True lgt_trainable=True`. Giữ nguyên một CNN k3/128, projection,
gate, cách giữ A gốc, các loss gốc và evaluator. `src/`, notebook, log giữ nguyên.
Không thêm lại prototype hoặc MSE.

Chạy mới bằng [cell Kaggle đã sửa](LENH_KAGGLE_CNN_GRF_2026-11-02.md), dùng
output riêng có tên `cnn_grf_clip_..._r3`. Không đổi input rồi resume checkpoint
`post_lgt`: đó là một cấu hình thí nghiệm khác. Evaluate vẫn đọc cấu hình cũ
đã lưu trong checkpoint để tái hiện đúng run.

Chạy E0 (`--aux-branch none`) và E2 (`--aux-branch c`) với cùng feature CLIP,
LGT online, seed, batch, LR, evaluator và checkpoint policy. Hiện chưa có
GPU/AUC của hai run `clip` đó; không cam kết việc sửa input sẽ đạt hoặc vượt
baseline. Nếu E2 vẫn thấp hơn E0 thì mới có đối chứng trực tiếp để đánh giá GRF.
