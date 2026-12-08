# PCA ở C, giữ cấu hình Temporal-A tham chiếu

Ngày triển khai: 12/10/2026. Đây là thay đổi code cho thí nghiệm mới, chưa có
kết quả UCF-Crime của cấu hình này. Không gán điểm của các log S/SP cũ cho nó.

## 1. Cấu hình mới

| Nhánh | Phương pháp |
|---|---|
| C | Hard Top-K gốc + PCA trên feature đầu vào classifier C |
| A | Conv1D trung bình kernel 3 + segment liên tiếp + TV A = 0,05 |
| Khởi động | A segment/TV từ epoch 1; PCA mặc định từ epoch 3 |
| Snippet ranking | Tắt trong cấu hình chính; không còn là điều kiện để bật PCA ở C |
| Đánh giá | Score C/A gốc; không thêm PCA score hoặc smoothing inference |

A là cấu hình R trong báo cáo 09/10: `segment_a_conv3_smooth_a.txt` đạt
AUC1 đỉnh 88,1147% ở run lịch sử. Đây là mốc một run, không phải cam kết
cấu hình mới sẽ giữ nguyên điểm số đó.

## 2. PCA thực sự tác động ở đâu?

Trước đây `--pca-loss` lấy `h = encode_video(x)`, tức representation chung
của C và A. Chọn Top-K theo score C không làm gradient PCA tự trở thành
gradient riêng của C.

Trong model gốc, đầu vào classifier C đã là `h + mlp2(h)`. Cấu hình mới dùng
đúng representation này, không thêm layer, tham số hoặc đổi initialization:

```text
                            ┌─ h + mlp2(h) ─ classifier ─ logits1 ─ C MIL loss
x ─ encode_video ─ h ───────┤
                            └─ A forward ─ logits2 ─ Conv1D k3 ─ segment ─ A MIL loss
                                              └─ raw 1-P(Normal) ─ 0,05 × TV A

h ─ detach ─ mask padding ─ h_detached + mlp2(h_detached) ─ PCA loss
```

PCA gradient chỉ đi tới `mlp2`. Nó không truyền trực tiếp tới temporal/graph
encoder chung, `mlp1`, text prompt hoặc classifier tuyến tính C. Classifier C
vẫn học từ C MIL loss; PCA điều chỉnh feature mà classifier này sử dụng.
Những loss chính C/A vẫn giữ gradient qua encoder như trước.

**A không bị đóng băng và cũng không độc lập hoàn toàn với C.** Visual prompt
của A trong VadCLIP dùng `logits1` của C; khi PCA làm thay đổi `mlp2`, score C
và visual prompt A có thể thay đổi gián tiếp. Phương pháp pooling và loss của A
được giữ nguyên, không hứa rằng AUC2 hoặc mọi trọng số A sẽ giữ nguyên.

Padding được mask trước `mlp2` trong đường PCA, tránh NaN ở vùng không hợp lệ
làm nhiễm gradient weight của C. Đường forward bình thường giữ nguyên.

## 3. Calibration và loss

PCA fit trên `normalize(h + mlp2(h))` của Normal **train**, với đúng nguồn
feature mà loss sử dụng. Mặc định lấy 128 video, tối đa 32 snippet hợp lệ/video,
fit seed 0, rank 64; fit ở đầu epoch 3. Mean/basis cố định, không whitening,
không fit từ anomaly/test, không refit sau best-model reload. RNG và chế độ
train/eval được khôi phục sau calibration.

Với `z = normalize(h_detached + mlp2(h_detached))`:

```math
e_C(z) = ||(z - mu_C) - U_C U_C^T (z - mu_C)||_2^2
L_normal,C = mean_Normal_video mean_valid_snippet e_C(z)
L_residual,C = mean_positive_negative_pair mean_i_in_TopK(score_C)
               [0.1 + max_valid_j e_C(z_negative,j) - e_C(z_positive,i)]_+
L_PCA,C = L_normal,C + L_residual,C
L_total = L_C + L_A_segment_conv3 + L_text + 0.05 L_TV,A + 0.01 L_PCA,C
```

Top-K positive vẫn chọn theo score C đã detach; không chọn theo residual.
PCA được chạy độc lập, không có `0.1 × L_snippet` trong cấu hình chính này.

## 4. Cờ, log và checkpoint

- `--c-pca-loss`: cấu hình mới, có thể chạy khi snippet ranking tắt.
- `--pca-loss --snippet-ranking-loss`: giữ nguyên thí nghiệm shared-feature
  SP cũ để đối chiếu các log lịch sử. Không bật hai cờ PCA đồng thời.
- Cấu hình mới bắt buộc giữ A segment từ epoch 1, kernel 3, TV A từ epoch 1,
  trọng số 0,05; nếu thiếu hoặc đổi các cờ này, validation từ chối.
- Config checkpoint mới có `version=2`, `pca_feature_source=c_classifier_input`,
  `pca_gradient_scope=mlp2_only`. Config/basis của SP cũ không được resume vào
  C-PCA. Checkpoint SP cũ vẫn tương thích với các cờ cũ.
- Log chính ghi `snippet_active=False pca_active=True` từ epoch 3, cùng
  `pca_normal`, `pca_residual`, `loss_pca`, `weighted_pca`, tỷ lệ vi phạm,
  nguồn feature và gradient scope. Không báo snippet loss khi nó tắt.
- Basis chỉ cần trong checkpoint training; file model cuối vẫn dùng evaluator
  và định dạng state_dict như trước.

## 5. Ánh xạ code và kiểm chứng

| File | Thay đổi |
|---|---|
| `src/model.py` | `encode_c_features`; trả C feature đã chặn gradient trunk khi được yêu cầu |
| `experiments/topk_variants/snippet_pca_loss.py` | PCA độc lập, calibration đúng nguồn C, validation/log/checkpoint riêng |
| `experiments/topk_variants/options.py` | Cờ `--c-pca-loss` |
| `experiments/topk_variants/train_ucf.py` | Chọn feature trả về theo chế độ PCA, giữ nguyên loss A/evaluator |
| `experiments/topk_variants/tests/test_snippet_pca_loss.py` | Kiểm tra gradient, padding, warmup, calibration, CLI và resume |

Các kiểm tra quan trọng: PCA-only cập nhật `mlp2` nhưng không cập nhật encoder,
`mlp1`, classifier hoặc text prompt; A loss vẫn truyền gradient bình thường;
hai epoch warmup của R và C-PCA khớp state_dict chính xác trong fixture;
calibration dùng C feature, checkpoint giữ basis qua resume, SP cũ được giữ.
Các fixture không tải CLIP/UCF-Crime và không đo AUC thực.

Lệnh chạy R và C-PCA ghép seed nằm trong
[LENH_KAGGLE_PCA_C_TEMPORAL_A_2026-10-12.md](LENH_KAGGLE_PCA_C_TEMPORAL_A_2026-10-12.md).

## 6. Kết quả kiểm tra local

Ngày 12/10/2026: toàn bộ suite Top-K **87 tests pass** với Python 3.13,
PyTorch 2.8.0+cpu; `git diff --check` pass. Hai mẫu lệnh R/CP được kiểm tra
với ba seed, tổng 6 cấu hình và 18 đường dẫn output khác nhau. Các thí nghiệm
cũ R/S/SP vẫn đi qua suite, gồm calibration và checkpoint/resume.

Các test trainer dùng model/dataset/evaluator giả để kiểm tra logic và gradient,
không tải CLIP hay UCF-Crime. Chưa chạy GPU hoặc đo AUC cấu hình CP. Lệnh
entry point `train_ucf.py --help` trong Python local hiện bị chặn bởi dependency
upstream `ftfy` chưa cài; kiểm tra parser và fixture không thay thế việc chạy
training trong môi trường Kaggle đã thiết lập đủ dependencies.
