# Nhánh representation phụ và mean-shifted contrastive

Trạng thái: thiết kế triển khai ngày 26/10/2026; chưa có kết quả training GPU.

## Phạm vi

Thêm thí nghiệm riêng `experiments/msc_branch/`, dùng lại kiến trúc CNN memory.
Sau LGT, feature h [B,T,512] đi qua MLP riêng 512 → 256 → 128 (GELU),
rồi L2 normalize thành z. Nhánh này chỉ dùng khi train. Gradient loss phụ đi
qua MLP về LGT, không detach h. Chỉ số Top-K được detach.

C vẫn là classifier → sigmoid → Top-K mean → **BCE (`CLAS2`)**.
A vẫn là visual–text logits → Top-K mean từng lớp → **cross-entropy (`CLASM`)**.
Không thay các loss này bằng contrastive. CNN memory và Visual Prompt giữ
đường tính hiện tại. Chỉ thêm tùy chọn trả feature chung trong wrapper
`cnn_memory_model.py`; không sửa `src/` hoặc đường mặc định của trainer cũ.

| Mode | Kiến trúc | Loss mới |
|---|---|---|
| none | Có MLP phụ, không dùng nó để tính score | 0 |
| standard | Cùng MLP | Contrastive có giám sát yếu trên z |
| mean_shifted | Cùng MLP | Cùng contrastive trên normalize(z − c) |

Khởi tạo MLP trong ngữ cảnh giữ RNG. Cả ba mode bắt đầu cùng backbone,
CNN memory và thứ tự loader với cùng seed. Không đổi batch sampling để tăng
số cặp positive; log số anchor không có partner cùng lớp.

## Chọn snippet và tạo cặp

Chọn K=min(T, floor(T/16)+1) snippet theo sigmoid score C hiện tại (sau residual
CNN nếu có), chỉ xét chiều dài hợp lệ. Đây là selector cho loss phụ, không đổi
selector BCE/CE. Gradient contrastive không đi qua score C hoặc chỉ số Top-K.

Anchor: snippet được chọn từ video abnormal. Positive: snippet được chọn từ
**video nguồn khác**, cùng nhãn sự kiện cấp video. Negative: snippet được chọn
từ video Normal. Abnormal khác lớp và mọi crop cùng video nguồn bị loại khỏi
mẫu positive; abnormal khác lớp không tự bị coi là negative.

CSV có thể thêm `video_id`; nếu không có thì dùng label + tên file bỏ hậu tố
crop `__0`, `__1`, ... Ví dụ `Abuse001_x264__0.npy` và `__7.npy` cùng nguồn.
Không suy ra hai crop là hai sự kiện độc lập. Với bộ tên file khác, cần cung
cấp `video_id` đúng. Nếu không có partner cùng lớp hoặc không có Normal key,
anchor được bỏ qua; batch không có anchor hợp lệ trả loss 0 có gradient 0.

## Công thức có cân bằng video nguồn

Mỗi key j có trọng số w_j=1/(số snippet được chọn còn hợp lệ của nguồn video
chứa j trong batch). Như vậy tổng trọng số key của mỗi nguồn bằng 1, kể cả
khi batch có nhiều crop cùng nguồn hoặc K khác nhau.

Với s_ij=q_i·q_j/tau, P(i) là positive, N là Normal keys:

```math
ell_i = log sum_{j in P(i) union N} w_j exp(s_ij)
        - sum_{p in P(i)} w_p s_ip / sum_{p in P(i)} w_p.
```

Lấy trung bình ell_i trong từng nguồn abnormal có anchor hợp lệ rồi trung
bình các nguồn đó. Dùng logsumexp FP32. Khi mỗi video có một snippet và chỉ
một positive, công thức là InfoNCE quen thuộc. Ví dụ positive similarity=1,
negative similarity=0, tau=1: loss=log(1+exp(-1))≈0,313262.

Đây là **biến thể supervised contrastive kết hợp Top-K và dịch tâm**,
không phải tái hiện nguyên trạng MSC gốc. Paper gốc dùng hai augmentation của
cùng mẫu Normal làm positive; ở đây dùng nhãn sự kiện yếu giữa video.

## Tâm Normal và lịch kích hoạt

Đầu epoch 3, chụp representation của tối đa 128 **video nguồn Normal train**,
chọn bằng RNG riêng seed 0. Mỗi nguồn dùng crop đầu tiên trong CSV; lấy tối
đa 32 vị trí hợp lệ cách đều sau process_feat. Tính trung bình z trong mỗi
video rồi trung bình các video để có c; không normalize c lần nữa.
Tâm cùng chiều 128 với z, không lấy tâm feature CLIP 512 chiều để trừ vào z.

Calibration ở eval/no_grad, khôi phục RNG và trạng thái từng module sau đó,
không lấy dữ liệu test. Tâm cố định, detach, nằm trong state dict checkpoint;
resume không fit lại. Chỉ mode mean_shifted cần calibration. Các mode dùng
cùng selector, temperature, trọng số và lịch bật loss.

Nếu ||z−c||<1e-6, bỏ snippet đó khỏi anchor/key và ghi số bị loại để tránh
chuẩn hóa khuếch đại nhiễu. Padding bị mask trước MLP và trước loss.
Ghi norm tâm, khoảng cách tới tâm và cosine positive/negative để chẩn đoán.

MLP mới khởi tạo ngẫu nhiên và chưa được loss phụ huấn luyện trong hai epoch
đầu; không mặc định thỏa giả thiết pretrained compact features của MSC gốc.
Phép dịch tâm không tự loại background. Mục tiêu thí nghiệm là đo tác dụng
thực tế so với standard trong cùng không gian, chưa khẳng định tăng AUC.

## Loss tổng và protocol

L = BCE_C + CE_A + L_text + 0.1 BCE_memory + lambda L_contrastive.
Giá trị thử ban đầu: lambda=0.01, tau=0.1, MLP LR=2e-4, bật từ epoch 3;
chưa tối ưu hyperparameter. LGT LR=2e-5, CNN memory LR=2e-4, scheduler 4/8,
gamma=0.1, 10 epoch, batch 64 mỗi loader, AMP tắt, workers=0.

Train liên tục và eval mỗi 10 update + cuối epoch theo trainer CNN memory;
chọn best bằng test AUC1 từ memory-start-epoch (mặc định 3) cho cả ba mode.
Đây là best-test, không phải validation độc lập; không so gain trực tiếp với
Temporal-A lịch sử có reload best model mỗi epoch. Không trộn Temporal-A/PCA/
ranking/tail shift trong bộ thử đầu này. Inference dùng C/A raw scores,
không chạy MLP mới hoặc dùng khoảng cách tới tâm làm score phụ.

Chạy none/standard/mean_shifted cho seed 234, 3407, 2026: 9 run tuần tự,
mỗi run thư mục riêng. Báo AUC1/AUC2/AP/mAP tại cùng checkpoint, delta ghép
seed, mean/sample std, số anchor hợp lệ và số anchor bị bỏ qua. Loss giảm
không chứng minh AUC tăng hoặc giảm biến động seed.

## Nguồn và ánh xạ

- [Paper MSC, AAAI 2023](https://ojs.aaai.org/index.php/AAAI/article/view/25309/25081).
- [Code tác giả](https://github.com/talreiss/Mean-Shifted-Anomaly-Detection/blob/main/main.py): tâm cố định, trừ tâm rồi contrastive; angular-center là tùy chọn riêng, chưa thêm vào đây.
- `experiments/msc_branch/representation.py`: MLP, center buffers, contrastive và calibration.
- `experiments/msc_branch/msc_model.py`: wrapper C/A/CNN + nhánh representation.
- `experiments/msc_branch/train.py`, `config.py`, `checkpoint.py`: train/log/resume riêng.
- `experiments/msc_branch/evaluate.py`: đọc đúng checkpoint thí nghiệm mới.
- `experiments/msc_branch/data.py`: video nguồn cho cặp và calibration.
- `LENH_KAGGLE_NHANH_MSC_2026-10-26.md`: các lệnh độc lập.

## Kiểm chứng local

- **14 kiểm thử mới đã qua** với Python 3.12 / PyTorch 2.9.0+cpu: ví dụ số học,
  trọng số theo video nguồn, loại cặp cùng crop/source, bỏ abnormal khác lớp,
  padding/NaN, zero-loss khi thiếu partner/negative, vector sát tâm,
  gradient tới LGT và không qua selector C, calibration train-only giữ RNG,
  khởi tạo giữ backbone/RNG, CLI và 9 cấu hình lệnh ghép seed.
- **17 kiểm thử CNN memory cũ đã qua** sau khi thêm tùy chọn trả feature chung.
- Fixture train thực thi cả ba mode với detector nhỏ, dữ liệu giả và MIL
  BCE/CE gốc. Mode none cho cùng trọng số từng bit và cùng `metrics.jsonl`
  với trainer CNN trước đó. Mean-shifted resume từ last.pt cho cùng trọng số
  từng bit và best metrics như train liên tục; tâm chỉ fit một lần.
- Forward mô hình thật dùng CLIP giả và DistanceAdj ma trận đơn vị trong
  fixture xác nhận C/A output giữ nguyên khi thêm nhánh. Loss contrastive
  có gradient tới `linear` của LGT và MLP mới; classifier/prototype không có
  gradient trực tiếp từ riêng loss này. Inference không gọi MLP mới.
- Chưa tải CLIP pretrained hoặc train/evaluate UCF-Crime thật ở local;
  fixture dùng mAP giả và không cung cấp AUC nghiên cứu. Chưa xác minh VRAM,
  thời gian chạy T4, mức tăng AUC hoặc độ ổn định qua seed.

```bash
python -B -m unittest discover -s experiments/msc_branch/tests -v
python -B -m unittest discover -s experiments/cnn_memory/tests -v
```
