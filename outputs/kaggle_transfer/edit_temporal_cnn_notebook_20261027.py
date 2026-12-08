import copy
import hashlib
import json
from pathlib import Path
import shutil
import textwrap


workspace = Path('D:/VAD-CLIP')
notebook_path = workspace / 'temporal-2-branch.ipynb'
original_bytes = notebook_path.read_bytes()
original_hash = hashlib.sha256(original_bytes).hexdigest()
backup_path = workspace / 'VadCLIP/outputs/kaggle_transfer/notebook_backups' / (
    f'temporal-2-branch.original-20261027-{original_hash[:8]}.ipynb'
)
backup_path.parent.mkdir(parents=True, exist_ok=True)
if backup_path.exists():
    if backup_path.read_bytes() != original_bytes:
        raise RuntimeError('Notebook backup path has different contents')
else:
    shutil.copy2(notebook_path, backup_path)

doc = json.loads(original_bytes.decode('utf-8'))
cells = copy.deepcopy(doc['cells'])
assert len(cells) == 18, 'Expected the downloaded 18-cell notebook'


def source(text):
    return textwrap.dedent(text).strip('\n').splitlines(keepends=True)


def set_cell(index, text, kind='code'):
    cells[index]['cell_type'] = kind
    cells[index]['source'] = source(text)


set_cell(1, '''
import subprocess
import sys

print('Notebook Python:', sys.executable)
print('Python version:', sys.version)

# Dung dung Python cua kernel; khong go torch truoc khi cai ban thay the.
# check=True dung cell ngay neu pip loi, thay vi tiep tuc toi import torch.
subprocess.run(
    [sys.executable, '-m', 'pip', 'install', '--no-cache-dir',
     'torch==2.5.1', 'torchvision==0.20.1', 'torchaudio==2.5.1',
     '--index-url', 'https://download.pytorch.org/whl/cu118'],
    check=True,
)
subprocess.run(
    [sys.executable, '-c',
     'import torch, torchvision; print("Installed torch:", torch.__version__); '
     'print("Installed torchvision:", torchvision.__version__)'],
    check=True,
)
print('If torch was already imported before this install, restart the kernel before continuing.')
''')

set_cell(2, '''
import torch

print('Torch:', torch.__version__)
print('Torch CUDA:', torch.version.cuda)
assert torch.cuda.is_available(), 'Bật GPU trong Settings của Kaggle rồi chạy lại.'
print('GPU:', torch.cuda.get_device_name(0))
print('Capability:', torch.cuda.get_device_capability(0))
print('Supported architectures:', torch.cuda.get_arch_list())

# Kiểm tra GPU thực tế; không buộc notebook phải dùng riêng P100/sm_60.
x = torch.randn(100, 100, device='cuda')
y = x @ x
torch.cuda.synchronize()
print('CUDA test:', y.shape, y.device)
''')

set_cell(3, '''
import subprocess
import sys

subprocess.run(
    [sys.executable, '-m', 'pip', 'install', '-q',
     'ftfy', 'regex', 'tqdm', 'pandas', 'scipy', 'scikit-learn', 'einops'],
    check=True,
)

# CLIP trong repo dùng import pkg_resources.packaging cũ.
compat = subprocess.run(
    [sys.executable, '-c', 'from pkg_resources import packaging'],
    capture_output=True, text=True,
)
if compat.returncode:
    subprocess.run(
        [sys.executable, '-m', 'pip', 'install', '-q', 'setuptools==69.5.1'],
        check=True,
    )
''')

set_cell(4, '''
BASE_REPO_URL = 'https://github.com/Belldenchoi/VadCLIP.git'
BASE_REPO_DIR = '/kaggle/working/VadCLIP'
GITHUB_REPO_URL = 'https://github.com/VanLinh2801/Finetune-VadCLIP.git'
REPO_DIR = '/kaggle/working/Finetune-VadCLIP'
''')

set_cell(5, '''
from pathlib import Path
import subprocess

def ensure_repo(url, directory):
    directory = Path(directory)
    if not directory.exists():
        subprocess.run(['git', 'clone', url, str(directory)], check=True)
    elif not (directory / '.git').is_dir():
        raise RuntimeError(f'Thư mục tồn tại nhưng không phải Git repo: {directory}')
    actual = subprocess.check_output(
        ['git', '-C', str(directory), 'remote', 'get-url', 'origin'], text=True
    ).strip()
    if actual.rstrip('/').removesuffix('.git') != url.rstrip('/').removesuffix('.git'):
        raise RuntimeError(f'Repo không đúng nguồn: {directory}: {actual}')
    commit = subprocess.check_output(
        ['git', '-C', str(directory), 'rev-parse', 'HEAD'], text=True
    ).strip()
    print('Repo:', directory, 'commit:', commit)
    return commit

# Repo cũ chỉ cung cấp list CSV và GT. Giữ nguyên code/output đã có.
BASE_COMMIT = ensure_repo(BASE_REPO_URL, BASE_REPO_DIR)
''')

set_cell(6, '''
# Repo mới cung cấp CNN. Không xóa hoặc clone đè repo cũ.
FINETUNE_COMMIT = ensure_repo(GITHUB_REPO_URL, REPO_DIR)
REPO_ROOT = Path(REPO_DIR) / 'VadCLIP'
assert (REPO_ROOT / 'src/ucf_train_cnn_vadclip.py').is_file(), REPO_ROOT
subprocess.run(
    [sys.executable, str(REPO_ROOT / 'src/ucf_train_cnn_vadclip.py'), '--help'],
    check=True,
)
''')

set_cell(7, '''
### Cấu hình thí nghiệm

`Image feature → LGT → projection 128 → 2 block CNN → classifier C`.
CNN **thay classifier C**, giữ LGT. Không dùng prototype hoặc cosine trong nhánh CNN.
Train đặt cả hai loss alignment/text bằng 0; test gọi `compute_alignment=False`.
Chỉ báo AUC1/AP1, không báo AUC2/mAP từ nhánh text chưa được train.
Các cell không chỉnh sửa file trong `src/`.
''', 'markdown')

set_cell(8, '''
from pathlib import Path

BASE_ROOT = Path(BASE_REPO_DIR)
REPO_ROOT = Path(REPO_DIR) / 'VadCLIP'
FEATURE_ROOT = Path('/kaggle/input/datasets/beosngu/ucf-crime-vadclip-features')
TRAIN_SOURCE = BASE_ROOT / 'list/ucf_CLIP_rgb.csv'
TEST_SOURCE = BASE_ROOT / 'list/ucf_CLIP_rgbtest.csv'
GT_ROOT = BASE_ROOT / 'list'
TRAIN_OUTPUT = Path('/kaggle/working/ucf_CLIP_rgb_kaggle.csv')
TEST_OUTPUT = Path('/kaggle/working/ucf_CLIP_rgbtest_kaggle.csv')

SEED = 234
KERNEL_SIZE = 3
BATCH_SIZE = 64
MAX_EPOCH = 10
EXPECTED_TRAIN_ROWS = 16100
EXPECTED_TEST_ROWS = 290
RUN_NAME = f'finetune_cnn_k{KERNEL_SIZE}_imageonly_s{SEED}_20261027_r1'
FULL_OUT = Path('/kaggle/working/outputs') / RUN_NAME
CHECKPOINT_DIR = FULL_OUT / 'checkpoints'
MODEL_PATH = FULL_OUT / 'model_final.pth'
TRAIN_RESULTS = FULL_OUT / 'train'
EVALUATE_DIR = FULL_OUT / 'evaluate'

assert FEATURE_ROOT.is_dir(), FEATURE_ROOT
assert TRAIN_SOURCE.is_file(), TRAIN_SOURCE
assert TEST_SOURCE.is_file(), TEST_SOURCE
assert (GT_ROOT / 'gt_ucf.npy').is_file(), GT_ROOT
if MODEL_PATH.exists() or any(CHECKPOINT_DIR.glob('epoch_*.pth')):
    raise FileExistsError('Run đã có checkpoint. Đổi r1 thành r2 trong RUN_NAME để chạy mới.')
FULL_OUT.mkdir(parents=True, exist_ok=True)
print('CNN repo:', REPO_ROOT)
print('Feature:', FEATURE_ROOT)
print('Output:', FULL_OUT)
''')

rebuild = ''.join(cells[10]['source'])
old_write = '    df["path"] = new_paths\n    df.to_csv(output_csv, index=False)'
new_write = '''    if missing or ambiguous:
        raise ValueError(
            f'Không tạo CSV lỗi: missing={len(missing)}, ambiguous={len(ambiguous)}; '
            f'ví dụ missing={missing[:2]}, ambiguous={ambiguous[:1]}'
        )
    if 'label' not in df.columns:
        raise ValueError(f'CSV thiếu nhãn video: {source_csv}')
    df["path"] = new_paths
    df['video_id'] = df['path'].map(lambda p: Path(p).stem.rsplit('__', 1)[0])
    df.to_csv(output_csv, index=False)'''
assert old_write in rebuild
set_cell(10, rebuild.replace(old_write, new_write))

checks = ''.join(cells[11]['source'])
set_cell(11, checks.replace('len(train_df) == 16100', 'len(train_df) == EXPECTED_TRAIN_ROWS')
         .replace('len(test_df) == 290', 'len(test_df) == EXPECTED_TEST_ROWS'))

set_cell(12, '''
VALID_LABELS = {
    'Normal', 'Abuse', 'Arrest', 'Arson', 'Assault', 'Burglary', 'Explosion',
    'Fighting', 'RoadAccidents', 'Robbery', 'Shooting', 'Shoplifting', 'Stealing', 'Vandalism',
}
for name, frame in [('train', train_df), ('test', test_df)]:
    assert {'path', 'label', 'video_id'}.issubset(frame.columns), name
    assert not frame[['path', 'label', 'video_id']].isna().any().any(), name
    assert set(frame['label']).issubset(VALID_LABELS), name
    print(name, 'video sources:', frame['video_id'].nunique())
    print(frame['label'].value_counts().sort_index())
assert test_df['video_id'].is_unique, 'Test cần một feature view cho mỗi video.'
''')

sample_check = ''.join(cells[14]['source'])
set_cell(14, sample_check + '''

for name, feature in [('train', train_feature), ('test', test_feature)]:
    assert feature.ndim == 2 and feature.shape[1] == 512 and feature.shape[0] > 0, name
    assert np.isfinite(feature).all(), f'Feature có NaN/Inf: {name}'
''')

set_cell(15, '''
def validate_frame_gt(frame, gt_path):
    gt_path = Path(gt_path)
    if not gt_path.is_file():
        raise FileNotFoundError(gt_path)
    gt = np.load(gt_path).reshape(-1)
    expected_frames = sum(
        np.load(path, mmap_mode='r').shape[0] * 16 for path in frame['path']
    )
    if len(gt) != expected_frames:
        raise ValueError(f'GT có {len(gt)} frame, nhưng CSV/feature tạo {expected_frames} score frame.')
    if not np.array_equal(np.unique(gt), np.array([0, 1])):
        raise ValueError('GT phải chứa nhãn nhị phân 0 và 1 để tính AUC.')
    print('GT frames:', len(gt), 'test videos:', len(frame))
    return gt

frame_gt = validate_frame_gt(test_df, GT_ROOT / 'gt_ucf.npy')
''')

set_cell(16, '''
import json

manifest = {
    'experiment': 'finetune_cnn_classifier_image_only',
    'base_commit': BASE_COMMIT, 'finetune_commit': FINETUNE_COMMIT,
    'train_csv': str(TRAIN_OUTPUT), 'test_csv': str(TEST_OUTPUT),
    'train_rows': len(train_df), 'test_rows': len(test_df),
    'frame_gt': str(GT_ROOT / 'gt_ucf.npy'), 'frames': len(frame_gt),
    'seed': SEED, 'data_seed': SEED, 'kernel_size': KERNEL_SIZE,
    'batch_size_per_group': BATCH_SIZE, 'max_epoch': MAX_EPOCH,
    'lambda_alignment': 0.0, 'lambda_text': 0.0,
    'checkpoint_selection': 'final_epoch',
    'torch': torch.__version__, 'cuda': torch.version.cuda,
    'gpu': torch.cuda.get_device_name(0), 'output': str(FULL_OUT),
}
(FULL_OUT / 'notebook_manifest.json').write_text(
    json.dumps(manifest, indent=2), encoding='utf-8'
)
print(json.dumps(manifest, indent=2))
''')

set_cell(17, '''
if MODEL_PATH.exists() or any(CHECKPOINT_DIR.glob('epoch_*.pth')):
    raise FileExistsError('Đổi RUN_NAME để tránh ghi đè checkpoint của run đã có.')

!cd "{REPO_ROOT}" && \\
python -u src/ucf_train_cnn_vadclip.py \\
  --feature-root "{FEATURE_ROOT}" \\
  --train-list /kaggle/working/ucf_CLIP_rgb_kaggle.csv \\
  --kernel-size {KERNEL_SIZE} --score-mode scoring_head --aggregation topk \\
  --lambda-alignment 0 --lambda-text 0 \\
  --seed {SEED} --data-seed {SEED} --batch-size {BATCH_SIZE} --max-epoch {MAX_EPOCH} \\
  --epoch-checkpoint-dir "{CHECKPOINT_DIR}" \\
  --output-model-path "{MODEL_PATH}" \\
  --results-dir "{TRAIN_RESULTS}"

if not MODEL_PATH.is_file():
    raise RuntimeError('Train chưa hoàn tất; xem lỗi ở cell này trước khi chạy test.')
''')

evaluation = '''
import json
import sys
from types import SimpleNamespace
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(REPO_ROOT / 'src'))
from ucf_cnn_common import UCFCNNFeatureDataset
from ucf_evaluate_cnn_vadclip import load_model
from utils.tools import get_batch_mask

def evaluate_classifier_only(model, loader, gt, device, maxlen):
    model.eval()
    predictions = []
    with torch.no_grad():
        for chunks, _, original_lengths, video_ids, chunk_lengths in loader:
            original_length = int(original_lengths[0])
            visual = chunks.squeeze(0).to(device)
            lengths = chunk_lengths.squeeze(0).to(device)
            mask = get_batch_mask(lengths.cpu(), maxlen).to(device)
            text_features, logits_c, logits_a = model(
                visual, mask, None, lengths, compute_alignment=False
            )
            if text_features is not None or logits_a is not None:
                raise RuntimeError('Image-only evaluation không được trả output text/alignment.')
            scores = logits_c.reshape(-1)[:original_length].sigmoid().cpu().numpy()
            if len(scores) != original_length or not np.isfinite(scores).all():
                raise ValueError(f'Score không hợp lệ: {video_ids[0]}')
            predictions.append(np.repeat(scores, 16))
    if not predictions:
        raise ValueError('Test loader không có video.')
    frame_scores = np.concatenate(predictions)
    gt = np.asarray(gt).reshape(-1)
    if len(frame_scores) != len(gt):
        raise ValueError(f'Số score frame {len(frame_scores)} khác GT {len(gt)}.')
    auc = float(roc_auc_score(gt, frame_scores))
    ap = float(average_precision_score(gt, frame_scores))
    metrics = {
        'AUC1': auc, 'AP1': ap,
        'classifier_auc': 100 * auc, 'classifier_ap': 100 * ap,
        'classifier_percent_units': True,
        'alignment_evaluated': False, 'evaluation_mode': 'raw_classifier_repeat16',
        'videos': len(predictions), 'frames': len(gt),
    }
    return metrics, frame_scores

config_path = TRAIN_RESULTS / 'config.json'
config = json.loads(config_path.read_text(encoding='utf-8'))
if config['lambda_alignment'] != 0 or config['lambda_text'] != 0:
    raise ValueError('Cell này dành cho checkpoint được train với cả hai loss text/alignment bằng 0.')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if device.type != 'cuda':
    raise RuntimeError('LGT gốc yêu cầu GPU.')
args = SimpleNamespace(
    model_type='cnn', model_path=str(MODEL_PATH), visual_length=config['visual_length'],
    kernel_size=config['kernel_size'], score_mode=config['score_mode'],
    residual_mode=config['residual_mode'], projection_width=config['projection_width'],
    cnn_channels=config['cnn_channels'],
)
model = load_model(args, device)
test_dataset = UCFCNNFeatureDataset(FEATURE_ROOT, TEST_OUTPUT, args.visual_length)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)
metrics, frame_scores = evaluate_classifier_only(
    model, test_loader, frame_gt, device, args.visual_length
)
metrics.update(model_path=str(MODEL_PATH), seed=config['seed'], finetune_commit=FINETUNE_COMMIT)
EVALUATE_DIR.mkdir(parents=True, exist_ok=True)
(EVALUATE_DIR / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
np.save(EVALUATE_DIR / 'frame_scores.npy', frame_scores)
print(f"AUC1={metrics['AUC1']:.6f} AP1={metrics['AP1']:.6f}")
print(json.dumps(metrics, indent=2))
print('Saved:', EVALUATE_DIR)
'''

intro = {
    'cell_type': 'markdown', 'id': 'cnn-image-only-intro', 'metadata': {},
    'source': source('''
    # Kaggle: Finetune-VadCLIP + CNN, image feature only

    Đã chuyển từ Temporal-A sang bản **giữ LGT, CNN thay classifier C**.
    Giữ Kaggle Dataset và hai tên CSV cũ; không cần sửa `src/`.
    Bật GPU và Internet, chạy các cell từ trên xuống. Cài PyTorch 2.5.1/cu118 bằng đúng Python của kernel,
    không gỡ torch trước và dừng nếu pip lỗi. Nếu đã import torch trước khi đổi phiên bản, restart kernel.

    Train 10 epoch rồi test checkpoint cuối, không chọn best theo test.
    Train và test đều không tính nhánh text/alignment; constructor vẫn tải CLIP pretrained.
    Metric là AUC1/AP1 từ sigmoid C và repeat 16. Không có AUC2/mAP trong bản này.
    Chạy thử nhanh: đổi `MAX_EPOCH=1` và đặt tên run mới trước cell train.
    '''),
}
test_intro = {
    'cell_type': 'markdown', 'id': 'cnn-classifier-evaluation', 'metadata': {},
    'source': source('''
    ### Test checkpoint cuối — chỉ nhánh C

    Giữ công thức frame AUC/AP của evaluator gốc: sigmoid C, cắt padding,
    repeat 16 và giữ thứ tự CSV. Gọi `compute_alignment=False` để không chạy text.
    Dùng loader/model của repo mới; không chỉnh source và không báo metric alignment chưa được train.
    Kết quả lưu ở `evaluate/metrics.json` và `evaluate/frame_scores.npy` trong thư mục run.
    '''),
}
test_cell = {'cell_type': 'code', 'id': 'cnn-classifier-eval-code', 'metadata': {}, 'source': source(evaluation)}
doc['cells'] = [intro, *cells, test_intro, test_cell]
for cell in doc['cells']:
    cell['metadata'] = {
        key: value for key, value in cell.get('metadata', {}).items()
        if key not in {'papermill', 'execution', '_cell_guid', '_uuid'}
    }
    if cell['cell_type'] == 'code':
        cell['execution_count'] = None
        cell['outputs'] = []
    else:
        cell.pop('execution_count', None)
        cell.pop('outputs', None)
doc['metadata'].pop('papermill', None)
doc['metadata']['kaggle']['isGpuEnabled'] = True
doc['metadata']['kaggle']['isInternetEnabled'] = True
notebook_path.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
print(json.dumps({
    'notebook': str(notebook_path), 'backup': str(backup_path),
    'original_sha256': original_hash, 'cells': len(doc['cells']),
    'source_repositories_modified': False,
}, ensure_ascii=True))
