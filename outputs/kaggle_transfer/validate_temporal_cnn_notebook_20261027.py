import argparse
import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path
import re
import shlex
import sys
import tempfile
import types

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader
from IPython.core.inputtransformer2 import TransformerManager

workspace = Path('D:/VAD-CLIP')
path = workspace / 'temporal-2-branch.ipynb'
doc = json.loads(path.read_text(encoding='utf-8'))
backup = workspace / 'VadCLIP/outputs/kaggle_transfer/notebook_backups/temporal-2-branch.original-20261027-292090f1.ipynb'
original = json.loads(backup.read_text(encoding='utf-8'))
assert hashlib.sha256(backup.read_bytes()).hexdigest() == '292090f1dcd25abc78b3e15f7bfceffc995fa67ff26e9011c932847173e305f8'
assert len(doc['cells']) == 21
assert doc['metadata']['kaggle']['dataSources'] == original['metadata']['kaggle']['dataSources']
assert doc['metadata']['kaggle']['isGpuEnabled'] is True
assert 'papermill' not in doc['metadata']
ids = [c['id'] for c in doc['cells']]
assert len(ids) == len(set(ids))
transformer = TransformerManager()
code = []
for index, cell in enumerate(doc['cells']):
    assert re.fullmatch(r'[A-Za-z0-9_-]{1,64}', cell['id'])
    if cell['cell_type'] == 'code':
        assert cell['outputs'] == [] and cell['execution_count'] is None
        source = ''.join(cell['source'])
        tree = ast.parse(transformer.transform_cell(source), filename=f'cell_{index}')
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                assert not any(isinstance(child, ast.Constant) and child.value == 'sm_60'
                               for child in ast.walk(node))
        code.append(source)
all_code = '\n'.join(code)
assert 'shutil.rmtree' not in all_code
assert 'experiments/topk_variants/train_ucf.py' not in all_code
assert 'option_path.write_text' not in all_code
assert 'compute_alignment=False' in all_code


def cell_source(needle):
    hits = [source for source in code if needle in source]
    assert len(hits) == 1, (needle, len(hits))
    return hits[0]


train_source = cell_source('!cd')
lines = train_source[train_source.index('!cd'):].splitlines()
shell_lines = []
for line in lines:
    shell_lines.append(line)
    if not line.rstrip().endswith('\\'):
        break
shell = ' '.join(line.rstrip().removesuffix('\\') for line in shell_lines)
shell = shell.format_map({
    'REPO_ROOT': '/kaggle/working/Finetune-VadCLIP/VadCLIP',
    'FEATURE_ROOT': '/kaggle/input/datasets/beosngu/ucf-crime-vadclip-features',
    'KERNEL_SIZE': 3, 'SEED': 234, 'BATCH_SIZE': 64, 'MAX_EPOCH': 10,
    'CHECKPOINT_DIR': '/kaggle/working/outputs/test/checkpoints',
    'MODEL_PATH': '/kaggle/working/outputs/test/model_final.pth',
    'TRAIN_RESULTS': '/kaggle/working/outputs/test/train',
})
tokens = shlex.split(shell[1:])
script = 'src/ucf_train_cnn_vadclip.py'
repo = workspace / 'Finetune-VadCLIP/VadCLIP'
module = ast.parse((repo / script).read_text(encoding='utf-8'))
build = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == 'build_parser')
namespace = {'argparse': argparse}
exec(compile(ast.Module(body=[build], type_ignores=[]), script, 'exec'), namespace)
args = namespace['build_parser']().parse_args(tokens[tokens.index(script) + 1:])
assert args.lambda_alignment == args.lambda_text == 0
assert args.train_list == '/kaggle/working/ucf_CLIP_rgb_kaggle.csv'
assert args.data_seed == args.seed == 234

sys.path.insert(0, str(repo / 'src'))
from ucf_cnn_common import UCFCNNFeatureDataset
from utils.tools import get_batch_mask

torch.set_num_threads(1)
with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    feature_root = root / 'features'
    paths = {}
    values = {
        'train_normal': [-1., -0.5, -0.2, 0.2, 0.7],
        'train_abuse': [0.5] * 12,
        'test_normal': [-0.8, 0.4, -0.7, 0.2, 1.0],
        'test_abuse': [1., 0.5, -0.8, 1.2, 0.3, -0.5, 2., -1., 0.5],
        'test_arrest': [-0.4, 1., 2., -2., 0., 1., 0.5, -0.2],
    }
    locations = {
        'train_normal': 'Training_Normal_Videos_Anomaly/Normal_Videos_001_x264__5.npy',
        'test_normal': 'Testing_Normal_Videos_Anomaly/Normal_Videos_001_x264__5.npy',
        'train_abuse': 'Abuse/Abuse001_x264__0.npy',
        'test_abuse': 'Abuse/Abuse028_x264__5.npy',
        'test_arrest': 'Arrest/Arrest003_x264__5.npy',
    }
    for key, relative in locations.items():
        target = feature_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        array = np.zeros((len(values[key]), 512), dtype='float32')
        array[:, 0] = values[key]
        np.save(target, array)
        paths[key] = target
    train_rows = [{'path': '/home/old/' + locations[key], 'label': label}
                  for key, label in [('train_normal', 'Normal'), ('train_abuse', 'Abuse')]]
    test_rows = [{'path': '/home/old/' + locations[key], 'label': label}
                 for key, label in [('test_normal', 'Normal'), ('test_abuse', 'Abuse'), ('test_arrest', 'Arrest')]]
    train_source_path, test_source_path = root / 'source_train.csv', root / 'source_test.csv'
    pd.DataFrame(train_rows).to_csv(train_source_path, index=False)
    pd.DataFrame(test_rows).to_csv(test_source_path, index=False)
    gt = np.repeat([0] * 5 + [0, 1, 1, 1, 0, 0, 1, 0, 1] + [0, 1, 1, 0, 0, 1, 0, 0], 16)
    np.save(root / 'gt_ucf.npy', gt)
    environment = {
        'all_features': list(paths.values()), 'TRAIN_SOURCE': train_source_path,
        'TEST_SOURCE': test_source_path, 'TRAIN_OUTPUT': root / 'train.csv',
        'TEST_OUTPUT': root / 'test.csv', 'EXPECTED_TRAIN_ROWS': 2,
        'EXPECTED_TEST_ROWS': 3, 'GT_ROOT': root,
    }
    with contextlib.redirect_stdout(io.StringIO()):
        exec(cell_source('def rebuild_csv'), environment)
        exec(cell_source('old_train_paths ='), environment)
        exec(cell_source('VALID_LABELS ='), environment)
        exec(cell_source('wrong_normal_test ='), environment)
        exec(cell_source('train_sample_path ='), environment)
        exec(cell_source('def validate_frame_gt'), environment)
    assert environment['train_df']['path'].tolist() == [str(paths['train_normal']), str(paths['train_abuse'])]
    assert environment['test_df']['path'].tolist() == [str(paths['test_normal']), str(paths['test_abuse']), str(paths['test_arrest'])]

    bad_csv = root / 'ambiguous_source.csv'
    pd.DataFrame([{'path': '/old/Normal_Videos_001_x264__5.npy', 'label': 'Normal'}]).to_csv(bad_csv, index=False)
    try:
        environment['rebuild_csv'](bad_csv, root / 'must_not_exist.csv')
        raise AssertionError('Ambiguous features were accepted')
    except ValueError:
        pass
    assert not (root / 'must_not_exist.csv').exists()
    np.save(root / 'bad_gt.npy', np.array([0, 1]))
    try:
        environment['validate_frame_gt'](environment['test_df'], root / 'bad_gt.npy')
        raise AssertionError('Misaligned GT was accepted')
    except ValueError:
        pass

    evaluation = ast.parse(cell_source('def evaluate_classifier_only'))
    function = next(node for node in evaluation.body
                    if isinstance(node, ast.FunctionDef) and node.name == 'evaluate_classifier_only')
    eval_environment = dict(torch=torch, np=np, roc_auc_score=roc_auc_score,
                            average_precision_score=average_precision_score, get_batch_mask=get_batch_mask)
    exec(compile(ast.Module(body=[function], type_ignores=[]), 'image_only_eval', 'exec'), eval_environment)
    shim = types.ModuleType('model')
    shim.CLIPVAD = nn.Module
    sys.modules['model'] = shim
    from model_cnn_vadclip import CLIPVADCNN

    class Score(nn.Module):
        def forward(self, features, lengths):
            return features[..., :1]

    model = CLIPVADCNN.__new__(CLIPVADCNN)
    nn.Module.__init__(model)
    model.encode_video = lambda visual, padding_mask, lengths: visual
    model.cnn_classifier = Score()

    def forbid_text(*unused):
        raise AssertionError('Text encoder was called')

    model.encode_textprompt = forbid_text
    dataset = UCFCNNFeatureDataset(feature_root, environment['TEST_OUTPUT'], 8)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    metrics, scores = eval_environment['evaluate_classifier_only'](model, loader, gt, 'cpu', 8)
    raw = torch.tensor(values['test_normal'] + values['test_abuse'] + values['test_arrest']).sigmoid().numpy()
    expected = np.repeat(raw, 16)
    np.testing.assert_allclose(scores, expected, rtol=1e-7, atol=1e-7)
    assert metrics['AUC1'] == roc_auc_score(gt, expected)
    assert metrics['AP1'] == average_precision_score(gt, expected)
    assert metrics['alignment_evaluated'] is False and metrics['videos'] == 3

summary = {
    'notebook': str(path), 'cells': len(doc['cells']), 'code_cells_compiled': len(code),
    'checks': ['IPython syntax', 'unchanged Kaggle dataset', 'cleared outputs', 'CLI parser',
               'Normal train/test path disambiguation', 'CSV order and video_id',
               'reject ambiguous feature paths', 'reject mismatched GT',
               'actual classifier forward skips text', 'repeat16 AUC/AP on CPU fixtures'],
    'fixture_metrics': metrics, 'gpu_training_executed': False, 'backup': str(backup),
}
output = workspace / 'VadCLIP/outputs/kaggle_transfer/temporal_cnn_notebook_validation_20261027.json'
output.write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2))
