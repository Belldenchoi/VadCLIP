"""Export one fixed CNN feature vector per video, without training any model."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--list', required=True, dest='csv_path')
    p.add_argument('--split', choices=('train', 'test'), required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--crop-index', type=int, default=5)
    p.add_argument('--batch-size', type=int, default=64)
    return p


def select_video_views(rows, crop_index=5):
    from experiments.cnn_l1_branch.evaluate_selection import video_id
    if crop_index < 0:
        raise ValueError('crop-index must be nonnegative')
    groups = {}
    for row in rows:
        groups.setdefault(video_id(row), []).append(row)
    selected = []
    for identity, views in groups.items():
        if len({row['label'] for row in views}) != 1:
            raise ValueError(f'Conflicting labels for video {identity}')
        matches = []
        for row in views:
            stem = Path(row['path'].replace('\\', '/')).stem
            suffix = re.search(r'__(\d+)$', stem)
            if suffix and int(suffix[1]) == crop_index:
                matches.append(row)
            elif not suffix and len(views) == 1:
                matches.append(row)
        if len(matches) != 1:
            raise ValueError(f'Expected exactly one crop {crop_index} for {identity}, found {len(matches)}')
        selected.append(matches[0])
    if not selected:
        raise ValueError('No video views selected')
    return selected


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def extract_features(model, rows, visual_length, device, batch_size=64, report=print):
    import numpy as np
    import torch
    from experiments.cnn_l1_branch import bootstrap
    from experiments.cnn_l1_branch.evaluate_selection import video_id
    from utils.tools import process_feat
    if batch_size < 1 or visual_length < 1 or not rows:
        raise ValueError('Positive lengths and nonempty video rows are required')
    vectors = []
    modes = {module: module.training for module in model.modules()}
    model.eval()
    try:
        with torch.inference_mode():
            for start in range(0, len(rows), batch_size):
                batch, lengths = [], []
                for row in rows[start:start + batch_size]:
                    raw = np.load(row['path'], allow_pickle=False)
                    if (raw.ndim != 2 or raw.shape[0] < 1
                            or raw.shape[1] != model.cnn_branch.input_width or not np.isfinite(raw).all()):
                        raise ValueError(f'Invalid CNN input feature: {row["path"]}')
                    features, length = process_feat(raw, visual_length)
                    batch.append(features)
                    lengths.append(length)
                x = torch.as_tensor(np.stack(batch), dtype=torch.float32, device=device)
                lengths = torch.tensor(lengths, device=device)
                shared = model.encode_video(x, None, lengths)
                output = model.cnn_branch(shared, lengths)
                vectors.append(output['pooled'].float().cpu().numpy())
                report(f'Exported {min(start + batch_size, len(rows))}/{len(rows)} video vectors', flush=True)
    finally:
        for module, mode in modes.items():
            module.training = mode
    weight = model.cnn_branch.fc.weight.detach().float().cpu().numpy()
    bias = model.cnn_branch.fc.bias.detach().float().cpu().numpy()
    return {'features': np.concatenate(vectors),
            'labels': np.array([int(row['label'] != 'Normal') for row in rows], dtype=np.int64),
            'video_ids': np.array([video_id(row) for row in rows]),
            'paths': np.array([row['path'] for row in rows]),
            'delta': weight[1] - weight[0], 'delta_bias': float(bias[1] - bias[0])}


def main():
    cli = build_parser().parse_args()
    if cli.batch_size < 1 or cli.crop_index < 0:
        raise ValueError('batch-size must be positive; crop-index must be nonnegative')
    output = Path(cli.output)
    if output.suffix != '.npz':
        raise ValueError('Feature output must have the .npz extension')
    if output.exists():
        raise FileExistsError(f'Use a new feature output: {output}')
    from experiments.cnn_l1_branch import bootstrap
    from experiments.cnn_l1_branch.engine import load_checkpoint
    from experiments.cnn_l1_branch.evaluate_selection import read_rows
    from experiments.cnn_l1_branch.runtime import build_model
    import numpy as np
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Original VadCLIP LGT requires CUDA; select a Kaggle GPU runtime')
    rows = select_video_views(read_rows(cli.csv_path), cli.crop_index)
    saved = load_checkpoint(cli.checkpoint)
    if saved['config'].get('cnn_mode') != 'multiscale':
        raise ValueError('Checkpoint has no multiscale CNN branch')
    model = build_model(saved['config'], 'cuda')
    model.load_state_dict(saved['model_state_dict'], strict=True)
    result = extract_features(model, rows, saved['config']['visual_length'], 'cuda', cli.batch_size)
    metadata = {'format_version': 1, 'split': cli.split, 'sample_unit': 'one_view_per_video',
        'feature_source': 'cnn_per_channel_temporal_max_before_fc',
        'checkpoint': str(Path(cli.checkpoint).resolve()), 'checkpoint_sha256': sha256_file(cli.checkpoint),
        'checkpoint_kind': saved['kind'], 'checkpoint_epoch': saved['epoch'],
        'training_reference': saved['config'].get('reference', 'unknown'),
        'cnn_temporal_objective': saved.get('cnn_branch_config', {}).get('temporal_objective', {'enabled': False}),
        'preprocessing': 'training_process_feat', 'visual_length': saved['config']['visual_length'],
        'crop_index': cli.crop_index, 'csv_path': str(Path(cli.csv_path).resolve()),
        'csv_sha256': sha256_file(cli.csv_path), 'model_mode': 'eval', 'weights_updated': False}
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **result, metadata=json.dumps(metadata))
    print(json.dumps(metadata, indent=2), flush=True)
    print(f'Saved {result["features"].shape} video features to {output}', flush=True)


if __name__ == '__main__':
    main()
