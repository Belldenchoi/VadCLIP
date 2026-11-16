"""Fixed-checkpoint CNN video classification on every training feature view."""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--train-list', help='Override the training CSV stored in the checkpoint')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--output-path', help='Default: <checkpoint_stem>.cnn_train_metrics.json')
    return p


def classification_metrics(confusion, ce_sum):
    """Rows=true, columns=predicted; class order Normal, Abnormal."""
    tn, fp = confusion[0]
    fn, tp = confusion[1]
    total = tn + fp + fn + tp
    if total == 0:
        raise ValueError('No training views were evaluated')
    ratio = lambda numerator, denominator: 100 * numerator / denominator if denominator else None
    normal_accuracy = ratio(tn, tn + fp)
    abnormal_accuracy = ratio(tp, fn + tp)
    return {
        'split': 'train', 'prediction_source': 'cnn_video_logits', 'sample_unit': 'feature_view',
        'model_mode': 'eval', 'preprocessing': 'training_process_feat', 'drop_last': False,
        'views': total, 'correct': tn + tp, 'accuracy_percent': ratio(tn + tp, total),
        'normal_views': tn + fp, 'abnormal_views': fn + tp,
        'normal_accuracy_percent': normal_accuracy, 'abnormal_accuracy_percent': abnormal_accuracy,
        'balanced_accuracy_percent': (normal_accuracy + abnormal_accuracy) / 2
            if normal_accuracy is not None and abnormal_accuracy is not None else None,
        'abnormal_precision_percent': ratio(tp, tp + fp),
        'abnormal_recall_percent': abnormal_accuracy,
        'abnormal_f1_percent': ratio(2 * tp, 2 * tp + fp + fn),
        'confusion_labels': ['Normal', 'Abnormal'], 'confusion_rows': 'true',
        'confusion_columns': 'predicted', 'confusion_matrix': confusion,
        'video_ce_mean': ce_sum / total,
    }


def evaluate_training_cnn(model, loader, device):
    import torch
    from torch.nn import functional as F
    if not hasattr(model, 'cnn_branch'):
        raise ValueError('Checkpoint/model has no CNN classifier')
    if loader.drop_last:
        raise ValueError('Training evaluation must use drop_last=False')
    modes = {module: module.training for module in model.modules()}
    confusion = [[0, 0], [0, 0]]
    ce_sum = 0.
    seen = 0
    model.eval()
    try:
        with torch.inference_mode():
            for features, labels, lengths in loader:
                features, lengths = features.to(device), lengths.to(device)
                if (lengths <= 0).any():
                    raise ValueError('Training views must have at least one valid feature position')
                # The same LGT + CNN path as training, with no C/A/text forward.
                shared = model.encode_video(features, None, lengths)
                logits = model.cnn_branch(shared, lengths)['video_logits'].float()
                if logits.shape != (len(labels), 2) or not torch.isfinite(logits).all():
                    raise ValueError('CNN must produce finite Normal/Abnormal video logits')
                targets = torch.tensor([int(label != 'Normal') for label in labels], device=device)
                predictions = logits.argmax(-1)
                counts = torch.bincount(targets * 2 + predictions, minlength=4).reshape(2, 2).cpu().tolist()
                for row in range(2):
                    for column in range(2):
                        confusion[row][column] += counts[row][column]
                ce_sum += float(F.cross_entropy(logits, targets, reduction='sum'))
                seen += len(labels)
        if seen != len(loader.dataset):
            raise ValueError(f'Evaluated {seen} views but training dataset contains {len(loader.dataset)}')
        return classification_metrics(confusion, ce_sum)
    finally:
        for module, training in modes.items():
            module.training = training


def main():
    cli = build_parser().parse_args()
    if cli.batch_size < 1 or cli.num_workers < 0:
        raise ValueError('batch-size must be positive; num-workers must be nonnegative')
    from experiments.cnn_l1_branch import bootstrap
    from experiments.cnn_l1_branch.config import LABEL_MAP
    from experiments.cnn_l1_branch.engine import load_checkpoint
    from experiments.cnn_l1_branch.runtime import build_model
    import torch
    from torch.utils.data import ConcatDataset, DataLoader
    from utils.dataset import UCFDataset
    if not torch.cuda.is_available():
        raise RuntimeError('Original VadCLIP LGT requires CUDA; select a Kaggle GPU runtime')
    saved = load_checkpoint(cli.checkpoint)
    if saved['config'].get('cnn_mode') != 'multiscale':
        raise ValueError('This checkpoint was trained without the CNN branch')
    train_list = Path(cli.train_list or saved['config']['train_list'])
    if not train_list.is_file():
        raise FileNotFoundError(train_list)
    output = Path(cli.output_path) if cli.output_path else Path(cli.checkpoint).with_suffix('.cnn_train_metrics.json')
    if output.resolve() in (Path(cli.checkpoint).resolve(), train_list.resolve()):
        raise ValueError('Metrics output must differ from the checkpoint and training CSV')
    datasets = [UCFDataset(saved['config']['visual_length'], str(train_list), False, LABEL_MAP, value)
                for value in (True, False)]
    loader = DataLoader(ConcatDataset(datasets), batch_size=cli.batch_size, shuffle=False,
                        drop_last=False, num_workers=cli.num_workers)
    print(f'Fixed CNN checkpoint: {cli.checkpoint} | kind={saved["kind"]} | epoch={saved["epoch"]} '
          f'| training_reference={saved["config"].get("reference", "unknown")}', flush=True)
    print(f'Training feature views: {len(datasets[0])} Normal + {len(datasets[1])} Abnormal; no dropped batch', flush=True)
    model = build_model(saved['config'], 'cuda')
    model.load_state_dict(saved['model_state_dict'], strict=True)
    metrics = evaluate_training_cnn(model, loader, 'cuda')
    metrics.update(checkpoint=str(Path(cli.checkpoint).resolve()), checkpoint_kind=saved['kind'],
                   checkpoint_epoch=saved['epoch'], train_list=str(train_list.resolve()),
                   training_reference=saved['config'].get('reference', 'unknown'),
                   cnn_temporal_objective=saved.get('cnn_branch_config', {}).get('temporal_objective', {'enabled': False}))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(metrics, indent=2, allow_nan=False), flush=True)
    print(f'CNN train accuracy: {metrics["accuracy_percent"]:.4f}% '
          f'({metrics["correct"]}/{metrics["views"]} views)', flush=True)
    print('Confusion matrix: rows=true, columns=predicted; order=[Normal, Abnormal]', flush=True)
    print('Metrics:', output, flush=True)


if __name__ == '__main__':
    main()
