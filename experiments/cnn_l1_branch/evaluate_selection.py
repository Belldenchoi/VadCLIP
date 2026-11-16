"""Probe CNN channel selection and temporal evidence on unseen UCF videos."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--test-list', required=True)
    p.add_argument('--train-list', help='For the video-ID overlap audit; defaults to checkpoint CSV')
    p.add_argument('--gt-path', help='Frame GT in exactly the test CSV order; defaults to checkpoint GT')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--keep-channels', type=int, nargs='+', default=[32, 64, 128])
    p.add_argument('--random-repeats', type=int, default=20)
    p.add_argument('--seed', type=int, default=234)
    return p


def read_rows(path):
    from experiments.cnn_l1_branch.config import LABEL_MAP
    with Path(path).open(newline='', encoding='utf-8-sig') as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(not row.get('path') or row.get('label') not in LABEL_MAP for row in rows):
        raise ValueError('CSV must contain nonempty path and valid UCF label columns')
    return rows


def video_id(row):
    name = row['path'].replace('\\', '/').rsplit('/', 1)[-1]
    return re.sub(r'__\d+$', '', Path(name).stem)


def audit_split(train_rows, test_rows):
    train_ids = {video_id(row) for row in train_rows}
    test_ids = {video_id(row) for row in test_rows}
    overlap = sorted(train_ids & test_ids)
    if overlap:
        raise ValueError(f'Train/test share {len(overlap)} video IDs, e.g. {overlap[:5]}')
    if len(test_ids) != len(test_rows):
        raise ValueError('Use one feature view per test video so frame GT matches the CSV')
    return {'train_video_ids': len(train_ids), 'test_video_ids': len(test_ids),
            'overlapping_video_ids': 0, 'audit_method': 'basename_without_crop_suffix',
            'feature_content_duplicates_checked': False}


def binary_metrics(labels, margins):
    import numpy as np
    from sklearn.metrics import average_precision_score, roc_auc_score
    labels, margins = np.asarray(labels), np.asarray(margins, dtype=np.float64)
    if (labels.ndim != 1 or labels.shape != margins.shape or not labels.size
            or not np.isin(labels, [0, 1]).all() or not np.isfinite(margins).all()):
        raise ValueError('Expected equally sized binary labels and finite decision margins')
    predicted = margins > 0  # Two-class argmax breaks a tie toward Normal.
    recalls = [(predicted[labels == c] == c).mean() for c in (0, 1) if (labels == c).any()]
    both = len(recalls) == 2
    return {'accuracy_percent': float((predicted == labels).mean() * 100),
            'balanced_accuracy_percent': float(np.mean(recalls) * 100) if both else None,
            'roc_auc_percent': float(roc_auc_score(labels, margins) * 100) if both else None,
            'average_precision_percent': float(average_precision_score(labels, margins) * 100)
                if both else None,
            'ce_mean': float(np.mean(np.logaddexp(0, margins) - labels * margins))}


def channel_ablation(pooled, delta, bias, labels, keep_counts, repeats=20, seed=234):
    import numpy as np
    pooled, delta = np.asarray(pooled, dtype=np.float64), np.asarray(delta, dtype=np.float64)
    if pooled.ndim != 2 or pooled.shape[1:] != delta.shape or repeats < 1 or any(k < 1 for k in keep_counts):
        raise ValueError('Invalid pooled features, delta weights, channel counts, or repeat count')
    # This is the L1 target, not a ranking fitted using test labels or test accuracy.
    ranking = np.argsort(-np.abs(delta), kind='stable')
    contributions = np.ascontiguousarray(pooled * delta)
    full_margin = contributions.sum(1) + float(bias)

    def masked_margin(mask):
        # Zero channels before summation, preserving the full model's reduction order.
        return np.where(mask, contributions, 0.).sum(1) + float(bias)

    rng = np.random.default_rng(seed)
    results = []
    for count in sorted({min(k, len(delta)) for k in keep_counts} | {len(delta)}):
        chosen = np.zeros(len(delta), dtype=bool)
        chosen[ranking[:count]] = True
        # Sum the retained channels directly. Subtracting two rounded sums can
        # create tiny sample-dependent residuals; AUC ranks even those residuals.
        kept_margin = masked_margin(chosen)
        removed_margin = masked_margin(~chosen)
        random_keep, random_drop = [], []
        for _ in range(repeats):
            random_mask = np.zeros(len(delta), dtype=bool)
            random_mask[rng.choice(len(delta), count, replace=False)] = True
            random_keep.append(binary_metrics(labels, masked_margin(random_mask)))
            random_drop.append(binary_metrics(labels, masked_margin(~random_mask)))

        def summarize(values):
            summary = {}
            for key in values[0]:
                if values[0][key] is None:
                    continue
                samples = np.array([row[key] for row in values])
                # Preserve exact constants instead of printing roundoff as dispersion.
                constant = (samples == samples[0]).all()
                summary[key] = {'mean': float(samples[0] if constant else samples.mean()),
                                'std': 0. if constant else float(samples.std())}
            return summary

        results.append({'channels': count, 'keep_top_abs_delta': binary_metrics(labels, kept_margin),
                        'zero_top_abs_delta': binary_metrics(labels, removed_margin),
                        'keep_random': summarize(random_keep), 'zero_random': summarize(random_drop)})
    return {'ranking': 'abs(FC.weight[Abnormal] - FC.weight[Normal])',
            'intervention': 'zero pooled CNN channels, keep FC bias and all model weights fixed',
            'random_repeats': repeats, 'seed': seed,
            'full_cnn': binary_metrics(labels, full_margin), 'channel_counts': results}


def source_bins(original_steps, visual_length):
    """Inverse bins of the exact deterministic training process_feat operation."""
    import numpy as np
    if original_steps < 1 or visual_length < 1:
        raise ValueError('Feature lengths must be positive')
    if original_steps > visual_length:
        return np.linspace(0, original_steps, visual_length + 1, dtype=np.int32)
    return np.arange(original_steps + 1)


def expand_margins(margins, boundaries):
    import numpy as np
    if len(margins) != len(boundaries) - 1:
        raise ValueError('One CNN time score is required per source bin')
    return np.repeat(np.repeat(margins, np.diff(boundaries)), 16)


def timeline_metrics(labels, offsets, gt, margins):
    import numpy as np

    def ranking(truth, scores):
        metrics = binary_metrics(truth, scores)
        return {key: metrics[key] for key in ('roc_auc_percent', 'average_precision_percent')}

    abnormal = np.repeat(np.asarray(labels, dtype=bool), np.diff(offsets))
    per_video = []
    for index in np.flatnonzero(labels):
        start, end = offsets[index:index + 2]
        metrics = ranking(gt[start:end], margins[start:end])
        if metrics['roc_auc_percent'] is not None:
            per_video.append({**metrics, 'anomaly_prevalence_percent': float(gt[start:end].mean() * 100)})
    return {'all_test_frames': ranking(gt, margins),
            'abnormal_video_frames_only': ranking(gt[abnormal], margins[abnormal]) if abnormal.any() else None,
            'macro_within_abnormal_video': {
                'videos_with_both_frame_classes': len(per_video),
                **{key: float(np.mean([row[key] for row in per_video])) if per_video else None
                   for key in ('roc_auc_percent', 'average_precision_percent', 'anomaly_prevalence_percent')}},
            'anomaly_frame_prevalence_percent': float(gt.mean() * 100),
            'abnormal_video_anomaly_frame_prevalence_percent': float(gt[abnormal].mean() * 100)
                if abnormal.any() else None}


def video_duration_metrics(truth, margins, threshold=.5):
    import numpy as np
    truth, margins = np.asarray(truth), np.asarray(margins)
    if (truth.ndim != 1 or truth.shape != margins.shape or not len(truth)
            or not np.isin(truth, [0, 1]).all() or not np.isfinite(margins).all()
            or not 0 < threshold < 1):
        raise ValueError('Expected binary frame GT, finite margins, and a threshold in (0,1)')
    positive = margins > np.log(threshold / (1 - threshold))
    truth = truth.astype(bool)
    tp, fp = int((positive & truth).sum()), int((positive & ~truth).sum())
    gt_count, flagged = int(truth.sum()), int(positive.sum())
    normal_count = len(truth) - gt_count
    return {'predicted_fraction_percent': float(flagged / len(truth) * 100),
            'gt_fraction_percent': float(gt_count / len(truth) * 100),
            'predicted_to_gt_duration_ratio': float(flagged / gt_count) if gt_count else None,
            'outside_gt_fpr_percent': float(fp / normal_count * 100) if normal_count else None,
            'recall_percent': float(tp / gt_count * 100) if gt_count else None,
            'precision_percent': float(tp / flagged * 100) if flagged else 0.,
            'f1_percent': float(200 * tp / (gt_count + flagged)) if gt_count else None}


def temporal_duration_metrics(labels, offsets, gt, margins, thresholds=(.5, .9)):
    import numpy as np
    labels, offsets, gt, margins = map(np.asarray, (labels, offsets, gt, margins))
    if (labels.ndim != 1 or not len(labels) or not np.isin(labels, [0, 1]).all()
            or offsets.ndim != 1 or len(offsets) != len(labels) + 1 or offsets.dtype.kind not in ('i', 'u')
            or gt.ndim != 1 or gt.shape != margins.shape or offsets[0] != 0 or offsets[-1] != len(gt)
            or (offsets[1:] <= offsets[:-1]).any()):
        raise ValueError('Video labels, positive frame offsets, GT, and scores must align exactly')
    reports = []
    for threshold in thresholds:
        records = [video_duration_metrics(gt[start:end], margins[start:end], threshold)
                   for start, end in zip(offsets[:-1], offsets[1:])]
        abnormal = [row for row, label in zip(records, labels) if label == 1]
        normal = [row for row, label in zip(records, labels) if label == 0]

        def mean(rows, key):
            values = [row[key] for row in rows if row[key] is not None]
            return float(np.mean(values)) if values else None

        reports.append({'threshold': threshold, 'decision_rule': 'margin > log(threshold/(1-threshold))',
            'abnormal_video_macro': {key: mean(abnormal, key) for key in records[0]},
            'normal_video_mean_flagged_fraction_percent': mean(normal, 'predicted_fraction_percent')})
    return reports


def infer_selection(model, rows, gt, visual_length, device, report=print):
    import numpy as np
    import torch
    from experiments.cnn_l1_branch import bootstrap
    from utils.tools import process_feat
    if gt.ndim != 1 or not np.isin(gt, [0, 1]).all():
        raise ValueError('Frame GT must be a one-dimensional binary array')
    weight = model.cnn_branch.fc.weight.detach().float().cpu().numpy()
    bias = model.cnn_branch.fc.bias.detach().float().cpu().numpy()
    delta, delta_bias = weight[1] - weight[0], float(bias[1] - bias[0])
    pooled, labels, frame_margins, video_rows, evidence_rows, offsets = [], [], [], [], [], [0]
    modes = {module: module.training for module in model.modules()}
    model.eval()
    try:
        with torch.inference_mode():
            for index, row in enumerate(rows):
                raw = np.load(row['path'], allow_pickle=False)
                if raw.ndim != 2 or raw.shape[0] < 1 or raw.shape[1] != model.cnn_branch.input_width:
                    raise ValueError(f'Invalid feature shape: {row["path"]} {raw.shape}')
                boundaries = source_bins(raw.shape[0], visual_length)
                start, end = offsets[-1], offsets[-1] + raw.shape[0] * 16
                if end > len(gt):
                    raise ValueError('Test feature lengths exceed frame GT; check CSV/GT order and paths')
                local_gt = gt[start:end]
                label = int(row['label'] != 'Normal')
                if bool(local_gt.any()) != bool(label):
                    raise ValueError(f'Video label and frame GT disagree at CSV row {index}: {row["path"]}')
                features, valid = process_feat(raw, visual_length)
                tensor = torch.as_tensor(features, dtype=torch.float32, device=device).unsqueeze(0)
                lengths = torch.tensor([valid], device=device)
                shared = model.encode_video(tensor, None, lengths)
                result = model.cnn_branch(shared, lengths)
                z = result['pooled'][0].float().cpu().numpy()
                logits = result['video_logits'][0].float().cpu().numpy()
                per_position = result['frame_logits'][0, :valid].float().cpu().numpy()
                margin = float(logits[1] - logits[0])
                contributions = delta * z
                np.testing.assert_allclose(contributions.sum() + delta_bias, margin, rtol=1e-5, atol=1e-4)
                temporal = expand_margins(per_position[:, 1] - per_position[:, 0], boundaries)
                frame_margins.append(temporal)
                pooled.append(z)
                labels.append(label)
                offsets.append(end)
                video_rows.append({'video_id': video_id(row), 'path': row['path'], 'label': label,
                                   'cnn_margin': margin, 'prediction': int(margin > 0),
                                   'original_feature_steps': len(raw), 'cnn_input_steps': valid,
                                   'anomaly_frame_fraction': float(local_gt.mean())})
                duration = video_duration_metrics(local_gt, temporal)
                video_rows[-1].update(
                    predicted_anomaly_fraction_at_05=duration['predicted_fraction_percent'] / 100,
                    outside_gt_fpr_percent_at_05=duration['outside_gt_fpr_percent'],
                    anomaly_recall_percent_at_05=duration['recall_percent'],
                    predicted_to_gt_duration_ratio_at_05=duration['predicted_to_gt_duration_ratio'])
                peaks = result['argmax'][0].cpu().numpy()
                for channel in np.argsort(-np.abs(contributions), kind='stable')[:10]:
                    peak = int(peaks[channel])
                    left, right = int(boundaries[peak]) * 16, int(boundaries[peak + 1]) * 16
                    evidence_rows.append({'video_id': video_id(row), 'label': label, 'channel': int(channel),
                        'delta_weight': float(delta[channel]), 'pooled_response': float(z[channel]),
                        'contribution_to_abnormal_margin': float(contributions[channel]),
                        'peak_input_bin': peak, 'source_start_frame': left, 'source_end_frame_exclusive': right,
                        'gt_abnormal_fraction_in_peak_bin': float(local_gt[left:right].mean())})
                if (index + 1) % 20 == 0 or index + 1 == len(rows):
                    report(f'CNN selection probe: {index + 1}/{len(rows)} videos', flush=True)
    finally:
        for module, training in modes.items():
            module.training = training
    if offsets[-1] != len(gt):
        raise ValueError(f'Test features cover {offsets[-1]} frames but GT has {len(gt)}')
    if not pooled:
        raise ValueError('No test videos')
    return {'pooled': np.stack(pooled), 'labels': np.array(labels), 'delta': delta, 'bias': delta_bias,
            'frame_margins': np.concatenate(frame_margins), 'offsets': np.array(offsets),
            'video_rows': video_rows, 'evidence_rows': evidence_rows}


def write_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_examples(result, gt, path):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = result['labels']
    # Fixed CSV-order examples, not chosen by their measured performance.
    chosen = list(np.flatnonzero(labels == 1)[:4]) + list(np.flatnonzero(labels == 0)[:2])
    fig, axes = plt.subplots(len(chosen), 1, figsize=(13, 2.5 * len(chosen)), squeeze=False)
    for axis, index in zip(axes[:, 0], chosen):
        start, end = result['offsets'][index:index + 2]
        truth = gt[start:end]
        margin = result['frame_margins'][start:end]
        display = np.linspace(0, len(truth) - 1, min(4000, len(truth)), dtype=int)
        probability = 1 / (1 + np.exp(-np.clip(margin[display], -60, 60)))
        axis.plot(display, probability, color='#2563eb', linewidth=1, label='CNN temporal score')
        intervals = np.flatnonzero(np.diff(np.r_[0, truth, 0])).reshape(-1, 2)
        for count, (left, right) in enumerate(intervals):
            axis.axvspan(left, right, color='#ef4444', alpha=.2,
                         label='Ground-truth anomaly' if count == 0 else None)
        axis.set(title=result['video_rows'][index]['video_id'], ylabel='Score', ylim=(-.03, 1.03))
        axis.legend(loc='upper right', fontsize=8)
    axes[-1, 0].set_xlabel('Source frame index (curve display sampled; metrics use all frames)')
    fig.suptitle('Exploratory CNN timeline; trained with video labels only', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .98))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    cli = build_parser().parse_args()
    if cli.random_repeats < 1 or any(k < 1 for k in cli.keep_channels):
        raise ValueError('Channel counts and random-repeats must be positive')
    from experiments.cnn_l1_branch import bootstrap
    from experiments.cnn_l1_branch.engine import load_checkpoint
    from experiments.cnn_l1_branch.runtime import build_model
    import numpy as np
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Original VadCLIP LGT requires CUDA; select a Kaggle GPU runtime')
    saved = load_checkpoint(cli.checkpoint)
    config = saved['config']
    if config.get('cnn_mode') != 'multiscale':
        raise ValueError('This checkpoint has no multiscale CNN branch')
    train_list = cli.train_list or config['train_list']
    gt_path = cli.gt_path or config['gt_path']
    train_rows, test_rows = read_rows(train_list), read_rows(cli.test_list)
    audit = audit_split(train_rows, test_rows)
    output = Path(cli.output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Use a new output-dir: {output}')
    gt = np.load(gt_path, allow_pickle=False)
    model = build_model(config, 'cuda')
    model.load_state_dict(saved['model_state_dict'], strict=True)
    result = infer_selection(model, test_rows, gt, config['visual_length'], 'cuda')
    ablation = channel_ablation(result['pooled'], result['delta'], result['bias'], result['labels'],
                               cli.keep_channels, cli.random_repeats, cli.seed)
    # Within-video metrics distinguish temporal localization from recognizing video context.
    frame_metrics = timeline_metrics(result['labels'], result['offsets'], gt, result['frame_margins'])
    absolute = np.abs(result['delta'])
    report = {'checkpoint': str(Path(cli.checkpoint).resolve()), 'checkpoint_epoch': saved['epoch'],
        'checkpoint_kind': saved['kind'], 'training_reference': config.get('reference', 'unknown'),
        'cnn_temporal_objective': saved.get('cnn_branch_config', {}).get('temporal_objective', {'enabled': False}),
        'test_list': str(Path(cli.test_list).resolve()), 'train_list': str(Path(train_list).resolve()),
        'gt_path': str(Path(gt_path).resolve()), 'split_audit': audit,
        'preprocessing': 'training_process_feat; full video uniformly pooled/padded to visual_length',
        'channel_count': len(absolute), 'abs_delta_l1': float(absolute.sum()),
        'channels_abs_delta_le_1e_minus6': int((absolute <= 1e-6).sum()),
        'channels_abs_delta_le_1percent_of_max': int((absolute <= absolute.max() * .01).sum()),
        'channel_ablation': ablation,
        'exploratory_cnn_timeline': {'metrics': frame_metrics,
            'duration_metrics': temporal_duration_metrics(result['labels'], result['offsets'], gt,
                                                          result['frame_margins']),
            'margin': '(FC_Abnormal - FC_Normal) applied to each position BEFORE temporal max',
            'mapping': 'expand uniform pooling bins to source features, then repeat 16 to match UCF GT',
            'trained_with_frame_labels': False, 'same_as_original_CA_evaluation': False},
        'limitations': ['FC weight magnitude is a channel-selection proxy, not hard pruning.',
            'Zeroing pooled channels measures this CNN decision; activations may be correlated and out of distribution.',
            'Temporal FC scores are exploratory: FC(max_t response) differs from max_t FC(response).',
            'A peak is an attribution location; LGT can use context from other time positions.',
            'This probe does not establish that CNN/L1 improves the original C/A branches.',
            'Do not select K or tune thresholds on the test set. Use a video-disjoint validation set.']}
    output.mkdir(parents=True, exist_ok=True)
    (output / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    write_csv(output / 'videos.csv', result['video_rows'])
    write_csv(output / 'top_channel_evidence.csv', result['evidence_rows'])
    kernels = [kernel for kernel, conv in zip(model.cnn_branch.kernel_sizes, model.cnn_branch.branches)
               for _ in range(conv.out_channels)]
    ranking = np.argsort(-absolute, kind='stable')
    write_csv(output / 'channel_weights.csv', [
        {'rank': rank + 1, 'channel': int(channel), 'kernel_size': kernels[channel],
         'delta_weight': float(result['delta'][channel]), 'abs_delta_weight': float(absolute[channel]),
         'mean_abs_test_contribution': float(np.abs(result['pooled'][:, channel] * result['delta'][channel]).mean())}
        for rank, channel in enumerate(ranking)])
    np.savez_compressed(output / 'scores.npz', frame_gt=gt, frame_margins=result['frame_margins'],
        offsets=result['offsets'], pooled=result['pooled'], video_labels=result['labels'],
        delta=result['delta'], delta_bias=result['bias'])
    plot_examples(result, gt, output / 'timeline_examples.png')
    print(json.dumps({key: report[key] for key in ('training_reference', 'cnn_temporal_objective', 'split_audit',
        'channels_abs_delta_le_1e_minus6', 'exploratory_cnn_timeline')}, indent=2, allow_nan=False), flush=True)
    print('Full CNN video:', json.dumps(ablation['full_cnn']), flush=True)
    print('K | keep selected AUC | keep random AUC mean/std | zero selected AUC | zero random AUC mean/std', flush=True)
    for row in ablation['channel_counts']:
        print(row['channels'], row['keep_top_abs_delta']['roc_auc_percent'],
              row['keep_random'].get('roc_auc_percent'), row['zero_top_abs_delta']['roc_auc_percent'],
              row['zero_random'].get('roc_auc_percent'), sep=' | ', flush=True)
    print('Selection diagnostics:', output, flush=True)


if __name__ == '__main__':
    main()
