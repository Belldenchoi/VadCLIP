"""Fit NEW binary classifiers on frozen CNN video features; no CNN fine-tuning."""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

METRICS = ('accuracy_percent', 'balanced_accuracy_percent', 'roc_auc_percent',
           'average_precision_percent', 'f1_percent', 'ce_mean')


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-features', required=True)
    p.add_argument('--test-features', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--keep-channels', type=int, nargs='+', default=[32, 64, 128])
    p.add_argument('--random-repeats', type=int, default=20)
    p.add_argument('--regularization-c', type=float, default=1.)
    p.add_argument('--seed', type=int, default=234)
    return p


def load_features(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as saved:
        keys = ('features', 'labels', 'video_ids', 'delta', 'delta_bias', 'metadata')
        if not set(keys) <= set(saved.files):
            raise ValueError('Use export_video_features.py caches, not the old scores.npz diagnostic')
        result = {key: saved[key].copy() for key in keys if key != 'metadata'}
        result['metadata'] = json.loads(str(saved['metadata'].item()))
    return result


def validate_features(train, test):
    import numpy as np
    for name, data in (('train', train), ('test', test)):
        x, y, ids, delta = (np.asarray(data[key]) for key in ('features', 'labels', 'video_ids', 'delta'))
        if (x.ndim != 2 or not x.shape[0] or not x.shape[1] or not np.isfinite(x).all()
                or y.shape != (len(x),) or set(y.tolist()) != {0, 1}
                or ids.shape != (len(x),) or len(set(ids.tolist())) != len(ids)
                or delta.shape != (x.shape[1],) or not np.isfinite(delta).all()
                or not np.isfinite(data['delta_bias'])):
            raise ValueError(f'Invalid {name} features, binary labels, unique video IDs, or FC weights')
        if data['metadata'].get('split') != name:
            raise ValueError(f'Expected a {name} feature cache')
        if (data['metadata'].get('format_version') != 1
                or data['metadata'].get('sample_unit') != 'one_view_per_video'):
            raise ValueError('Expected version-1 one-view-per-video feature caches')
    overlap = set(train['video_ids'].tolist()) & set(test['video_ids'].tolist())
    if overlap:
        raise ValueError(f'Train/test share {len(overlap)} video IDs')
    shared = ('checkpoint_sha256', 'feature_source', 'preprocessing', 'visual_length',
              'crop_index', 'training_reference')
    for key in shared:
        if key not in train['metadata'] or train['metadata'][key] != test['metadata'].get(key):
            raise ValueError(f'Train/test feature provenance differs: {key}')
    if (len(train['metadata']['checkpoint_sha256']) != 64
            or train['features'].shape[1] != test['features'].shape[1]
            or not np.array_equal(train['delta'], test['delta'])
            or float(train['delta_bias']) != float(test['delta_bias'])):
        raise ValueError('Train/test must use exactly the same CNN checkpoint and FC weights')


def fit_on_channels(train_x, train_y, test_x, test_y, channels, c=1., seed=234):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from experiments.cnn_l1_branch.evaluate_selection import binary_metrics
    channels = np.sort(np.asarray(channels, dtype=int))
    train_view = np.asarray(train_x[:, channels], dtype=np.float64)
    test_view = np.asarray(test_x[:, channels], dtype=np.float64)
    scaler = StandardScaler().fit(train_view)
    classifier = LogisticRegression(C=c, penalty='l2', solver='liblinear', class_weight='balanced',
                                    max_iter=2000, random_state=seed)
    classifier.fit(scaler.transform(train_view), train_y)
    margins = classifier.decision_function(scaler.transform(test_view))
    metrics = binary_metrics(test_y, margins)
    predicted = margins > 0
    tp = int(((test_y == 1) & predicted).sum())
    fp = int(((test_y == 0) & predicted).sum())
    fn = int(((test_y == 1) & ~predicted).sum())
    tn = int(((test_y == 0) & ~predicted).sum())
    metrics.update(f1_percent=float(200 * tp / (2 * tp + fp + fn)),
                   confusion_matrix=[[tn, fp], [fn, tp]])
    artifact = {'channels': channels, 'mean': scaler.mean_, 'scale': scaler.scale_,
                'coef': classifier.coef_[0].copy(), 'intercept': float(classifier.intercept_[0])}
    return metrics, artifact


def run_probe(train, test, keep_counts, repeats=20, c=1., seed=234):
    import numpy as np
    from experiments.cnn_l1_branch.evaluate_selection import binary_metrics
    validate_features(train, test)
    if repeats < 1 or not np.isfinite(c) or c <= 0 or not keep_counts or any(k < 1 for k in keep_counts):
        raise ValueError('Positive repeat count, C, and channel counts are required')
    x, y, tx, ty = train['features'], train['labels'], test['features'], test['labels']
    width = x.shape[1]
    ranking = np.argsort(-np.abs(train['delta']), kind='stable')
    full, full_artifact = fit_on_channels(x, y, tx, ty, np.arange(width), c, seed)
    artifacts = {'full': full_artifact}
    results = []
    rng = np.random.default_rng(seed)
    for count in sorted({min(k, width) for k in keep_counts} | {width}):
        if count == width:
            selected, artifact = full, full_artifact
            random_metrics = [full] * repeats
        else:
            selected, artifact = fit_on_channels(x, y, tx, ty, ranking[:count], c, seed)
            random_metrics = [fit_on_channels(x, y, tx, ty, rng.choice(width, count, replace=False), c, seed)[0]
                              for _ in range(repeats)]
        artifacts[f'selected_{count}'] = artifact
        summary = {}
        for key in METRICS:
            values = np.array([row[key] for row in random_metrics])
            same = (values == values[0]).all()
            summary[key] = {'mean': float(values[0] if same else values.mean()),
                            'std': 0. if same else float(values.std())}
        results.append({'channels': count, 'selected_refit': selected, 'random_refit': summary})
    report = {'experiment': 'frozen_cnn_selected_feature_classifier_probe',
        'training_reference': train['metadata']['training_reference'],
        'train_videos': len(y), 'test_videos': len(ty), 'overlapping_video_ids': 0,
        'checkpoint_sha256': train['metadata']['checkpoint_sha256'],
        'feature_source': train['metadata']['feature_source'],
        'selection': 'one global set of channel IDs ranked by abs(delta_FC) from the saved CNN',
        'classifier': 'NEW StandardScaler + balanced L2 LogisticRegression; fitted only on train vectors',
        'regularization_c': c, 'seed': seed, 'random_repeats': repeats,
        'frozen_cnn_old_fc': binary_metrics(ty, tx.astype(np.float64) @ train['delta'].astype(np.float64)
                                           + float(train['delta_bias'])),
        'all_features_refit': full, 'channel_counts': results,
        'train_feature_metadata': train['metadata'], 'test_feature_metadata': test['metadata'],
        'limitations': [
            'This compares representations conditional on an already-trained CNN checkpoint.',
            'A checkpoint trained on all training videos does not provide a fresh end-to-end validation split.',
            'Existing CNN checkpoints may have used test C-AUC for checkpoint selection.',
            'K and classifier settings are reported as fixed probes; no best-test configuration is selected.',
            'To claim independent generalization, split by video before training CNN/selector; tune only on validation.',
            'This does not isolate the benefit of L1: compare matched CNN checkpoints trained with and without L1.']}
    return report, artifacts


def main():
    cli = build_parser().parse_args()
    import numpy as np
    from experiments.cnn_l1_branch.evaluate_selection import write_csv
    output = Path(cli.output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Use a new output directory: {output}')
    train, test = load_features(cli.train_features), load_features(cli.test_features)
    report, artifacts = run_probe(train, test, cli.keep_channels, cli.random_repeats,
                                  cli.regularization_c, cli.seed)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    for name, artifact in artifacts.items():
        deployment_metadata = {'checkpoint_sha256': report['checkpoint_sha256'],
            'training_reference': report['training_reference'], 'feature_source': report['feature_source'],
            'visual_length': train['metadata']['visual_length'],
            'preprocessing': train['metadata']['preprocessing'], 'crop_index': train['metadata']['crop_index'],
            'class_order': ['Normal', 'Abnormal'], 'regularization_c': report['regularization_c'],
            'frozen_cnn_checkpoint_required': True}
        np.savez_compressed(output / f'classifier_{name}.npz', **artifact,
                            metadata=json.dumps(deployment_metadata))
        if name.startswith('selected_'):
            channels = artifact['channels']
            np.savez_compressed(output / f'features_{name}.npz', channels=channels,
                train_features=train['features'][:, channels], test_features=test['features'][:, channels],
                train_labels=train['labels'], test_labels=test['labels'],
                train_video_ids=train['video_ids'], test_video_ids=test['video_ids'],
                metadata=json.dumps(deployment_metadata))
    rows = [{'representation': 'all_refit', 'channels': train['features'].shape[1],
             **{key: report['all_features_refit'][key] for key in METRICS}}]
    for result in report['channel_counts']:
        rows.append({'representation': 'selected_refit', 'channels': result['channels'],
                     **{key: result['selected_refit'][key] for key in METRICS}})
        rows.append({'representation': 'random_refit_mean', 'channels': result['channels'],
                     **{key: result['random_refit'][key]['mean'] for key in METRICS}})
    write_csv(output / 'comparison.csv', rows)
    print('Frozen-representation probe; no CNN weights updated; test is not used to fit the new classifiers.', flush=True)
    print('K | selected NEW classifier AUC | random NEW classifier AUC mean/std', flush=True)
    for row in report['channel_counts']:
        print(row['channels'], row['selected_refit']['roc_auc_percent'],
              row['random_refit']['roc_auc_percent'], sep=' | ', flush=True)
    print(f'Full {train["features"].shape[1]}-D NEW classifier:', report['all_features_refit'], flush=True)
    print('Saved comparison and deployable classifier arrays:', output, flush=True)


if __name__ == '__main__':
    main()
