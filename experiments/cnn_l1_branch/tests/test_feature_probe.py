import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.cnn_l1_branch.export_video_features import extract_features, select_video_views
from experiments.cnn_l1_branch.probe_selected_features import (
    fit_on_channels, load_features, run_probe, validate_features)
from experiments.cnn_l1_branch.tests.test_evaluate_train import CNNOnlyModel


def cache(x, split, prefix):
    x = np.asarray(x, dtype=np.float32)
    delta = np.zeros(x.shape[1], dtype=np.float32)
    delta[0] = 10.
    return {'features': x, 'labels': (x[:, 0] > 0).astype(np.int64),
            'video_ids': np.array([f'{prefix}{i}' for i in range(len(x))]),
            'delta': delta, 'delta_bias': 0.,
            'metadata': {'format_version': 1, 'split': split, 'checkpoint_sha256': 'f' * 64,
                'sample_unit': 'one_view_per_video', 'feature_source': 'cnn_per_channel_temporal_max_before_fc',
                'preprocessing': 'training_process_feat', 'visual_length': 256,
                'crop_index': 5, 'training_reference': 'original'}}


class FeatureProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def make_features(self):
        rng = np.random.default_rng(919)
        return cache(rng.normal(size=(240, 8)), 'train', 'tr_'), cache(rng.normal(size=(80, 8)), 'test', 'te_')

    def test_one_fixed_crop_per_video_is_selected_without_mixing_labels(self):
        rows = [{'path': f'/features/Arson001__{crop}.npy', 'label': 'Arson'} for crop in range(10)]
        rows += [{'path': '/features/Normal001__5.npy', 'label': 'Normal'}]
        selected = select_video_views(rows)
        self.assertEqual([row['path'] for row in selected], ['/features/Arson001__5.npy', '/features/Normal001__5.npy'])
        with self.assertRaisesRegex(ValueError, 'crop 5'):
            select_video_views([row for row in rows if 'Arson001__5' not in row['path']])
        with self.assertRaisesRegex(ValueError, 'Conflicting labels'):
            select_video_views(rows + [{'path': '/features/Arson001__11.npy', 'label': 'Normal'}])
        with self.assertRaisesRegex(ValueError, 'found 2'):
            select_video_views(rows + [rows[5]])

    def test_export_is_cnn_only_frozen_and_preserves_video_identity_and_padding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, n = root / 'Arson001__5.npy', root / 'Normal001__5.npy'
            np.save(a, np.array([[1.], [3.], [2.]], dtype=np.float32))
            np.save(n, -np.arange(5, 0, -1, dtype=np.float32)[:, None])
            rows = [{'path': str(a), 'label': 'Arson'}, {'path': str(n), 'label': 'Normal'}]
            model = CNNOnlyModel()
            model.train()
            model.c_head.eval()
            before, modes = copy.deepcopy(model.state_dict()), {name: m.training for name, m in model.named_modules()}
            result = extract_features(model, rows, 3, 'cpu', batch_size=2, report=lambda *a, **k: None)
            np.testing.assert_allclose(result['features'], [[3.], [-1.5]])
            np.testing.assert_array_equal(result['labels'], [1, 0])
            np.testing.assert_array_equal(result['video_ids'], ['Arson001', 'Normal001'])
            self.assertEqual(model.encode_calls, 1)
            self.assertEqual(modes, {name: m.training for name, m in model.named_modules()})
            for name, value in model.state_dict().items():
                torch.testing.assert_close(value, before[name], rtol=0, atol=0)
            self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_new_classifier_uses_only_selected_vector_and_beats_random_nuisance_channels(self):
        train, test = self.make_features()
        report, models = run_probe(train, test, [1, 2], repeats=12)
        top = report['channel_counts'][0]
        self.assertEqual(top['selected_refit']['roc_auc_percent'], 100.)
        self.assertLess(top['random_refit']['roc_auc_percent']['mean'], 90.)
        np.testing.assert_array_equal(models['selected_1']['channels'], [0])
        # It learns a fresh standardized coefficient, not the saved CNN's delta=10.
        self.assertNotEqual(float(models['selected_1']['coef'][0]), 10.)
        self.assertEqual(report['channel_counts'][-1]['selected_refit'], report['all_features_refit'])
        self.assertEqual(report['channel_counts'][-1]['random_refit']['roc_auc_percent']['std'], 0.)
        repeated, _ = run_probe(train, test, [1, 2], repeats=12)
        self.assertEqual(report, repeated)

    def test_test_labels_and_test_outliers_do_not_change_fitted_selector_scaler_or_classifier(self):
        train, test = self.make_features()
        _, models = run_probe(train, test, [1], repeats=1)
        altered = copy.deepcopy(test)
        altered['labels'] = 1 - altered['labels']
        altered['features'] *= 1000
        _, changed = run_probe(train, altered, [1], repeats=1)
        for key in models:
            for field in ('channels', 'mean', 'scale', 'coef', 'intercept'):
                np.testing.assert_array_equal(models[key][field], changed[key][field])

    def test_saved_classifier_arrays_reproduce_predictions_and_feature_cache_round_trips(self):
        train, test = self.make_features()
        metrics, model = fit_on_channels(train['features'], train['labels'], test['features'], test['labels'], [2, 0])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'features.npz'
            np.savez_compressed(path, **{k: v for k, v in train.items() if k != 'metadata'},
                                metadata=json.dumps(train['metadata']))
            loaded = load_features(path)
            validate_features(loaded, test)
            path = Path(tmp) / 'classifier.npz'
            np.savez_compressed(path, **model)
            with np.load(path, allow_pickle=False) as saved:
                x = test['features'][:, saved['channels']]
                margins = ((x - saved['mean']) / saved['scale']) @ saved['coef'] + saved['intercept']
                accuracy = float(((margins > 0) == test['labels']).mean() * 100)
            self.assertEqual(accuracy, metrics['accuracy_percent'])

    def test_overlapping_videos_and_mismatched_feature_provenance_are_rejected(self):
        train, test = self.make_features()
        for field in ('checkpoint_sha256', 'crop_index', 'training_reference'):
            altered = copy.deepcopy(test)
            altered['metadata'][field] = 'different'
            with self.assertRaisesRegex(ValueError, 'provenance differs'):
                validate_features(train, altered)
        altered = copy.deepcopy(test)
        altered['video_ids'][0] = train['video_ids'][0]
        with self.assertRaisesRegex(ValueError, 'share 1 video IDs'):
            validate_features(train, altered)
        altered = copy.deepcopy(test)
        altered['delta'][0] += 1
        with self.assertRaisesRegex(ValueError, 'same CNN checkpoint'):
            validate_features(train, altered)
        altered = copy.deepcopy(test)
        altered['features'][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'Invalid test'):
            validate_features(train, altered)


if __name__ == '__main__':
    unittest.main()
