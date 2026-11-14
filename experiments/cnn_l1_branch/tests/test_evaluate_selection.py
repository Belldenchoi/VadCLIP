import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.cnn_l1_branch.evaluate_selection import (
    audit_split, binary_metrics, channel_ablation, expand_margins, infer_selection,
    read_rows, source_bins, timeline_metrics, write_csv)
from experiments.cnn_l1_branch.tests.test_evaluate_train import CNNOnlyModel


class SelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_crop_split_overlap_is_rejected_even_with_different_paths(self):
        train = [{'path': '/train/Abuse001_x264__0.npy', 'label': 'Abuse'}]
        test = [{'path': r'C:\test\Abuse001_x264__5.npy', 'label': 'Abuse'}]
        with self.assertRaisesRegex(ValueError, 'share 1 video IDs'):
            audit_split(train, test)
        test[0]['path'] = '/test/Abuse002_x264__5.npy'
        self.assertEqual(audit_split(train, test)['overlapping_video_ids'], 0)
        with self.assertRaisesRegex(ValueError, 'one feature view'):
            audit_split(train, test + test)

    def test_uniform_bins_restore_exact_frame_order_and_ignore_padding(self):
        np.testing.assert_array_equal(source_bins(7, 3), [0, 2, 4, 7])
        np.testing.assert_array_equal(expand_margins(np.array([1, 2, 3]), source_bins(7, 3)),
                                      [1] * 32 + [2] * 32 + [3] * 48)
        np.testing.assert_array_equal(expand_margins(np.array([7, 8]), source_bins(2, 3)),
                                      [7] * 16 + [8] * 16)
        with self.assertRaises(ValueError):
            expand_margins([1, 2, 3], source_bins(2, 3))

    def test_decision_margin_metrics_handle_ties_and_single_class(self):
        metrics = binary_metrics([0, 1, 0, 1], [-2., 1., 0., -1.])
        self.assertEqual(metrics['accuracy_percent'], 75.)
        self.assertEqual(metrics['balanced_accuracy_percent'], 75.)
        self.assertAlmostEqual(metrics['roc_auc_percent'], 75.)
        single = binary_metrics([0, 0], [-1., 0.])
        self.assertIsNone(single['roc_auc_percent'])
        json.dumps(single, allow_nan=False)
        for labels, margins in (([0, 1], [0]), ([0, 2], [0, 1]), ([0, 1], [0, np.nan])):
            with self.assertRaises(ValueError):
                binary_metrics(labels, margins)

    def test_channel_probe_recovers_predictive_channel_with_matched_random_controls(self):
        z = np.array([[-1, 1, 1], [-.5, 1, 1], [.5, 1, 1], [1, 1, 1]])
        delta = np.array([2., .1, .05])
        original = z.copy()
        result = channel_ablation(z, delta, 0., [0, 0, 1, 1], [1, 2], repeats=30)
        repeated = channel_ablation(z, delta, 0., [0, 0, 1, 1], [1, 2], repeats=30)
        self.assertEqual(result, repeated)
        top1 = result['channel_counts'][0]
        self.assertEqual(top1['keep_top_abs_delta']['accuracy_percent'], 100.)
        self.assertEqual(top1['zero_top_abs_delta']['accuracy_percent'], 50.)
        self.assertLess(top1['keep_random']['accuracy_percent']['mean'], 100.)
        self.assertEqual(result['channel_counts'][-1]['keep_top_abs_delta'], result['full_cnn'])
        self.assertEqual(result['channel_counts'][-1]['zero_top_abs_delta']['roc_auc_percent'], 50.)
        np.testing.assert_array_equal(z, original)

    def test_channel_peak_sum_reconstructs_video_but_temporal_fc_is_different(self):
        # Maxima at different times and a negative FC coefficient: these two paths differ.
        responses = torch.tensor([[[4., 0.], [0., 3.]]])
        delta = torch.tensor([1., -1.])
        video_margin = (responses.max(-1).values * delta).sum()
        temporal_margin = (responses.transpose(1, 2) * delta).sum(-1)
        self.assertEqual(float(video_margin), 1.)
        self.assertEqual(float(temporal_margin.max()), 4.)

    def test_removing_all_channels_has_exactly_constant_bias_despite_roundoff(self):
        rng = np.random.default_rng(15)
        pooled = rng.normal(size=(290, 256)).astype(np.float32)
        delta = rng.normal(size=256).astype(np.float32)
        labels = np.r_[np.zeros(150), np.ones(140)]
        bias = .137
        result = channel_ablation(pooled, delta, bias, labels, [256], repeats=20)
        row = result['channel_counts'][0]
        expected = binary_metrics(labels, np.full(len(labels), bias))
        self.assertEqual(row['zero_top_abs_delta'], expected)
        self.assertEqual(expected['roc_auc_percent'], 50.)
        self.assertAlmostEqual(expected['average_precision_percent'], 140 / 290 * 100)
        for metric in ('roc_auc_percent', 'average_precision_percent', 'accuracy_percent'):
            self.assertEqual(row['zero_random'][metric], {'mean': expected[metric], 'std': 0.})
            self.assertEqual(row['keep_random'][metric], {'mean': result['full_cnn'][metric], 'std': 0.})
        self.assertEqual(row['keep_top_abs_delta'], result['full_cnn'])

    def test_within_video_auc_exposes_a_context_only_classifier(self):
        # It recognizes anomalous videos, but its constant score cannot locate an event.
        labels = np.array([1, 1, 0])
        offsets = np.array([0, 4, 8, 12])
        gt = np.array([0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0])
        margins = np.array([.1] * 4 + [1.] * 4 + [-5.] * 4)
        metrics = timeline_metrics(labels, offsets, gt, margins)
        self.assertGreater(metrics['all_test_frames']['roc_auc_percent'], 70.)
        self.assertEqual(metrics['macro_within_abnormal_video']['roc_auc_percent'], 50.)
        self.assertEqual(metrics['macro_within_abnormal_video']['videos_with_both_frame_classes'], 2)
        self.assertEqual(metrics['macro_within_abnormal_video']['average_precision_percent'], 62.5)
        json.dumps(metrics, allow_nan=False)

    def test_inference_runs_only_cnn_and_aligns_source_frames_without_changing_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            normal, anomaly = root / 'Normal001__0.npy', root / 'Arson001__5.npy'
            np.save(normal, -np.arange(1, 8, dtype=np.float32)[:, None])
            np.save(anomaly, np.arange(1, 4, dtype=np.float32)[:, None])
            rows = [{'path': str(normal), 'label': 'Normal'}, {'path': str(anomaly), 'label': 'Arson'}]
            gt = np.r_[np.zeros(7 * 16), np.ones(3 * 16)]
            model = CNNOnlyModel()
            model.train()
            model.c_head.eval()
            before = copy.deepcopy(model.state_dict())
            modes = {name: module.training for name, module in model.named_modules()}
            result = infer_selection(model, rows, gt, 3, 'cpu', report=lambda *a, **k: None)
            self.assertEqual(result['offsets'].tolist(), [0, 112, 160])
            np.testing.assert_array_equal(result['labels'], [0, 1])
            np.testing.assert_allclose(result['frame_margins'][:32], -1.5)
            self.assertEqual(model.encode_calls, 2)
            self.assertEqual(modes, {name: module.training for name, module in model.named_modules()})
            for name, value in model.state_dict().items():
                torch.testing.assert_close(value, before[name], rtol=0, atol=0)
            self.assertTrue(all(p.grad is None for p in model.parameters()))
            for evidence in result['evidence_rows']:
                expected = float(evidence['label'])
                self.assertEqual(evidence['gt_abnormal_fraction_in_peak_bin'], expected)
            write_csv(root / 'test.csv', rows)
            self.assertEqual(read_rows(root / 'test.csv'), rows)
            with self.assertRaisesRegex(ValueError, 'exceed frame GT'):
                infer_selection(model, rows, gt[:10], 3, 'cpu')
            with self.assertRaisesRegex(ValueError, 'disagree'):
                infer_selection(model, rows, 1 - gt, 3, 'cpu')
            with self.assertRaisesRegex(ValueError, 'but GT has'):
                infer_selection(model, rows, np.r_[gt, 0], 3, 'cpu', report=lambda *a, **k: None)


if __name__ == '__main__':
    unittest.main()
