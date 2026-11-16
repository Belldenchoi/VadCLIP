import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.cnn_l1_branch.branch import CNNAuxiliaryLoss
from experiments.cnn_l1_branch.config import training_parser
from experiments.cnn_l1_branch.temporal_objective import cnn_temporal_loss
from experiments.cnn_l1_branch.evaluate_selection import temporal_duration_metrics
from experiments.cnn_l1_branch.tests.fixtures import ToyModel


def args(*extra):
    return training_parser().parse_args(['--output-dir', 'unused', '--visual-width', '4',
        '--cnn-kernel-sizes', '2', '3', '--cnn-channels-per-branch', '2', *extra])


def logits(margins):
    return torch.stack([torch.zeros_like(margins), margins], dim=-1)


class TemporalObjectiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_sparse_peak_is_preferred_to_plateau_with_identical_positive_bag_loss(self):
        broad = torch.full((1, 32), 6.)
        narrow = torch.full((1, 32), -6.)
        narrow[:, :3] = 6.  # floor(32/16)+1: same Top-K positive evidence.
        broad_loss, broad_stats = cnn_temporal_loss(logits(broad), [32], [1], .1)
        narrow_loss, narrow_stats = cnn_temporal_loss(logits(narrow), [32], [1], .1)
        self.assertEqual(broad_stats['loss_cnn_temporal_task'], narrow_stats['loss_cnn_temporal_task'])
        self.assertLess(float(narrow_loss), float(broad_loss))
        self.assertLess(narrow_stats['loss_cnn_temporal_area'], broad_stats['loss_cnn_temporal_area'])
        self.assertEqual(broad_stats['cnn_abnormal_fraction_above_05'], 1.)
        self.assertEqual(narrow_stats['cnn_abnormal_fraction_above_05'], 3 / 32)

    def test_saturated_false_plateau_still_gets_a_downward_gradient(self):
        margins = torch.full((1, 32), 20., requires_grad=True)
        loss, _ = cnn_temporal_loss(logits(margins), [32], [1], .1)
        loss.backward()
        self.assertTrue(torch.isfinite(margins.grad).all())
        self.assertTrue((margins.grad > .001).all())

    def test_positive_bag_loss_opposes_collapsing_every_abnormal_position_to_negative(self):
        margins = torch.full((1, 32), -20., requires_grad=True)
        loss, _ = cnn_temporal_loss(logits(margins), [32], [1], .1)
        loss.backward()
        self.assertEqual(int((margins.grad < -.1).sum()), 3)
        self.assertGreater(float(loss.detach()), 19.)

    def test_normal_video_supervises_every_valid_position_and_area_is_zero(self):
        margins = torch.full((1, 9), 3., requires_grad=True)
        loss, stats = cnn_temporal_loss(logits(margins), [9], [0], .1)
        torch.testing.assert_close(loss, F.softplus(margins).mean())
        self.assertEqual(stats['loss_cnn_temporal_area'], 0.)
        loss.backward()
        self.assertTrue((margins.grad > 0).all())

    def test_padding_nans_and_empty_videos_do_not_affect_loss_or_gradients(self):
        raw = torch.randn(2, 12, 2)
        raw[0, 4:] = float('nan')
        raw[1] = float('nan')
        raw.requires_grad_()
        actual, _ = cnn_temporal_loss(raw, [4, 0], [1, 0])
        expected, _ = cnn_temporal_loss(raw[:1, :4], [4], [1])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.backward()
        self.assertTrue(torch.isfinite(raw.grad).all())
        self.assertEqual(float(raw.grad[0, 4:].abs().sum() + raw.grad[1].abs().sum()), 0.)
        with self.assertRaisesRegex(ValueError, 'nonempty video'):
            cnn_temporal_loss(torch.zeros(1, 4, 2), [0], [0])

    def test_default_and_legacy_configs_have_exactly_the_same_loss_and_gradient(self):
        baseline_args = args()
        legacy_args = copy.deepcopy(baseline_args)
        del legacy_args.cnn_temporal_weight
        del legacy_args.cnn_area_weight
        baseline, legacy = CNNAuxiliaryLoss(baseline_args), CNNAuxiliaryLoss(legacy_args)
        self.assertEqual(baseline.config, legacy.config)
        self.assertNotIn('temporal_objective', baseline.config)
        model = ToyModel()
        baseline.attach(model)
        other = copy.deepcopy(model)
        features = torch.randn(2, 17, 4)
        lengths, labels = torch.tensor([17, 9]), torch.tensor([[1., 0.], [0., 1.]])
        with patch('experiments.cnn_l1_branch.temporal_objective.cnn_temporal_loss',
                   side_effect=AssertionError('Disabled objective must not execute')):
            actual, a_stats = baseline(model, model.encode_video(features, None, lengths), lengths, labels)
            expected, b_stats = legacy(other, other.encode_video(features, None, lengths), lengths, labels)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(a_stats, b_stats)
        actual.backward()
        expected.backward()
        for (name, a), b in zip(model.named_parameters(), other.parameters()):
            if a.grad is not None:
                torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)

    def test_enabled_temporal_term_has_correct_weight_and_reaches_only_cnn_and_shared_encoder(self):
        model = ToyModel()
        auxiliary = CNNAuxiliaryLoss(args('--cnn-temporal-weight', '.2', '--cnn-area-weight', '.3'))
        auxiliary.attach(model)
        lengths = torch.tensor([17, 9])
        outputs = model(torch.randn(2, 17, 4), None, [], lengths, return_visual_features=True)
        labels = torch.tensor([[1., 0.], [0., 1.]])
        loss, stats = auxiliary(model, outputs[3], lengths, labels)
        expected = stats['weighted_cnn_video'] + stats['weighted_cnn_l1'] + stats['weighted_cnn_temporal']
        self.assertAlmostEqual(float(loss.detach()), expected, places=6)
        self.assertAlmostEqual(stats['weighted_cnn_temporal'], .2 * stats['loss_cnn_temporal'], places=6)
        loss.backward()
        for name, parameter in model.named_parameters():
            if name.startswith(('encoder.', 'cnn_branch.')):
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            else:
                self.assertIsNone(parameter.grad, name)
        self.assertTrue(auxiliary.config['temporal_objective']['enabled'])
        with self.assertRaisesRegex(ValueError, 'configuration differs'):
            auxiliary.validate_checkpoint(CNNAuxiliaryLoss(args()).checkpoint_fields())

    def test_invalid_weights_and_disabled_cnn_are_rejected(self):
        for flags in (['--cnn-temporal-weight', '-1'], ['--cnn-area-weight', 'nan'],
                      ['--cnn-mode', 'none', '--cnn-temporal-weight', '.1']):
            with self.assertRaises(ValueError):
                CNNAuxiliaryLoss(args(*flags))


class DurationMetricTests(unittest.TestCase):
    def test_duration_probe_rejects_mismatched_cached_frame_offsets(self):
        for labels, offsets in (([], [0]), ([1], [0, 4]), ([1, 0], [0, 5, 3])):
            with self.assertRaisesRegex(ValueError, 'align exactly'):
                temporal_duration_metrics(labels, offsets, np.array([0, 1, 0]), np.zeros(3))

    def test_reducing_plateau_is_measured_together_with_event_recall(self):
        labels, offsets = np.array([1, 1, 0]), np.array([0, 10, 20, 30])
        gt = np.zeros(30)
        gt[2:4] = gt[12:14] = 1
        broad = temporal_duration_metrics(labels, offsets, gt, np.full(30, 20.))[0]
        local = temporal_duration_metrics(labels, offsets, gt, np.where(gt == 1, 20., -20.))[0]
        collapsed = temporal_duration_metrics(labels, offsets, gt, np.full(30, -20.))[0]
        self.assertEqual(broad['abnormal_video_macro']['predicted_to_gt_duration_ratio'], 5.)
        self.assertEqual(broad['abnormal_video_macro']['outside_gt_fpr_percent'], 100.)
        self.assertEqual(local['abnormal_video_macro']['predicted_to_gt_duration_ratio'], 1.)
        self.assertEqual(local['abnormal_video_macro']['outside_gt_fpr_percent'], 0.)
        self.assertEqual(local['abnormal_video_macro']['recall_percent'], 100.)
        self.assertEqual(collapsed['abnormal_video_macro']['recall_percent'], 0.)
        self.assertEqual(broad['normal_video_mean_flagged_fraction_percent'], 100.)
        self.assertEqual(local['normal_video_mean_flagged_fraction_percent'], 0.)
