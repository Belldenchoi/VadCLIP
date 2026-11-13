"""CNN head numerics, C/A isolation, and the real trainer on CPU fixtures."""
import ast
import contextlib
import copy
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1]))
from experiments.cnn_l1_branch.branch import CNNAuxiliaryLoss, MultiscaleCNNBranch, fc_l1_penalty
from experiments.cnn_l1_branch.config import training_parser
from experiments.cnn_l1_branch.tests import fixtures as fixture
parser = training_parser()


def arguments(*extra):
    return parser.parse_args(['--output-dir', 'unused-test-output', '--visual-width', '4',
                              '--cnn-kernel-sizes', '2', '3', '--cnn-channels-per-branch', '2',
                              *extra])


class HeadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_eight_scales_shapes_and_padding_cannot_win_negative_max(self):
        head = MultiscaleCNNBranch(input_width=4)
        self.assertEqual(head.fc.in_features, 256)
        x = torch.randn(2, 9, 4)
        output = head(x, [4, 9])
        self.assertEqual(output['frame_logits'].shape, (2, 9, 2))
        self.assertTrue((output['argmax'][0] < 4).all())
        polluted = x.clone()
        polluted[0, 4:] = float('nan')
        torch.testing.assert_close(head(polluted, [4, 9])['video_logits'], output['video_logits'])
        short = head(x[:1, :4], [4])
        torch.testing.assert_close(short['frame_logits'], output['frame_logits'][:1, :4])
        torch.testing.assert_close(short['video_logits'], output['video_logits'][:1])
        for conv in head.branches:
            with torch.no_grad():
                conv.weight.zero_()
                conv.bias.fill_(-2)
        negative = head(x, [1, 0])
        torch.testing.assert_close(negative['pooled'][0], torch.full((256,), -2.))
        self.assertEqual(negative['valid_videos'].tolist(), [True, False])
        self.assertTrue((negative['argmax'][1] == -1).all())
        self.assertTrue(torch.isfinite(negative['video_logits']).all())

    def test_ported_head_matches_source_values_and_gradients(self):
        source = ROOT.parents[2] / 'Finetune-VadCLIP/VadCLIP/src/model_multiscale_cnn.py'
        if not source.is_file():
            self.skipTest('Finetune checkout is optional')
        tree = ast.parse(source.read_text(encoding='utf-8'))
        nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                 and n.name in ('valid_mask', 'MultiscaleVideoHead')]
        env = dict(torch=torch, nn=nn, F=F)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), env)
        for activation in ('none', 'gelu'):
            ours = MultiscaleCNNBranch(4, (2, 3, 9), 2, activation)
            original = env['MultiscaleVideoHead']((2, 3, 9), 2, input_width=4, activation=activation)
            original.load_state_dict(ours.state_dict(), strict=True)
            x = torch.randn(2, 11, 4)
            a, b = ours(x, [4, 11]), original(x, [4, 11])
            for key in ('responses', 'pooled', 'argmax', 'video_logits', 'frame_logits'):
                torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
            labels = torch.tensor([0, 1])
            F.cross_entropy(a['video_logits'], labels).backward()
            F.cross_entropy(b['video_logits'], labels).backward()
            for (_, p), (_, q) in zip(ours.named_parameters(), original.named_parameters()):
                torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)

    def test_l1_targets_exclude_bias_and_reach_only_fc_weights(self):
        head = MultiscaleCNNBranch(4, (2,), 3)
        with torch.no_grad():
            head.fc.weight.copy_(torch.tensor([[1., -1., .5], [3., -2., .5]]))
        self.assertEqual(float(fc_l1_penalty(head.fc.weight, 'weight').detach()), 8.)
        penalty = fc_l1_penalty(head.fc.weight, 'delta')
        self.assertEqual(float(penalty.detach()), 3.)
        (1e-4 * penalty).backward()
        expected = 1e-4 * torch.tensor([[-1., 1., 0.], [1., -1., 0.]])
        torch.testing.assert_close(head.fc.weight.grad, expected)
        self.assertIsNone(head.fc.bias.grad)
        self.assertTrue(all(p.grad is None for p in head.branches.parameters()))

    def test_disabled_and_initialization_preserve_backbone_and_rng(self):
        model = fixture.ToyModel()
        before = copy.deepcopy(model.state_dict())
        rng = torch.get_rng_state().clone()
        disabled = CNNAuxiliaryLoss(arguments('--cnn-mode', 'none'))
        disabled.attach(model)
        self.assertFalse(hasattr(model, 'cnn_branch'))
        self.assertEqual(disabled.checkpoint_fields(), {})
        enabled = CNNAuxiliaryLoss(arguments())
        enabled.attach(model)
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
        for key in before:
            torch.testing.assert_close(before[key], model.state_dict()[key], rtol=0, atol=0)

    def test_original_ca_outputs_and_gradients_unchanged_with_branch_attached(self):
        torch.manual_seed(24)
        baseline = fixture.ToyModel()
        model = copy.deepcopy(baseline)
        CNNAuxiliaryLoss(arguments()).attach(model)
        x, lengths = torch.randn(2, 17, 4), torch.tensor([8, 17])
        base_outputs = baseline(x, None, [], lengths)
        outputs = model(x, None, [], lengths, return_visual_features=True)
        self.assertEqual(len(model(x, None, [], lengths)), 3)
        for actual, expected in zip(outputs[:3], base_outputs):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for current, out in ((baseline, base_outputs), (model, outputs)):
            (out[1].square().mean() + out[2].square().mean()).backward()
        for key, parameter in baseline.named_parameters():
            torch.testing.assert_close(parameter.grad, dict(model.named_parameters())[key].grad, rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in model.cnn_branch.parameters()))

    def test_cnn_loss_only_reaches_shared_encoder_and_new_head(self):
        torch.manual_seed(42)
        model = fixture.ToyModel()
        auxiliary = CNNAuxiliaryLoss(arguments('--cnn-loss-weight', '.3', '--cnn-l1-weight', '.02'))
        auxiliary.attach(model)
        lengths = torch.tensor([9, 17])
        outputs = model(torch.randn(2, 17, 4), None, [], lengths, return_visual_features=True)
        labels = torch.tensor([[1., 0.], [0., 1.]])
        loss, stats = auxiliary(model, outputs[3], lengths, labels)
        head_output = model.cnn_branch(outputs[3], lengths)
        ce = F.cross_entropy(head_output['video_logits'], torch.tensor([0, 1]))
        expected = .3 * ce + .02 * fc_l1_penalty(model.cnn_branch.fc.weight)
        torch.testing.assert_close(loss, expected)
        self.assertAlmostEqual(stats['weighted_cnn_video'], .3 * stats['loss_cnn_video'], places=6)
        self.assertAlmostEqual(stats['weighted_cnn_l1'], .02 * stats['loss_cnn_l1'], places=6)
        loss.backward()
        for name, p in model.named_parameters():
            if name.startswith(('encoder.', 'cnn_branch.')):
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(torch.isfinite(p.grad).all(), name)
                self.assertGreater(float(p.grad.abs().sum()), 0, name)
            else:
                self.assertIsNone(p.grad, name)

    def test_config_and_checkpoint_guards(self):
        for flags in (['--cnn-l1-weight', '-1'], ['--cnn-l1-weight', 'nan'],
                      ['--cnn-loss-weight', '0'], ['--cnn-kernel-sizes', '2', '2'],
                      ['--cnn-channels-per-branch', '0']):
            with self.assertRaises(ValueError):
                CNNAuxiliaryLoss(arguments(*flags))
        enabled = CNNAuxiliaryLoss(arguments())
        enabled.validate_checkpoint(enabled.checkpoint_fields())
        disabled = CNNAuxiliaryLoss(arguments('--cnn-mode', 'none'))
        disabled.validate_checkpoint({})
        for config, checkpoint in ((disabled, enabled.checkpoint_fields()), (enabled, {}),
                                   (CNNAuxiliaryLoss(arguments('--cnn-l1-weight', '0')), enabled.checkpoint_fields())):
            with self.assertRaisesRegex(ValueError, 'configuration differs'):
                config.validate_checkpoint(checkpoint)


if __name__ == "__main__":
    unittest.main()
