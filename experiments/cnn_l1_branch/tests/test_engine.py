import ast
import contextlib
import io
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.cnn_l1_branch.branch import CNNAuxiliaryLoss
from experiments.cnn_l1_branch.config import training_parser
from experiments.cnn_l1_branch.engine import load_checkpoint, setup_seed, train
from experiments.cnn_l1_branch.reference import reference_loss
from experiments.cnn_l1_branch.tests.fixtures import ToyDataset, ToyModel
from experiments.topk_variants.topk_pooling import (
    video_topk_size, topk_pool, temporal_segment_pool, smooth_temporal_scores)
from experiments.topk_variants.temporal_smoothness import a_branch_temporal_smoothness


def arguments(output, *extra):
    return training_parser().parse_args([
        '--output-dir', str(output), '--visual-width', '4', '--embed-dim', '4', '--classes-num', '2',
        '--cnn-kernel-sizes', '2', '3', '--cnn-channels-per-branch', '2',
        '--batch-size', '2', '--max-epoch', '2', '--skip-eval', '--scheduler-milestones', '1', *extra])


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def run_training(self, output, *extra, count=4, evaluate=None):
        args = arguments(output, *extra)
        setup_seed(431)
        model = ToyModel()
        loaders = [DataLoader(ToyDataset(value, count), batch_size=args.batch_size,
                              shuffle=True, drop_last=True) for value in (True, False)]
        with contextlib.redirect_stdout(io.StringIO()):
            selected = train(model, *loaders, args, {'Normal': 'normal', 'Abnormal': 'abnormal'},
                             'cpu', evaluate=evaluate)
        return args, model, load_checkpoint(output / 'last.pt'), selected

    def test_reference_losses_match_existing_ca_values_and_gradients(self):
        source = ROOT / 'experiments/topk_variants/train_ucf.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in ('CLAS2', 'CLASM', 'resolve_pool_k')]
        env = dict(torch=torch, F=F, video_topk_size=video_topk_size, topk_pool=topk_pool,
                   temporal_segment_pool=temporal_segment_pool, smooth_temporal_scores=smooth_temporal_scores)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), env)
        for reference in ('original', 'temporal_a'):
            torch.manual_seed(45)
            tensors = [torch.randn(3, 4, requires_grad=True), torch.randn(4, 33, 1, requires_grad=True),
                       torch.randn(4, 33, 3, requires_grad=True)]
            labels = torch.tensor([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
            lengths = torch.tensor([33, 24, 9, 1])
            text, c, a = tensors
            actual, _ = reference_loss(text, c, a, labels, lengths, reference)
            expected = env['CLAS2'](c, labels, lengths, 'cpu', pooling='mean')
            expected = expected + env['CLASM'](a, labels, lengths, 'cpu', pooling='mean',
                temporal_segment=reference == 'temporal_a',
                temporal_smoothing_kernel=3 if reference == 'temporal_a' else 1)
            text_loss = torch.zeros(1)
            normal = text[0] / text[0].norm(dim=-1, keepdim=True)
            for row in text[1:]:
                text_loss += (normal @ (row / row.norm(dim=-1, keepdim=True))).abs()
            expected = expected + text_loss / 2 * .1
            if reference == 'temporal_a':
                expected = expected + .05 * a_branch_temporal_smoothness(a, lengths)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            ga = torch.autograd.grad(actual, tensors, retain_graph=True)
            gb = torch.autograd.grad(expected, tensors)
            for actual_grad, expected_grad in zip(ga, gb):
                torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)

    def test_standalone_training_logging_checkpoint_and_exact_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args, _, expected, selected = self.run_training(root / 'full')
            self.run_training(root / 'resumed', '--max-epoch', '1')
            _, _, resumed, _ = self.run_training(root / 'resumed', '--resume', str(root / 'resumed/last.pt'))
            self.assertEqual(selected.name, 'last.pt')
            self.assertEqual(expected['epoch'], 2)
            self.assertEqual(expected['cnn_branch_config']['l1_target'], 'delta')
            for key, value in expected['model_state_dict'].items():
                torch.testing.assert_close(value, resumed['model_state_dict'][key], rtol=0, atol=0)
            for key, state in expected['optimizer_state_dict']['state'].items():
                for name, value in state.items():
                    torch.testing.assert_close(value, resumed['optimizer_state_dict']['state'][key][name], rtol=0, atol=0)
            log = (root / 'full/train.log').read_text(encoding='utf-8')
            for token in ('avg_loss_cnn_video=', 'avg_weighted_cnn_video=', 'avg_loss_cnn_l1=', 'avg_weighted_cnn_l1='):
                self.assertIn(token, log)
            model = ToyModel()
            CNNAuxiliaryLoss(args).attach(model)
            model.load_state_dict(expected['model_state_dict'], strict=True)
            with self.assertRaises(FileExistsError):
                self.run_training(root / 'full')
            with self.assertRaisesRegex(ValueError, 'configuration differs'):
                self.run_training(root / 'resumed', '--resume', str(root / 'resumed/last.pt'),
                                  '--max-epoch', '3', '--cnn-l1-weight', '0')

    def test_control_has_no_cnn_parameters_or_cnn_loss(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, saved, _ = self.run_training(root / 'control', '--cnn-mode', 'none')
            self.assertEqual(saved['cnn_branch_config'], {'enabled': False})
            self.assertFalse(any(name.startswith('cnn_branch.') for name in saved['model_state_dict']))
            self.assertNotIn('loss_cnn_video', (root / 'control/train.log').read_text(encoding='utf-8'))

    def test_control_optimizer_updates_match_actual_temporal_a_trainer(self):
        # Read-only legacy fixture executes the actual reference trainer functions.
        source = ROOT / 'experiments/topk_variants/tests/test_snippet_pca_loss.py'
        spec = importlib.util.spec_from_file_location('reference_training_fixture', source)
        legacy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(legacy)
        legacy.TrainerIntegrationTests.setUpClass()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _, _, control, _ = self.run_training(root / 'new', '--cnn-mode', 'none')
                np.save(root / 'gt.npy', np.zeros(1))
                args = legacy.parser.parse_args([
                    '--skip-eval', '--visual-width', '4', '--max-epoch', '2', '--batch-size', '2',
                    '--temporal-segment-topk', '--temporal-segment-start-epoch', '1',
                    '--temporal-smoothing-kernel', '3', '--temporal-smoothness-branch', 'a',
                    '--temporal-smoothness-start-epoch', '1', '--a-temporal-smoothness-weight', '.05',
                    '--model-path', str(root / 'reference.pth'),
                    '--checkpoint-path', str(root / 'reference_ckpt.pth'),
                    '--log-path', str(root / 'reference.log')])
                args.gt_path = args.gt_segment_path = args.gt_label_path = str(root / 'gt.npy')
                args.scheduler_milestones = [1]
                setup_seed(431)
                model = ToyModel()
                loaders = [DataLoader(ToyDataset(value), batch_size=2, shuffle=True) for value in (True, False)]
                with contextlib.redirect_stdout(io.StringIO()):
                    legacy.TrainerIntegrationTests.train(model, *loaders, [], args,
                        {'Normal': 'normal', 'Abnormal': 'abnormal'}, 'cpu')
                original = torch.load(args.model_path, weights_only=True)
                for name, value in original.items():
                    torch.testing.assert_close(value, control['model_state_dict'][name], rtol=0, atol=0)
        finally:
            legacy.TrainerIntegrationTests.tearDownClass()

    def test_best_selection_and_epoch_reload_keep_the_entire_cnn(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = arguments(root, '--batch-size', '64')
            args.skip_eval = False
            aucs = iter([.7, .6])
            model = ToyModel()
            loaders = [DataLoader(ToyDataset(value, 704), batch_size=64) for value in (True, False)]
            with contextlib.redirect_stdout(io.StringIO()):
                chosen = train(model, *loaders, args, {'Normal': 'normal', 'Abnormal': 'abnormal'},
                               'cpu', evaluate=lambda *a: (next(aucs), .1))
            self.assertEqual(chosen.name, 'best.pt')
            best, last = load_checkpoint(chosen), load_checkpoint(root / 'last.pt')
            self.assertEqual(best['epoch'], 1)
            self.assertEqual(last['epoch'], 2)
            self.assertTrue(best['cnn_branch_config']['enabled'])
            for key, value in best['model_state_dict'].items():
                torch.testing.assert_close(value, last['model_state_dict'][key], rtol=0, atol=0)

    def test_cli_help_is_independent_and_documented_commands_parse(self):
        parser = training_parser()
        for script in ('train.py', 'evaluate.py', 'evaluate_train.py'):
            result = subprocess.run([sys.executable, '-B', str(ROOT / 'experiments/cnn_l1_branch' / script), '--help'],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn('--finetune-margin', result.stdout)
        from experiments.cnn_l1_branch.evaluate import build_parser
        from experiments.cnn_l1_branch.evaluate_train import build_parser as training_eval_parser
        parsers = {'train.py': parser, 'evaluate.py': build_parser(), 'evaluate_train.py': training_eval_parser()}
        doc = (ROOT / 'experiments/cnn_l1_branch/README.md').read_text(encoding='utf-8')
        for block in doc.split('```python')[1:]:
            command = shlex.split(block.split('```', 1)[0].replace('\\\n', ' ').split('&&', 1)[1])
            target = parsers[Path(command[2]).name]
            target.parse_args(command[3:])


if __name__ == '__main__':
    unittest.main()
