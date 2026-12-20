import ast
import contextlib
import io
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
from experiments.cnn_l1_branch.config import training_parser, validate_args
from experiments.cnn_l1_branch.engine import load_checkpoint, setup_seed, train
from experiments.cnn_l1_branch.reference import reference_loss
from experiments.cnn_l1_branch.tests.fixtures import ToyDataset, ToyModel


def original_training_functions():
    # Execute the source functions themselves without importing CLIP/torchvision.
    from utils.tools import get_batch_label, get_prompt_text
    source = ROOT / 'src/ucf_train.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
             and n.name in ('CLAS2', 'CLASM', 'train')]
    env = dict(torch=torch, F=F, np=np, MultiStepLR=torch.optim.lr_scheduler.MultiStepLR,
               get_batch_label=get_batch_label, get_prompt_text=get_prompt_text)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), env)
    return env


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

    def test_reference_losses_match_original_source_values_and_gradients(self):
        env = original_training_functions()
        for saturated in (False, True):
            torch.manual_seed(45)
            tensors = [torch.randn(14, 4, requires_grad=True), torch.randn(4, 256, 1, requires_grad=True),
                       torch.randn(4, 256, 14, requires_grad=True)]
            labels = F.one_hot(torch.tensor([0, 1, 13, 0]), 14).float()
            lengths = torch.tensor([256, 24, 9, 1])
            text, c, a = tensors
            if saturated:
                with torch.no_grad():
                    c.fill_(-1000)
                    c[0].fill_(1000)
            actual, stats = reference_loss(text, c, a, labels, lengths)
            expected = env['CLAS2'](c, labels, lengths, 'cpu')
            expected = expected + env['CLASM'](a, labels, lengths, 'cpu')
            text_loss = torch.zeros(1)
            normal = text[0] / text[0].norm(dim=-1, keepdim=True)
            for row in text[1:]:
                text_loss += (normal @ (row / row.norm(dim=-1, keepdim=True))).abs()
            expected = expected + text_loss / 13 * .1
            self.assertEqual(set(stats), {'loss_c', 'loss_a', 'loss_text'})
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            ga = torch.autograd.grad(actual, tensors, retain_graph=True)
            gb = torch.autograd.grad(expected, tensors)
            for actual_grad, expected_grad in zip(ga, gb):
                torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)

    def test_only_original_reference_is_accepted(self):
        args = arguments('unused')
        self.assertEqual(args.reference, 'original')
        args.reference = 'temporal_a'
        with self.assertRaisesRegex(ValueError, 'reference=original'):
            validate_args(args)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            arguments('unused', '--reference', 'temporal_a')
        with self.assertRaisesRegex(ValueError, 'original VadCLIP'):
            reference_loss(None, None, None, None, None, reference='temporal_a')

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
            self.assertIn('reference=original', log)
            self.assertIn('temporal_tv=False', log)
            self.assertNotIn('loss_smooth_a=', log)
            self.assertEqual(expected['config']['reference'], 'original')
            model = ToyModel()
            CNNAuxiliaryLoss(args).attach(model)
            model.load_state_dict(expected['model_state_dict'], strict=True)
            with self.assertRaises(FileExistsError):
                self.run_training(root / 'full')
            with self.assertRaisesRegex(ValueError, 'configuration differs'):
                self.run_training(root / 'resumed', '--resume', str(root / 'resumed/last.pt'),
                                  '--max-epoch', '3', '--cnn-l1-weight', '0')

    def test_legacy_temporal_a_checkpoint_loads_but_cannot_resume_as_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, saved, _ = self.run_training(root, '--max-epoch', '1')
            saved['config']['reference'] = 'temporal_a'
            torch.save(saved, root / 'last.pt')
            legacy = load_checkpoint(root / 'last.pt')
            self.assertEqual(legacy['config']['reference'], 'temporal_a')
            model = ToyModel()
            CNNAuxiliaryLoss(arguments(root)).attach(model)
            model.load_state_dict(legacy['model_state_dict'], strict=True)
            with self.assertRaisesRegex(ValueError, 'configuration differs.*reference'):
                self.run_training(root, '--resume', str(root / 'last.pt'))

    def test_control_has_no_cnn_parameters_or_cnn_loss(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, saved, _ = self.run_training(root / 'control', '--cnn-mode', 'none')
            self.assertEqual(saved['cnn_branch_config'], {'enabled': False})
            self.assertFalse(any(name.startswith('cnn_branch.') for name in saved['model_state_dict']))
            self.assertNotIn('loss_cnn_video', (root / 'control/train.log').read_text(encoding='utf-8'))

    def test_legacy_baseline_resume_defaults_new_temporal_objective_to_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, expected, _ = self.run_training(root / 'full')
            _, _, old, _ = self.run_training(root / 'legacy', '--max-epoch', '1')
            old['config'].pop('cnn_temporal_weight')
            old['config'].pop('cnn_area_weight')
            torch.save(old, root / 'legacy/last.pt')
            _, _, resumed, _ = self.run_training(root / 'legacy', '--resume', str(root / 'legacy/last.pt'))
            for key, value in expected['model_state_dict'].items():
                torch.testing.assert_close(value, resumed['model_state_dict'][key], rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, 'configuration differs'):
                self.run_training(root / 'legacy', '--resume', str(root / 'legacy/last.pt'),
                                  '--max-epoch', '3', '--cnn-temporal-weight', '.1')

    def test_enabled_temporal_loss_is_logged_saved_and_exactly_resumable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            flags = ('--cnn-temporal-weight', '.1', '--cnn-area-weight', '.1')
            _, _, expected, _ = self.run_training(root / 'full', *flags)
            self.run_training(root / 'resumed', *flags, '--max-epoch', '1')
            _, _, resumed, _ = self.run_training(root / 'resumed', *flags,
                                                '--resume', str(root / 'resumed/last.pt'))
            for key, value in expected['model_state_dict'].items():
                torch.testing.assert_close(value, resumed['model_state_dict'][key], rtol=0, atol=0)
            self.assertTrue(expected['cnn_branch_config']['temporal_objective']['enabled'])
            text = (root / 'full/train.log').read_text(encoding='utf-8')
            for token in ('weighted_cnn_temporal=', 'loss_cnn_temporal_area=', 'cnn_abnormal_fraction_above_05='):
                self.assertIn(token, text)

    def test_control_updates_and_best_reload_match_actual_original_trainer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def evaluator():
                aucs = iter([.7, .6])

                def evaluate(model, *unused):
                    model.eval()  # Same mode transition as the real original evaluator.
                    return next(aucs), .1
                return evaluate

            # Evaluation is enabled to cover the original epoch-end reload policy.
            args = arguments(root / 'new_evaluated', '--cnn-mode', 'none', '--batch-size', '64')
            args.skip_eval = False
            setup_seed(431)
            model = ToyModel()
            loaders = [DataLoader(ToyDataset(value, 704), batch_size=64, shuffle=True, drop_last=True)
                       for value in (True, False)]
            label_map = {'Normal': 'normal', 'Abnormal': 'abnormal'}
            with contextlib.redirect_stdout(io.StringIO()):
                train(model, *loaders, args, label_map, 'cpu', evaluate=evaluator())
            control = load_checkpoint(root / 'new_evaluated/last.pt')
            current = load_checkpoint(root / 'new_evaluated/current.pt')

            env = original_training_functions()
            env['test'] = evaluator()
            np.save(root / 'gt.npy', np.zeros(1))
            args.gt_path = args.gt_segment_path = args.gt_label_path = str(root / 'gt.npy')
            args.use_checkpoint = False
            args.model_path = str(root / 'reference.pth')
            args.checkpoint_path = str(root / 'reference_ckpt.pth')
            setup_seed(431)
            model = ToyModel()
            loaders = [DataLoader(ToyDataset(value, 704), batch_size=64, shuffle=True, drop_last=True)
                       for value in (True, False)]
            (root / 'model').mkdir()
            with contextlib.chdir(root), contextlib.redirect_stdout(io.StringIO()):
                env['train'](model, *loaders, [], args, label_map, 'cpu')
            original = torch.load(args.model_path, weights_only=True)
            original_current = torch.load(root / 'model/model_cur.pth', weights_only=True)
            for name, value in original.items():
                torch.testing.assert_close(value, control['model_state_dict'][name], rtol=0, atol=0)
                torch.testing.assert_close(original_current[name], current['model_state_dict'][name], rtol=0, atol=0)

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

    def test_cli_help_is_independent_and_kaggle_commands_parse(self):
        parser = training_parser()
        for script in ('train.py', 'evaluate.py', 'evaluate_train.py', 'evaluate_selection.py',
                       'export_video_features.py', 'probe_selected_features.py'):
            result = subprocess.run([sys.executable, '-B', str(ROOT / 'experiments/cnn_l1_branch' / script), '--help'],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn('--finetune-margin', result.stdout)
        from experiments.cnn_l1_branch.evaluate import build_parser
        from experiments.cnn_l1_branch.evaluate_train import build_parser as training_eval_parser
        from experiments.cnn_l1_branch.evaluate_selection import build_parser as selection_parser
        from experiments.cnn_l1_branch.export_video_features import build_parser as export_parser
        from experiments.cnn_l1_branch.probe_selected_features import build_parser as probe_parser
        parsers = {'train.py': parser, 'evaluate.py': build_parser(), 'evaluate_train.py': training_eval_parser(),
                   'evaluate_selection.py': selection_parser(),
                   'export_video_features.py': export_parser(), 'probe_selected_features.py': probe_parser()}
        path = Path(__file__).parent / 'fixtures' / 'kaggle_commands.txt'
        blocks = path.read_text(encoding='utf-8').strip().split('\n\n')
        self.assertEqual(len(blocks), 9)
        for block in blocks:
            command = shlex.split(block.replace('\\\n', ' ').split('&&', 1)[1])
            target = parsers[Path(command[2]).name]
            target.parse_args(command[3:])


if __name__ == '__main__':
    unittest.main()
