import json
from pathlib import Path
import sys
import unittest

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, SubsetRandomSampler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.cnn_l1_branch.branch import MultiscaleCNNBranch
from experiments.cnn_l1_branch.evaluate_train import classification_metrics, evaluate_training_cnn


class TrainingViews(Dataset):
    def __init__(self, values=(-2., 1., 2., -1., -3.), labels=('Normal', 'Normal', 'Arson', 'Arson', 'Normal')):
        self.values, self.labels = values, labels

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        # Padded values must not determine the CNN max response.
        features = torch.full((3, 1), 1000.)
        features[0, 0] = self.values[index]
        return features, self.labels[index], 1


class CNNOnlyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(1, 1)
        self.cnn_branch = MultiscaleCNNBranch(1, (1,), 1)
        self.c_head = nn.Linear(1, 1)
        self.a_head = nn.Linear(1, 2)
        self.encode_calls = 0
        with torch.no_grad():
            self.encoder.weight.fill_(1)
            self.encoder.bias.zero_()
            self.cnn_branch.branches[0].weight.fill_(1)
            self.cnn_branch.branches[0].bias.zero_()
            self.cnn_branch.fc.weight.copy_(torch.tensor([[0.], [1.]]))
            self.cnn_branch.fc.bias.zero_()

    def encode_video(self, features, padding_mask, lengths):
        self.encode_calls += 1
        self.assert_eval = not self.training and not torch.is_grad_enabled()
        return self.encoder(features)

    def forward(self, *args, **kwargs):
        raise AssertionError('CNN training evaluation must not run C/A or text forward')


class TrainingEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_accuracy_is_sample_weighted_and_includes_partial_last_batch(self):
        model = CNNOnlyModel()
        metrics = evaluate_training_cnn(model, DataLoader(TrainingViews(), batch_size=2), 'cpu')
        self.assertEqual(metrics['views'], 5)
        self.assertEqual(metrics['correct'], 3)
        self.assertEqual(metrics['accuracy_percent'], 60.)
        self.assertEqual(metrics['confusion_matrix'], [[2, 1], [1, 1]])
        self.assertAlmostEqual(metrics['normal_accuracy_percent'], 200/3)
        self.assertEqual(metrics['abnormal_accuracy_percent'], 50.)
        self.assertAlmostEqual(metrics['balanced_accuracy_percent'], (200/3 + 50)/2)
        self.assertEqual(metrics['abnormal_precision_percent'], 50.)
        self.assertEqual(metrics['abnormal_recall_percent'], 50.)
        self.assertEqual(metrics['abnormal_f1_percent'], 50.)
        logits = torch.stack([torch.zeros(5), torch.tensor([-2., 1., 2., -1., -3.])], -1)
        expected_ce = F.cross_entropy(logits, torch.tensor([0, 0, 1, 1, 0]))
        self.assertAlmostEqual(metrics['video_ce_mean'], float(expected_ce), places=6)
        self.assertEqual(model.encode_calls, 3)
        self.assertTrue(model.assert_eval)
        json.dumps(metrics, allow_nan=False)

    def test_inference_preserves_parameters_gradients_and_nested_modes(self):
        model = CNNOnlyModel()
        model.train()
        model.cnn_branch.branches[0].eval()
        model.c_head.eval()
        modes = {name: module.training for name, module in model.named_modules()}
        weights = {name: value.detach().clone() for name, value in model.state_dict().items()}
        evaluate_training_cnn(model, DataLoader(TrainingViews(), batch_size=4), 'cpu')
        self.assertEqual(modes, {name: module.training for name, module in model.named_modules()})
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, weights[name], rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_incomplete_loader_and_control_without_cnn_are_rejected(self):
        model = CNNOnlyModel()
        views = TrainingViews()
        with self.assertRaisesRegex(ValueError, 'drop_last=False'):
            evaluate_training_cnn(model, DataLoader(views, batch_size=2, drop_last=True), 'cpu')
        with self.assertRaisesRegex(ValueError, 'contains 5'):
            evaluate_training_cnn(model, DataLoader(views, batch_size=2,
                sampler=SubsetRandomSampler([0, 1])), 'cpu')
        with self.assertRaisesRegex(ValueError, 'no CNN classifier'):
            evaluate_training_cnn(nn.Linear(1, 2), DataLoader(views), 'cpu')

    def test_empty_set_and_absent_class_metrics_are_explicit(self):
        with self.assertRaisesRegex(ValueError, 'No training views'):
            evaluate_training_cnn(CNNOnlyModel(), DataLoader(TrainingViews((), ())), 'cpu')
        metrics = classification_metrics([[3, 0], [0, 0]], 0.)
        self.assertEqual(metrics['accuracy_percent'], 100.)
        self.assertIsNone(metrics['abnormal_accuracy_percent'])
        self.assertIsNone(metrics['balanced_accuracy_percent'])
        self.assertIsNone(metrics['abnormal_precision_percent'])
        json.dumps(metrics, allow_nan=False)

    def test_argmax_tie_uses_the_same_normal_class_as_training(self):
        metrics = evaluate_training_cnn(CNNOnlyModel(), DataLoader(TrainingViews((0.,), ('Normal',))), 'cpu')
        self.assertEqual(metrics['confusion_matrix'], [[1, 0], [0, 0]])


if __name__ == '__main__':
    unittest.main()
