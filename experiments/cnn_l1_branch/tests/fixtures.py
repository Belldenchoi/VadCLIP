"""Original C/A forward on a small encoder, without CLIP/torchvision imports."""
import ast
from pathlib import Path

import torch
from torch.utils.data import Dataset

source = Path(__file__).resolve().parents[3] / 'src/model.py'
tree = ast.parse(source.read_text(encoding='utf-8'))
nodes = [node for cls in tree.body if isinstance(cls, ast.ClassDef) and cls.name == 'CLIPVAD'
         for node in cls.body if isinstance(node, ast.FunctionDef)
         and node.name in ('forward', 'encode_c_features')]
env = {'torch': torch}
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), env)


class ToyModel(torch.nn.Module):
    forward = env['forward']
    encode_c_features = env['encode_c_features']

    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Linear(4, 4)
        self.classifier = torch.nn.Linear(4, 1)
        self.mlp1 = torch.nn.Linear(4, 4)
        self.mlp2 = torch.nn.Linear(4, 4)
        self.texts = torch.nn.Parameter(torch.randn(2, 4))

    def encode_video(self, visual, padding_mask, lengths):
        return self.encoder(visual)

    def encode_textprompt(self, text):
        return self.texts


class ToyDataset(Dataset):
    def __init__(self, normal, count=4):
        self.normal, self.count = normal, count

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        generator = torch.Generator().manual_seed(index + (0 if self.normal else 1000))
        x = torch.randn(17, 4, generator=generator) + (0 if self.normal else 1)
        return x, 'Normal' if self.normal else 'Abnormal', 17
