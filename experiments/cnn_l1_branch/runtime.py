"""Lazy original-model/data/evaluator imports; no CLIP download for --help/tests."""
from argparse import Namespace

from . import bootstrap
from .branch import CNNAuxiliaryLoss


def build_model(config, device):
    from model import CLIPVAD
    args = Namespace(**config)
    model = CLIPVAD(args.classes_num, args.embed_dim, args.visual_length,
                    args.visual_width, args.visual_head, args.visual_layers,
                    args.attn_window, args.prompt_prefix, args.prompt_postfix, device)
    CNNAuxiliaryLoss(args).attach(model)
    return model.to(device)


def evaluation_data(args):
    import numpy as np
    from torch.utils.data import DataLoader
    from utils.dataset import UCFDataset
    from .config import LABEL_MAP
    loader = DataLoader(UCFDataset(args.visual_length, args.test_list, True, LABEL_MAP),
                        batch_size=1, shuffle=False, num_workers=args.num_workers)
    return loader, (np.load(args.gt_path), np.load(args.gt_segment_path, allow_pickle=True),
                    np.load(args.gt_label_path, allow_pickle=True))


def ca_evaluator(args, loader, ground_truth, device):
    # Reuse the unchanged raw-score C/A evaluator, including repeat-16 and mAP.
    from experiments.topk_variants.test_ucf import test
    from utils.tools import get_prompt_text
    from .config import LABEL_MAP
    prompt_text = get_prompt_text(LABEL_MAP)

    def evaluate(model, logger):
        return test(model, loader, args.visual_length, prompt_text, *ground_truth,
                    device, logger=logger)
    return evaluate
