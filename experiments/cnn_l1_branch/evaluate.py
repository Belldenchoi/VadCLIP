"""Evaluate original C/A scores from a standalone CNN/L1 checkpoint."""
import argparse
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--test-list')
    p.add_argument('--gt-path')
    p.add_argument('--gt-segment-path')
    p.add_argument('--gt-label-path')
    p.add_argument('--log-path')
    return p


def main():
    cli = build_parser().parse_args()
    from experiments.cnn_l1_branch import bootstrap
    from experiments.cnn_l1_branch.engine import load_checkpoint
    from experiments.cnn_l1_branch.runtime import build_model, ca_evaluator, evaluation_data
    from experiments.topk_variants.training_log import TrainingLogger
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Original VadCLIP LGT requires CUDA; select a Kaggle GPU runtime')
    saved = load_checkpoint(cli.checkpoint)
    config = saved['config'].copy()
    for name in ('test_list', 'gt_path', 'gt_segment_path', 'gt_label_path'):
        if getattr(cli, name) is not None:
            config[name] = getattr(cli, name)
    args = argparse.Namespace(**config)
    model = build_model(config, 'cuda')
    model.load_state_dict(saved['model_state_dict'], strict=True)
    loader, gt = evaluation_data(args)
    logger = TrainingLogger(cli.log_path or str(Path(cli.checkpoint).with_suffix('.evaluate.log')))
    logger.log(f'experiment=cnn_l1_branch checkpoint={cli.checkpoint} kind={saved["kind"]} '
               f'epoch={saved["epoch"]} training_reference={config.get("reference", "unknown")}')
    ca_evaluator(args, loader, gt, 'cuda')(model, logger)


if __name__ == '__main__':
    main()
