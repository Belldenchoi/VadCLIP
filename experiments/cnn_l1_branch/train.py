"""Entry point for the standalone multiscale CNN + L1 experiment."""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.cnn_l1_branch.config import LABEL_MAP, training_parser, validate_args


def main():
    args = training_parser().parse_args()
    validate_args(args)
    from experiments.cnn_l1_branch import bootstrap
    from experiments.cnn_l1_branch.branch import CNNAuxiliaryLoss
    from experiments.cnn_l1_branch.engine import setup_seed, train
    from experiments.cnn_l1_branch.runtime import build_model, ca_evaluator, evaluation_data
    import torch
    from torch.utils.data import DataLoader
    from utils.dataset import UCFDataset
    CNNAuxiliaryLoss(args)
    if not torch.cuda.is_available():
        raise RuntimeError('Original VadCLIP LGT requires CUDA; select a Kaggle GPU runtime')
    for path in (args.train_list, args.test_list, args.gt_path, args.gt_segment_path, args.gt_label_path):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError(f'Output already exists: {output}; choose a new output-dir')
    setup_seed(args.seed)
    normal = UCFDataset(args.visual_length, args.train_list, False, LABEL_MAP, True)
    abnormal = UCFDataset(args.visual_length, args.train_list, False, LABEL_MAP, False)
    loaders = [DataLoader(data, batch_size=args.batch_size, shuffle=True, drop_last=True,
                          num_workers=args.num_workers) for data in (normal, abnormal)]
    if min(map(len, loaders)) < 1:
        raise ValueError('Both training groups need at least one full batch')
    evaluate = None
    if not args.skip_eval:
        test_loader, gt = evaluation_data(args)
        evaluate = ca_evaluator(args, test_loader, gt, 'cuda')
    model = build_model(vars(args), 'cuda')
    print(f'CNN/L1: {len(normal)} normal + {len(abnormal)} abnormal views; output={output}', flush=True)
    train(model, *loaders, args, LABEL_MAP, 'cuda', evaluate=evaluate)


if __name__ == '__main__':
    main()
