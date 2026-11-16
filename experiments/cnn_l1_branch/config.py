"""CLI/configuration owned only by the CNN + L1 experiment."""
import argparse
import math

LABEL_MAP = dict(zip(
    ('Normal', 'Abuse', 'Arrest', 'Arson', 'Assault', 'Burglary', 'Explosion',
     'Fighting', 'RoadAccidents', 'Robbery', 'Shooting', 'Shoplifting', 'Stealing', 'Vandalism'),
    ('normal', 'abuse', 'arrest', 'arson', 'assault', 'burglary', 'explosion',
     'fighting', 'roadAccidents', 'robbery', 'shooting', 'shoplifting', 'stealing', 'vandalism')))


def training_parser():
    p = argparse.ArgumentParser(description='VadCLIP C/A + independent multiscale CNN + FC L1')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--resume', help='last.pt from this experiment')
    p.add_argument('--reference', choices=('original',), default='original',
                   help='Full original VadCLIP C/A losses; Temporal-A is not supported here')
    p.add_argument('--cnn-mode', choices=('multiscale', 'none'), default='multiscale')
    p.add_argument('--cnn-kernel-sizes', type=int, nargs='+', default=list(range(2, 10)))
    p.add_argument('--cnn-channels-per-branch', type=int, default=32)
    p.add_argument('--cnn-activation', choices=('none', 'gelu'), default='none')
    p.add_argument('--cnn-loss-weight', type=float, default=1.)
    p.add_argument('--cnn-l1-weight', type=float, default=1e-4)
    p.add_argument('--cnn-l1-target', choices=('delta', 'weight'), default='delta')
    p.add_argument('--cnn-temporal-weight', type=float, default=0.,
                   help='Opt-in CNN temporal objective; 0 preserves the previous CNN/L1 method')
    p.add_argument('--cnn-area-weight', type=float, default=.1,
                   help='Area cost inside the CNN temporal objective; 0 gives the MIL-only control')
    p.add_argument('--seed', type=int, default=234)
    p.add_argument('--batch-size', type=int, default=64, help='Per group: 64 normal + 64 abnormal')
    p.add_argument('--max-epoch', type=int, default=10)
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--scheduler-milestones', type=int, nargs='+', default=[4, 8])
    p.add_argument('--scheduler-rate', type=float, default=.1)
    p.add_argument('--amp', action='store_true')
    p.add_argument('--gradient-accumulation-steps', type=int, default=1)
    p.add_argument('--skip-eval', action='store_true', help='Smoke/train-only run, no test selection')
    p.add_argument('--log-interval', type=int, default=10)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--visual-length', type=int, default=256)
    p.add_argument('--visual-width', type=int, default=512)
    p.add_argument('--visual-head', type=int, default=1)
    p.add_argument('--visual-layers', type=int, default=2)
    p.add_argument('--embed-dim', type=int, default=512)
    p.add_argument('--attn-window', type=int, default=8)
    p.add_argument('--prompt-prefix', type=int, default=10)
    p.add_argument('--prompt-postfix', type=int, default=10)
    p.add_argument('--classes-num', type=int, default=14)
    p.add_argument('--train-list', default='list/ucf_CLIP_rgb.csv')
    p.add_argument('--test-list', default='list/ucf_CLIP_rgbtest.csv')
    p.add_argument('--gt-path', default='list/gt_ucf.npy')
    p.add_argument('--gt-segment-path', default='list/gt_segment_ucf.npy')
    p.add_argument('--gt-label-path', default='list/gt_label_ucf.npy')
    return p


def validate_args(args):
    if args.reference != 'original':
        raise ValueError('CNN/L1 training requires reference=original; start a new original-model run')
    temporal_weight = getattr(args, 'cnn_temporal_weight', 0.)
    area_weight = getattr(args, 'cnn_area_weight', .1)
    if any(not math.isfinite(value) or value < 0 for value in (temporal_weight, area_weight)):
        raise ValueError('CNN temporal and area weights must be finite and nonnegative')
    if temporal_weight > 0 and args.cnn_mode != 'multiscale':
        raise ValueError('CNN temporal supervision requires --cnn-mode multiscale')
    for name in ('batch_size', 'max_epoch', 'gradient_accumulation_steps', 'log_interval',
                 'visual_length', 'visual_width', 'visual_head', 'visual_layers',
                 'embed_dim', 'attn_window', 'classes_num'):
        if getattr(args, name) < 1:
            raise ValueError(f'{name} must be positive')
    if args.num_workers < 0 or args.prompt_prefix < 0 or args.prompt_postfix < 0:
        raise ValueError('Worker count and prompt lengths must be nonnegative')
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError('Learning rate must be finite and positive')
    if not math.isfinite(args.scheduler_rate) or not 0 < args.scheduler_rate <= 1:
        raise ValueError('Scheduler rate must be in (0,1]')
    if any(e < 1 for e in args.scheduler_milestones):
        raise ValueError('Scheduler milestones must be positive')


def resume_config(args):
    # Runtime/output details and a larger training horizon may change on resume.
    excluded = {'output_dir', 'resume', 'max_epoch', 'log_interval'}
    config = vars(args).copy()
    # Old checkpoints have exactly the disabled temporal objective.
    config.setdefault('cnn_temporal_weight', 0.)
    config.setdefault('cnn_area_weight', .1)
    return {key: value for key, value in config.items() if key not in excluded}
