"""Independent post-LGT multiscale CNN; never replaces or fuses C/A logits.

Head/pooling ported from Finetune-VadCLIP 5610078, model_multiscale_cnn.py.
The shared LGT and original C/A losses are owned by this standalone experiment.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class MultiscaleCNNBranch(nn.Module):
    def __init__(self, input_width=512, kernel_sizes=tuple(range(2, 10)),
                 channels_per_branch=32, activation='none'):
        super().__init__()
        if (type(input_width) is not int or input_width < 1
                or type(channels_per_branch) is not int or channels_per_branch < 1):
            raise ValueError('CNN input width and channels must be positive integers')
        if (not kernel_sizes or any(type(k) is not int or k < 1 for k in kernel_sizes)
                or len(set(kernel_sizes)) != len(kernel_sizes)):
            raise ValueError('CNN kernel sizes must be distinct positive integers')
        if activation not in ('none', 'gelu'):
            raise ValueError('CNN activation must be none or gelu')
        self.input_width = input_width
        self.kernel_sizes = tuple(kernel_sizes)
        self.activation = nn.Identity() if activation == 'none' else nn.GELU()
        self.branches = nn.ModuleList([
            nn.Conv1d(input_width, channels_per_branch, k) for k in kernel_sizes
        ])
        self.fc = nn.Linear(channels_per_branch * len(kernel_sizes), 2)

    def forward(self, features, lengths):
        if (features.ndim != 3 or features.shape[-1] != self.input_width
                or features.shape[0] < 1 or features.shape[1] < 1):
            raise ValueError('CNN expects nonempty features [B,T,input_width]')
        lengths = torch.as_tensor(lengths, device=features.device)
        if (lengths.shape != (features.shape[0],) or lengths.is_floating_point()
                or lengths.is_complex() or lengths.dtype == torch.bool
                or ((lengths < 0) | (lengths > features.shape[1])).any()):
            raise ValueError('CNN lengths must be integers in [0,T], one per sequence')
        mask = torch.arange(features.shape[1], device=features.device)[None] < lengths[:, None]
        # Mask before convolution, including invalid NaNs and large padded values.
        x = features.masked_fill(~mask[..., None], 0).transpose(1, 2)
        if not torch.isfinite(x).all():
            raise ValueError('Nonfinite CNN input in a valid position')
        responses = torch.cat([
            self.activation(conv(F.pad(x, ((k - 1) // 2, k // 2))))
            for k, conv in zip(self.kernel_sizes, self.branches)
        ], dim=1)
        pooled, indices = responses.masked_fill(~mask[:, None], -torch.inf).max(-1)
        valid_videos = lengths > 0
        # Original test splitting can include an empty final chunk.
        pooled = pooled.masked_fill(~valid_videos[:, None], 0)
        indices = indices.masked_fill(~valid_videos[:, None], -1)
        return {
            'video_logits': self.fc(pooled),
            'frame_logits': self.fc(responses.transpose(1, 2)).masked_fill(~mask[..., None], 0),
            'responses': responses.masked_fill(~mask[:, None], 0),
            'pooled': pooled,
            'argmax': indices,
            'valid_videos': valid_videos,
        }


def fc_l1_penalty(weight, target='delta'):
    if target == 'delta':
        return (weight[1].float() - weight[0].float()).abs().sum()
    if target == 'weight':
        return weight.float().abs().sum()
    raise ValueError('CNN L1 target must be delta or weight')


class CNNAuxiliaryLoss:
    def __init__(self, args):
        self.enabled = getattr(args, 'cnn_mode', 'none') == 'multiscale'
        self.temporal_weight = getattr(args, 'cnn_temporal_weight', 0.)
        self.area_weight = getattr(args, 'cnn_area_weight', .1)
        if any(not math.isfinite(w) or w < 0 for w in (self.temporal_weight, self.area_weight)):
            raise ValueError('CNN temporal and area weights must be finite and nonnegative')
        if self.temporal_weight > 0 and not self.enabled:
            raise ValueError('CNN temporal supervision requires --cnn-mode multiscale')
        self.config = {'enabled': False}
        if not self.enabled:
            return
        weight = args.cnn_loss_weight
        l1_weight = args.cnn_l1_weight
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError('--cnn-loss-weight must be finite and positive')
        if not math.isfinite(l1_weight) or l1_weight < 0:
            raise ValueError('--cnn-l1-weight must be finite and nonnegative')
        kernels = args.cnn_kernel_sizes
        if (not kernels or any(type(k) is not int or k < 1 for k in kernels)
                or len(set(kernels)) != len(kernels)):
            raise ValueError('--cnn-kernel-sizes must be distinct positive integers')
        if args.cnn_channels_per_branch < 1 or args.visual_width < 1:
            raise ValueError('CNN channel counts must be positive')
        if args.cnn_activation not in ('none', 'gelu') or args.cnn_l1_target not in ('delta', 'weight'):
            raise ValueError('Invalid CNN activation or L1 target')
        self.config = {
            'enabled': True, 'input_width': args.visual_width,
            'kernel_sizes': list(kernels), 'channels_per_branch': args.cnn_channels_per_branch,
            'activation': args.cnn_activation, 'video_loss_weight': weight,
            'l1_weight': l1_weight, 'l1_target': args.cnn_l1_target,
            'feature_source': 'shared_post_lgt', 'gradient_scope': 'cnn_and_shared_lgt',
            'pooling': 'per_channel_temporal_max', 'task': 'binary_video_ce',
            'training_views': 'original',
        }
        if self.temporal_weight > 0:
            self.config['temporal_objective'] = {
                'enabled': True, 'weight': self.temporal_weight, 'area_weight': self.area_weight,
                'normal': 'all_valid_negative_bce', 'abnormal': 'topk_mean_margin_positive_bce',
                'topk': 'floor(valid_length/16)+1', 'area': 'abnormal_valid_mean_softplus_margin',
                'frame_labels_used': False,
            }

    def attach(self, model):
        if not self.enabled:
            return
        if getattr(model, 'uses_fixed_prototypes', False):
            raise ValueError('CNN auxiliary branch requires the standard CLIPVAD model')
        if hasattr(model, 'cnn_branch'):
            raise ValueError('Model already has a CNN branch')
        # Adding a head must not advance backbone/DataLoader RNG streams.
        with torch.random.fork_rng(devices=[]):
            model.cnn_branch = MultiscaleCNNBranch(
                self.config['input_width'], self.config['kernel_sizes'],
                self.config['channels_per_branch'], self.config['activation'])

    def checkpoint_fields(self):
        return {'cnn_branch_config': self.config.copy()} if self.enabled else {}

    def validate_checkpoint(self, checkpoint):
        if checkpoint.get('cnn_branch_config', {'enabled': False}) != self.config:
            raise ValueError('Checkpoint CNN branch configuration differs; use matching flags or a new run')

    def __call__(self, model, features, lengths, labels):
        if not self.enabled:
            raise ValueError('CNN auxiliary branch is disabled')
        if (labels.ndim != 2 or labels.shape[0] != features.shape[0] or labels.shape[1] < 2
                or not torch.isfinite(labels).all() or (labels < 0).any()
                or (labels.sum(-1) <= 0).any()):
            raise ValueError('CNN loss expects nonnegative video class labels [B,classes]')
        output = model.cnn_branch(features, lengths)
        valid = output['valid_videos']
        if not valid.any():
            raise ValueError('CNN video loss requires at least one nonempty sequence')
        targets = labels.argmax(-1).ne(0).long()
        with torch.autocast(device_type=features.device.type, enabled=False):
            ce = F.cross_entropy(output['video_logits'][valid].float(), targets[valid])
            l1 = fc_l1_penalty(model.cnn_branch.fc.weight, self.config['l1_target'])
            weighted_ce = self.config['video_loss_weight'] * ce
            weighted_l1 = self.config['l1_weight'] * l1
            loss = weighted_ce + weighted_l1
        stats = {
            'loss_cnn_video': float(ce.detach()),
            'weighted_cnn_video': float(weighted_ce.detach()),
            'loss_cnn_l1': float(l1.detach()),
            'weighted_cnn_l1': float(weighted_l1.detach()),
            'cnn_video_accuracy': float((output['video_logits'][valid].argmax(-1) == targets[valid]).float().mean()),
        }
        if self.temporal_weight > 0:
            from .temporal_objective import cnn_temporal_loss
            temporal, temporal_stats = cnn_temporal_loss(output['frame_logits'], lengths, targets, self.area_weight)
            weighted_temporal = self.temporal_weight * temporal
            loss = loss + weighted_temporal
            stats.update(temporal_stats)
            stats['loss_cnn_temporal'] = float(temporal.detach())
            stats['weighted_cnn_temporal'] = float(weighted_temporal.detach())
            stats['weighted_cnn_temporal_task'] = self.temporal_weight * temporal_stats['loss_cnn_temporal_task']
            stats['weighted_cnn_temporal_area'] = (self.temporal_weight * self.area_weight
                                                   * temporal_stats['loss_cnn_temporal_area'])
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite CNN auxiliary loss')
        return loss, stats
