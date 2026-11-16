"""Optional weak temporal supervision for the CNN; no frame labels are consumed."""
import math

import torch
from torch.nn import functional as F


def cnn_temporal_loss(frame_logits, lengths, targets, area_weight=.1):
    """Normal: dense negative BCE; abnormal: Top-K positive BCE + logit-area cost.

    softplus(margin) is used for area rather than sigmoid(margin): an incorrectly
    saturated positive plateau still gets a useful gradient. This is a soft
    sparsity prior, not a known event duration or frame-level ground truth.
    """
    if (frame_logits.ndim != 3 or frame_logits.shape[-1] != 2
            or min(frame_logits.shape[:2]) < 1 or not math.isfinite(area_weight) or area_weight < 0):
        raise ValueError('Expected nonempty CNN logits [B,T,2] and nonnegative finite area weight')
    lengths = torch.as_tensor(lengths, device=frame_logits.device)
    targets = torch.as_tensor(targets, device=frame_logits.device)
    if (lengths.shape != frame_logits.shape[:1] or lengths.is_floating_point() or lengths.is_complex()
            or lengths.dtype == torch.bool or ((lengths < 0) | (lengths > frame_logits.shape[1])).any()
            or targets.shape != lengths.shape or ((targets != 0) & (targets != 1)).any()):
        raise ValueError('Lengths must be integers in [0,T] and targets must be binary [B]')
    mask = torch.arange(frame_logits.shape[1], device=frame_logits.device)[None] < lengths[:, None]
    if not mask.any():
        raise ValueError('Temporal supervision requires a nonempty video')
    with torch.autocast(device_type=frame_logits.device.type, enabled=False):
        # Mask before subtracting logits: padded NaNs must never enter the loss/gradient.
        clean = frame_logits.masked_fill(~mask[..., None], 0).float()
        if not torch.isfinite(clean).all():
            raise ValueError('Nonfinite temporal logits in a valid position')
        margins = clean[..., 1] - clean[..., 0]
        tasks, normal, positive, areas, normal_scores, abnormal_scores, coverages = [], [], [], [], [], [], []
        for index, length in enumerate(lengths):
            n = int(length)
            if n == 0:
                continue
            values = margins[index, :n]
            if int(targets[index]) == 0:
                task = F.softplus(values).mean()  # All valid positions of a Normal video are negative.
                normal.append(task)
                normal_scores.append(values.sigmoid().mean())
            else:
                k = min(n, int(n / 16 + 1))
                task = F.softplus(-values.topk(k).values.mean())
                positive.append(task)
                areas.append(F.softplus(values).mean())
                abnormal_scores.append(values.sigmoid().mean())
                coverages.append((values > 0).float().mean())
            tasks.append(task)
        zero = margins.sum() * 0
        mean = lambda values: torch.stack(values).mean() if values else zero
        task_loss, area = mean(tasks), mean(areas)
        total = task_loss + area_weight * area
        stats = {'loss_cnn_temporal_task': float(task_loss.detach()),
                 'loss_cnn_temporal_normal': float(mean(normal).detach()),
                 'loss_cnn_temporal_positive_topk': float(mean(positive).detach()),
                 'loss_cnn_temporal_area': float(area.detach()),
                 'weighted_cnn_temporal_area_inner': float((area_weight * area).detach()),
                 'cnn_normal_mean_temporal_score': float(mean(normal_scores).detach()),
                 'cnn_abnormal_mean_temporal_score': float(mean(abnormal_scores).detach()),
                 'cnn_abnormal_fraction_above_05': float(mean(coverages).detach())}
    return total, stats
