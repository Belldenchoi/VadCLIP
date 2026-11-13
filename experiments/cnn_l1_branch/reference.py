"""Fixed C/A reference losses; pooling helpers are reused without modifying them."""
import torch
from torch.nn import functional as F

from experiments.topk_variants.topk_pooling import video_topk_size, temporal_segment_pool
from experiments.topk_variants.temporal_smoothness import a_branch_temporal_smoothness


def reference_loss(text_features, logits_c, logits_a, labels, lengths, reference='temporal_a'):
    if reference not in ('original', 'temporal_a'):
        raise ValueError('Unknown C/A reference')
    # Preserve original C: sigmoid -> Hard Top-K mean -> probability BCE.
    probabilities = logits_c.sigmoid().reshape(logits_c.shape[:2])
    video_scores = torch.stack([
        probabilities[i, :int(n)].topk(video_topk_size(int(n))).values.mean()
        for i, n in enumerate(lengths)
    ])
    with torch.autocast(device_type=logits_c.device.type, enabled=False):
        loss_c = F.binary_cross_entropy(video_scores.float().clamp(1e-6, 1-1e-6),
                                        (1-labels[:, 0]).float())
        a = logits_a.float()
        pooled_a = torch.stack([
            temporal_segment_pool(a[i, :int(n)], video_topk_size(int(n)), 3)
            if reference == 'temporal_a' else
            a[i, :int(n)].topk(video_topk_size(int(n)), dim=0).values.mean(0)
            for i, n in enumerate(lengths)
        ])
        normalized_labels = labels / labels.sum(1, keepdim=True)
        loss_a = -(normalized_labels.float() * F.log_softmax(pooled_a, dim=1)).sum(1).mean()
    # Same normalization, reduction, and factor as the existing C/A trainer.
    loss_text = torch.zeros(1, device=text_features.device)
    normal = text_features[0] / text_features[0].norm(dim=-1, keepdim=True)
    for row in text_features[1:]:
        loss_text = loss_text + (normal @ (row / row.norm(dim=-1, keepdim=True))).abs()
    loss_text = loss_text / (text_features.shape[0] - 1) * .1
    smooth_a = a_branch_temporal_smoothness(logits_a, lengths) if reference == 'temporal_a' else logits_a.new_zeros(())
    weighted_smooth = .05 * smooth_a
    total = loss_c + loss_a + loss_text + weighted_smooth
    return total, {'loss_c': float(loss_c.detach()), 'loss_a': float(loss_a.detach()),
                   'loss_text': float(loss_text.detach()), 'loss_smooth_a': float(smooth_a.detach()),
                   'weighted_smooth_a': float(weighted_smooth.detach())}
