"""Original UCF VadCLIP losses, checked against src/ucf_train.py."""
import torch
from torch.nn import functional as F

def reference_loss(text_features, logits_c, logits_a, labels, lengths, reference='original'):
    if reference != 'original':
        raise ValueError('CNN/L1 training requires the original VadCLIP reference')
    # FP32 matches the original default and keeps probability BCE safe under optional AMP.
    with torch.autocast(device_type=logits_c.device.type, enabled=False):
        probabilities = logits_c.float().sigmoid().reshape(logits_c.shape[:2])
        video_scores = torch.zeros(0, device=logits_c.device)
        pooled_a = torch.zeros(0, device=logits_a.device)
        for i, length in enumerate(lengths):
            n = int(length)
            k = int(n / 16 + 1)
            top_c = probabilities[i, :n].topk(k, largest=True).values
            video_scores = torch.cat([video_scores, top_c.mean().view(1)], dim=0)
            top_a = logits_a[i, :n].float().topk(k, largest=True, dim=0).values
            pooled_a = torch.cat([pooled_a, top_a.mean(0, keepdim=True)], dim=0)
        # No extra clamp: use exactly the probability BCE from original CLAS2.
        loss_c = F.binary_cross_entropy(video_scores, (1-labels[:, 0]).float())
        normalized_labels = labels.float() / labels.float().sum(1, keepdim=True)
        loss_a = -(normalized_labels * F.log_softmax(pooled_a, dim=1)).sum(1).mean()
        text = text_features.float()
        loss_text = torch.zeros(1, device=text.device)
        normal = text[0] / text[0].norm(dim=-1, keepdim=True)
        for row in text[1:]:
            loss_text += (normal @ (row / row.norm(dim=-1, keepdim=True))).abs()
        # Original UCF trainer has 13 abnormal text classes and this fixed divisor.
        loss_text = loss_text / 13 * .1
    total = loss_c + loss_a + loss_text
    return total, {'loss_c': float(loss_c.detach()), 'loss_a': float(loss_a.detach()),
                   'loss_text': float(loss_text.detach())}
