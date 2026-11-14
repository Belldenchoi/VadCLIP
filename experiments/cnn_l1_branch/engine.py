"""Independent training/checkpoint loop for C/A + CNN CE + FC L1."""
import json
from pathlib import Path
import random

import numpy as np
import torch

from . import bootstrap
from .branch import CNNAuxiliaryLoss
from .config import resume_config, validate_args
from .reference import reference_loss
from experiments.topk_variants.training_log import TrainingLogger

CHECKPOINT_KIND = 'cnn_l1_branch'


def setup_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def load_checkpoint(path, device='cpu'):
    saved = torch.load(path, map_location=device, weights_only=False)
    if saved.get('experiment') != CHECKPOINT_KIND or saved.get('format_version') != 1:
        raise ValueError('Checkpoint is not from the standalone CNN/L1 experiment')
    return saved


def checkpoint_payload(model, args, auxiliary, epoch, kind, best_auc, optimizer=None,
                       scheduler=None, scaler=None):
    result = {'experiment': CHECKPOINT_KIND, 'format_version': 1, 'kind': kind,
              'epoch': epoch, 'config': vars(args).copy(), 'best_auc': best_auc,
              'cnn_branch_config': auxiliary.config.copy(), 'model_state_dict': model.state_dict()}
    if kind == 'last':
        result.update(optimizer_state_dict=optimizer.state_dict(),
                      scheduler_state_dict=scheduler.state_dict(), scaler_state_dict=scaler.state_dict(),
                      torch_rng_state=torch.get_rng_state(), numpy_rng_state=np.random.get_state(),
                      python_rng_state=random.getstate(),
                      cuda_rng_state_all=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    return result


def train(model, normal_loader, abnormal_loader, args, label_map, device, evaluate=None):
    """CPU-compatible engine; production main still requires the original CUDA LGT."""
    from utils.tools import get_batch_label, get_prompt_text
    validate_args(args)
    device = str(device)
    auxiliary = CNNAuxiliaryLoss(args)
    output = Path(args.output_dir)
    saved = load_checkpoint(args.resume, device) if args.resume else None
    if saved:
        if saved['kind'] != 'last':
            raise ValueError('Resume requires last.pt with optimizer/scheduler/RNG')
        old = resume_config(type(args)(**saved['config']))
        if old != resume_config(args):
            changed = sorted(key for key in old.keys() | resume_config(args).keys()
                             if old.get(key) != resume_config(args).get(key))
            raise ValueError(f'Resume configuration differs: {changed}')
        auxiliary.validate_checkpoint(saved)
        if output.resolve() != Path(args.resume).resolve().parent:
            raise ValueError('Resume output-dir must contain the supplied last.pt')
        if saved['epoch'] >= args.max_epoch:
            raise ValueError('max-epoch must exceed the last completed epoch')
        if saved['best_auc'] is not None and not (output / 'best.pt').is_file():
            raise FileNotFoundError('Keep best.pt beside last.pt when resuming')
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output already exists: {output}; choose a new output-dir')
    steps = min(len(normal_loader), len(abnormal_loader))
    if steps < 1:
        raise ValueError('Both label groups need at least one full batch')
    if not args.skip_eval and evaluate is None:
        raise ValueError('An evaluator is required unless skip-eval is enabled')
    if auxiliary.enabled and not hasattr(model, 'cnn_branch'):
        auxiliary.attach(model)
    elif not auxiliary.enabled and hasattr(model, 'cnn_branch'):
        raise ValueError('Control mode requires a model without CNN parameters')
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, args.scheduler_milestones,
                                                    gamma=args.scheduler_rate)
    use_amp = args.amp and device.startswith('cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    start_epoch, best_auc = 0, None
    if saved:
        model.load_state_dict(saved['model_state_dict'], strict=True)
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        scheduler.load_state_dict(saved['scheduler_state_dict'])
        scaler.load_state_dict(saved['scaler_state_dict'])
        torch.set_rng_state(saved['torch_rng_state'].cpu())
        np.random.set_state(saved['numpy_rng_state'])
        random.setstate(saved['python_rng_state'])
        if saved['cuda_rng_state_all'] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([value.cpu() for value in saved['cuda_rng_state_all']])
        start_epoch, best_auc = saved['epoch'], saved['best_auc']
    output.mkdir(parents=True, exist_ok=True)
    logger = TrainingLogger(output / 'train.log', append=bool(saved))
    (output / 'config.json').write_text(json.dumps(vars(args), indent=2) + '\n', encoding='utf-8')
    logger.log(f'experiment=cnn_l1_branch reference={args.reference} cnn_branch_config={auxiliary.config}')
    logger.log('selection=best_test_AUC1 epoch_end_reload=best_model_only eval_scores=original_C_A '
               f'amp={use_amp} accumulation={args.gradient_accumulation_steps}')
    logger.log('ca_loss_source=src/ucf_train.py pooling=original_hard_topk_mean '
               'temporal_segment=False temporal_smoothing=False temporal_tv=False')
    prompt_text = get_prompt_text(label_map)
    history_path = output / 'history.jsonl'
    for epoch in range(start_epoch + 1, args.max_epoch + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        totals = {}
        for index, (normal, abnormal) in enumerate(zip(normal_loader, abnormal_loader)):
            features = torch.cat([normal[0], abnormal[0]]).to(device)
            lengths = torch.cat([normal[2], abnormal[2]]).to(device)
            labels = get_batch_label(list(normal[1]) + list(abnormal[1]), prompt_text, label_map).to(device)
            with torch.autocast(device_type=torch.device(device).type, dtype=torch.float16, enabled=use_amp):
                if auxiliary.enabled:
                    text, c, a, shared = model(features, None, prompt_text, lengths,
                                                return_visual_features=True)
                else:
                    text, c, a = model(features, None, prompt_text, lengths)
                loss, stats = reference_loss(text, c, a, labels, lengths, args.reference)
                if auxiliary.enabled:
                    cnn_loss, cnn_stats = auxiliary(model, shared, lengths, labels)
                    loss = loss + cnn_loss
                    stats.update(cnn_stats)
                stats['loss_total'] = float(loss.detach())
            if not torch.isfinite(loss).all():
                raise FloatingPointError('Nonfinite CNN/L1 total training loss')
            # Average the last partial accumulation window by its actual size.
            first = (index // args.gradient_accumulation_steps) * args.gradient_accumulation_steps
            window = min(args.gradient_accumulation_steps, steps - first)
            scaler.scale(loss / window).backward()
            if (index + 1) % args.gradient_accumulation_steps == 0 or index + 1 == steps:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            for key, value in stats.items():
                totals[key] = totals.get(key, 0.) + value
            if (index + 1) % args.log_interval == 0 or index == 0 or index + 1 == steps:
                logger.log(f'epoch={epoch}/{args.max_epoch} batch={index+1}/{steps} ' +
                           ' '.join(f'{key}={value:.6f}' for key, value in stats.items()))
            # Preserve the original src/ucf_train.py cadence: zero-based i*B*2 % 1280.
            # With B=64 this evaluates after batches 11,21,... of each epoch.
            views_offset = index * normal_loader.batch_size * 2
            if not args.skip_eval and views_offset > 0 and views_offset % 1280 == 0:
                auc, _ = evaluate(model, logger)
                if not np.isfinite(auc):
                    raise FloatingPointError('Nonfinite C/A evaluation AUC1')
                if best_auc is None or auc > best_auc:
                    best_auc = float(auc)
                    torch.save(checkpoint_payload(model, args, auxiliary, epoch, 'best', best_auc),
                               output / 'best.pt')
                    logger.log(f'best_test_auc1={best_auc:.6f} checkpoint={output / "best.pt"}')
        averages = {f'avg_{key}': value / steps for key, value in totals.items()}
        logger.log(f'epoch_summary={epoch}/{args.max_epoch} ' +
                   ' '.join(f'{key}={value:.6f}' for key, value in averages.items()))
        with history_path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps({'epoch': epoch, 'lr': optimizer.param_groups[0]['lr'], **averages}) + '\n')
        scheduler.step()
        torch.save(checkpoint_payload(model, args, auxiliary, epoch, 'current', best_auc), output / 'current.pt')
        if not args.skip_eval and (output / 'best.pt').is_file():
            # Keep the original reference policy: model-only reload, optimizer retained.
            best = load_checkpoint(output / 'best.pt', device)
            auxiliary.validate_checkpoint(best)
            model.load_state_dict(best['model_state_dict'], strict=True)
        torch.save(checkpoint_payload(model, args, auxiliary, epoch, 'last', best_auc,
                                      optimizer, scheduler, scaler), output / 'last.pt')
    if not args.skip_eval and best_auc is None:
        raise RuntimeError('No scheduled evaluation occurred. Use --skip-eval for a short smoke run.')
    selected = output / ('last.pt' if args.skip_eval else 'best.pt')
    logger.log(f'training_complete selected_checkpoint={selected}')
    return selected
