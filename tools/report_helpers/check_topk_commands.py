"""Read-only validation of the command catalog; never starts training."""
import ast
import math
import re
import runpy
import shlex
from pathlib import Path

repo = Path('D:/VAD-CLIP/VadCLIP')
guide = repo / 'experiments/topk_variants/LENH_KAGGLE_TOPK_T4.md'
variant = repo / 'experiments/topk_variants'
parsers = {
    'src/ucf_train.py': runpy.run_path(str(repo / 'src/ucf_option.py'))['parser'],
    'experiments/topk_variants/train_ucf.py': runpy.run_path(str(variant / 'options.py'))['parser'],
}
scope = {'math': math}
for file, name in [('temperature_schedule.py', 'validate_temperature_config'),
                   ('ranking_loss.py', 'validate_ranking_config')]:
    tree = ast.parse((variant / file).read_text(encoding='utf-8'))
    func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[func], type_ignores=[]), file, 'exec'), scope)

# Extract only validation statements from train(), before the first data read.
tree = ast.parse((variant / 'train_ucf.py').read_text(encoding='utf-8'))
train = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'train')
checks = []
for statement in train.body:
    if isinstance(statement, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'gt' for t in statement.targets):
        break
    if isinstance(statement, (ast.If, ast.Assign)):
        checks.append(statement)
checks_code = compile(ast.Module(body=checks, type_ignores=[]), 'train_config_checks', 'exec')
text = guide.read_text(encoding='utf-8')
blocks = re.findall(r'```bash\n(.*?)\n```', text, re.S)
outputs = set()
count = 0
for block in blocks:
    if 'python -u ' not in block:
        continue
    command = block.replace('\\\n', ' ')
    tokens = shlex.split(command[command.index('python -u '):])
    entry = tokens[2]
    args = tokens[3:]
    if '2>&1' in args:
        args = args[:args.index('2>&1')]
    parsed = parsers[entry].parse_args(args)
    assert parsed.seed == 234 and parsed.batch_size == 64 and parsed.max_epoch == 10
    assert not parsed.use_checkpoint
    for field in ('model_path', 'checkpoint_path', 'log_path'):
        value = getattr(parsed, field, None)
        if value:
            assert value not in outputs, value
            outputs.add(value)
    if entry.startswith('experiments/'):
        assert not parsed.amp and not parsed.skip_eval
        assert parsed.gradient_accumulation_steps == 1
        scope['validate_temperature_config'](parsed)
        scope['validate_ranking_config'](parsed)
        exec(checks_code, {'args': parsed})
        assert parsed.temporal_smoothing_kernel == 1 or parsed.temporal_segment_topk
    count += 1
    print('OK', entry, parsed.model_path)
assert count == 17, count
print(f'PASS: {count} training commands; parser, config checks and distinct output paths. No training executed.')
