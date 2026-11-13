"""Read-only access to original model, data and reference evaluation helpers."""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for root in (REPO_ROOT, REPO_ROOT / 'experiments/topk_variants', REPO_ROOT / 'src'):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
