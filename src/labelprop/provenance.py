"""Verify historical notebook code across an explicit folder-portability edit.

Only the exact project-root discovery predicate is normalized. Scientific
computation changes still fail. Historical manifests are never rewritten.
"""

import hashlib
import json
from pathlib import Path

PORTABLE_ROOT = '(p / "pyproject.toml").is_file() and (p / "src/labelprop").is_dir()'


def _portable_source(source):
    source = source.replace('p.name == "label-propagation-local" and (p / "pyproject.toml").exists()', PORTABLE_ROOT)
    for literal in ['p.name == "label-propagation-local"', "p.name == 'label-propagation-local'"]:
        source = source.replace(literal, PORTABLE_ROOT)
    return source


def verify_notebook_computation(root, relative, expected_hash, n_computation_cells):
    """Verify exact historical source hash, then unchanged computation prefix.

    An old source snapshot is required when its exact code is no longer a
    current prefix. The only permitted migration is root-folder discovery.
    """
    root = Path(root)
    notebook = json.loads((root/relative).read_text())
    current = [''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code']
    recorded = None
    for k in range(n_computation_cells, len(current)+1):
        if hashlib.sha256(json.dumps(current[:k]).encode()).hexdigest() == expected_hash:
            recorded = current[:k]
            break
    if recorded is None:
        path = root/'results/local/scratch/provenance'/f'code_{expected_hash}.json'
        if not path.exists():
            raise AssertionError('Recorded notebook source unavailable; rerun its preceding phase or restore the source snapshot.')
        recorded = json.loads(path.read_text())
    assert hashlib.sha256(json.dumps(recorded).encode()).hexdigest() == expected_hash, 'Historical source snapshot hash mismatch.'
    assert len(recorded) >= n_computation_cells
    assert [_portable_source(s) for s in current[:n_computation_cells]] == [
        _portable_source(s) for s in recorded[:n_computation_cells]], 'Scientific computation changed; investigate before reusing results.'
    return len(recorded)
