"""Find a notebook independently of its subfolder; audit path-only migration."""
import hashlib
import json
import re
from pathlib import Path
from labelprop.provenance import _portable_source


def resolve_notebook_path(root, filename):
    root = Path(root).resolve()
    filename = Path(filename).name
    base = root/'notebooks'
    matches = sorted(p for p in base.rglob(filename)
                     if not any(part.startswith(('_', '.')) or 'backup' in part.lower()
                                for part in p.relative_to(base).parts[:-1]))
    direct = Path.cwd()/filename
    if direct in matches:
        return direct
    if len(matches) != 1:
        raise ValueError(f'Expected one {filename} under notebooks; found {len(matches)}. Keep one copy or start in its folder.')
    return matches[0]


def _location_normalized(source):
    source = _portable_source(source)
    source = source.replace('from labelprop.notebook_paths import resolve_notebook_path\n', '')
    # Only self-notebook source lookups are interchangeable. Data/model paths
    # and scientific statements are not normalized.
    pattern = r'''\b(ROOT(?:_[FHI])?)\s*/\s*(['"])notebooks/(?:scratch|comparisons)/(0[134]_[^'"/]+\.ipynb)\2'''
    source = re.sub(pattern, lambda m: f'resolve_notebook_path({m[1]}, "{m[3]}")', source)
    source = re.sub(r'''resolve_notebook_path\((ROOT(?:_[FHI])?),\s*(['"])(0[134]_[^'"/]+\.ipynb)\2\)''',
                    lambda m: f'resolve_notebook_path({m[1]}, "{m[3]}")', source)
    return source


def verify_notebook_computation(root, relative, expected_hash, n_computation_cells):
    root = Path(root)
    nb = json.loads(resolve_notebook_path(root, Path(relative).name).read_text())
    current = [''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
    recorded = None
    for k in range(n_computation_cells, len(current)+1):
        if hashlib.sha256(json.dumps(current[:k]).encode()).hexdigest() == expected_hash:
            recorded = current[:k]
            break
    if recorded is None:
        path = root/'results/local/scratch/provenance'/f'code_{expected_hash}.json'
        assert path.exists(), 'Historical source unavailable; restore it or rerun the preceding phase.'
        recorded = json.loads(path.read_text())
    assert hashlib.sha256(json.dumps(recorded).encode()).hexdigest() == expected_hash
    assert len(recorded) >= n_computation_cells
    assert [_location_normalized(s) for s in current[:n_computation_cells]] == [
        _location_normalized(s) for s in recorded[:n_computation_cells]], 'Scientific computation changed; investigate.'
    return len(recorded)
