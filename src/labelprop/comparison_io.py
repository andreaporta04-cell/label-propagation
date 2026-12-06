"""Input/provenance and output helpers for the 07-cohort comparison."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from labelprop.datasets import load_drybean
from labelprop.representations import make_representation, outlier_mask
from labelprop.graph import knn_graph
from labelprop.comparison import CONFIGS


def load_07_inputs(root, n_draws=10, budgets=(35, 150)):
    """Recover input-only geometry and saved label draws; no new prediction fit."""
    root = Path(root)
    tables = root/'results/tables'
    X, names, row_ids = load_drybean(download=False)
    Z_all = make_representation('R2', X)
    classes = np.array(sorted(np.unique(names)))
    assert X.shape == (13543, 16) and len(classes) == 7
    with np.load(tables/'07_subsample.npz', allow_pickle=False) as sv:
        idx, rows = sv['idx'].copy(), sv['arff_rows'].copy()
        assert int(sv['seed']) == 412 and int(sv['n_sub']) == 3000
    sub = np.sort(np.random.default_rng(412).choice(len(X), 3000, replace=False))
    np.testing.assert_array_equal(idx, sub[~outlier_mask(Z_all)[sub]])
    np.testing.assert_array_equal(rows, row_ids[idx])
    assert len(idx) == 2978
    Z = Z_all[idx]
    y = np.searchsorted(classes, names[idx])
    with np.load(tables/'07_label_draws.npz', allow_pickle=False) as sv:
        np.testing.assert_array_equal(sv['subsample_idx'], idx)
        assert int(sv['seed']) == 412 and all(v in sv['l_sizes'] for v in budgets)
        draws = sv['draws'][:n_draws, :max(budgets)].copy()
    assert len(draws) == n_draws
    assert all(len(np.unique(y[d[:7]])) == 7 for d in draws)
    unweighted = knn_graph(Z, k=10)
    edges = sparse.triu(unweighted, k=1).tocoo()
    m = np.median(np.linalg.norm(Z[edges.row]-Z[edges.col], axis=1))
    with np.load(tables/'07_loo.npz', allow_pickle=False) as sv:
        assert int(sv['n_draws']) >= n_draws
        gids = [int(np.flatnonzero(sv['graphs'] == g)[0]) for g in ['knn', 'full']]
        lids = [int(np.flatnonzero(sv['l_sizes'] == l)[0]) for l in budgets]
        grid = sv['sigma_over_m'].copy()
        np.testing.assert_allclose(grid, np.geomspace(.1, 10, 13), rtol=1e-14, atol=0)
        cv = np.take(np.take(sv['loo_acc'], gids, axis=0)[:, :, :n_draws], lids, axis=3)
        invalid = np.take(np.take(sv['invalid'], gids, axis=0)[:, :, :n_draws], lids, axis=3)
        # These query accuracy values are used ONLY by reference_accuracy,
        # after the plan is sealed; they never enter any selector.
        cv_reference = np.take(np.take(sv['true_acc'], gids, axis=1)[:, :, :, :n_draws], lids, axis=4)
    with np.load(tables/'07_accuracy_map.npz', allow_pickle=False) as sv:
        np.testing.assert_allclose(m, sv['m3000'], rtol=1e-12, atol=0)
        gids = [int(np.flatnonzero(sv['graphs'] == g)[0]) for g in ['knn', 'full']]
        lids = [int(np.flatnonzero(sv['l_sizes'] == l)[0]) for l in budgets]
        mid = int(np.flatnonzero(np.isclose(sv['sigma_factors'], 1))[0])
        fixed_reference = np.take(np.take(sv['acc'], gids, axis=0)[:, mid, :, :n_draws], lids, axis=3)
    return dict(Z=Z, y=y, row_ids=rows, cohort_idx=idx, classes=classes, draws=draws,
                budgets=np.array(budgets), grid=grid, m=float(m),
                support_knn=unweighted.toarray()>0, graph_loo=cv, graph_invalid=invalid,
                cv_reference=cv_reference, fixed_reference=fixed_reference)


def reference_accuracy(data, plan):
    """Construct matching 07 checks from an ALREADY SEALED selection plan."""
    B, R = len(plan['budgets']), len(plan['draws'])
    references = np.full((B, R, len(CONFIGS)), np.nan)
    for b in range(B):
        for r in range(R):
            for j, (_, family, policy, cmn) in enumerate(CONFIGS):
                if family not in ('hknn', 'hfull'):
                    continue
                g = 0 if family == 'hknn' else 1
                if policy == 'm':
                    references[b, r, j] = data['fixed_reference'][g, int(cmn), r, b]
                else:
                    index = plan['sigma_index'][b, r, g+1]
                    if index >= 0:
                        references[b, r, j] = data['cv_reference'][int(cmn), g, index, r, b]
    return references


INPUT_FILES = (
    'data/raw/DryBeanDataset/Dry_Bean_Dataset.arff',
    'src/labelprop/datasets.py', 'src/labelprop/representations.py',
    'src/labelprop/graph.py', 'src/labelprop/propagation.py',
    'src/labelprop/local_averaging.py', 'src/labelprop/neighbors.py',
    'src/labelprop/comparison.py', 'src/labelprop/comparison_io.py',
    'src/labelprop/comparison_plots.py',
    'src/labelprop/provenance.py',
    'results/tables/07_subsample.npz', 'results/tables/07_label_draws.npz',
    'results/tables/07_loo.npz', 'results/tables/07_accuracy_map.npz',
)


def input_hashes(root):
    return {f: hashlib.sha256((Path(root)/f).read_bytes()).hexdigest() for f in INPUT_FILES}


def plan_digest(plan):
    digest = hashlib.sha256()
    for key in sorted(plan):
        a = np.ascontiguousarray(plan[key])
        digest.update(key.encode())
        digest.update(str((a.dtype.str, a.shape)).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def save_archive(path, arrays, manifest):
    """Atomic checkpoint: never leave a truncated final NPZ on interruption."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, **arrays, manifest_json=np.array(json.dumps(manifest)))
    temporary.replace(path)


def result_arrays(result, plan, data):
    arrays = {k: v for k, v in result.items() if k != 'warnings'}
    arrays.update({'plan_'+k: v for k, v in plan.items()})
    arrays.update(classes=data['classes'], y=data['y'], arff_rows=data['row_ids'],
                  cohort_idx=data['cohort_idx'], configurations=np.array([v[0] for v in CONFIGS]))
    return arrays


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def detail_rows(result, plan):
    rows = []
    for b, budget in enumerate(plan['budgets']):
        for r in range(len(plan['draws'])):
            for j, (name, family, policy, cmn) in enumerate(CONFIGS):
                values = result['metrics'][b, r, j]
                rows.append(dict(labels=int(budget), draw=r, configuration=name, family=family,
                                 policy=policy, cmn=cmn, valid=bool(result['valid'][b, r, j]),
                                 status=str(result['status'][b, r, j]), parameter=float(result['parameter'][b, r, j]),
                                 accuracy=float(values[0]), balanced_accuracy=float(values[1]),
                                 sira_recall=float(values[2]), strict_row_flag=bool(result['strict_row_flag'][b, r, j])))
    return rows
