import hashlib
import json
import pytest
from labelprop.notebook_paths import resolve_notebook_path, verify_notebook_computation


def test_comparisons_relocation_keeps_scientific_guard(tmp_path, monkeypatch):
    name='03_nw_harmonic_connection.ipynb'
    target=tmp_path/'notebooks/comparisons'/name
    target.parent.mkdir(parents=True)
    old=[f"notebook_F = json.loads((ROOT_F / 'notebooks/scratch/{name}').read_text())\nx = 2\n"]
    new=f'from labelprop.notebook_paths import resolve_notebook_path\nnotebook_F = json.loads((resolve_notebook_path(ROOT_F, "{name}")).read_text())\nx = 2\n'
    target.write_text(json.dumps({'cells':[{'cell_type':'code','source':new}]}))
    digest=hashlib.sha256(json.dumps(old).encode()).hexdigest()
    folder=tmp_path/'results/local/scratch/provenance';folder.mkdir(parents=True)
    (folder/f'code_{digest}.json').write_text(json.dumps(old))
    monkeypatch.chdir(tmp_path)
    assert resolve_notebook_path(tmp_path,name)==target
    assert verify_notebook_computation(tmp_path,'notebooks/scratch/'+name,digest,1)==1
    target.write_text(json.dumps({'cells':[{'cell_type':'code','source':new.replace('x = 2','x = 3')}]}))
    with pytest.raises(AssertionError,match='Scientific computation'):
        verify_notebook_computation(tmp_path,name,digest,1)


def test_duplicate_notebooks_require_a_known_folder(tmp_path,monkeypatch):
    name='04_nw_bandwidth_selection.ipynb'
    for folder in ['scratch','comparisons']:
        path=tmp_path/'notebooks'/folder;path.mkdir(parents=True);(path/name).write_text('{}')
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError,match='Expected one'):
        resolve_notebook_path(tmp_path,name)
    monkeypatch.chdir(tmp_path/'notebooks/comparisons')
    assert resolve_notebook_path(tmp_path,name)==tmp_path/'notebooks/comparisons'/name


def test_backup_copy_is_not_a_live_notebook(tmp_path,monkeypatch):
    name='03_nw_harmonic_connection.ipynb'
    for folder in ['comparisons','scratch/_backup_old']:
        path=tmp_path/'notebooks'/folder;path.mkdir(parents=True);(path/name).write_text('{}')
    monkeypatch.chdir(tmp_path)
    assert resolve_notebook_path(tmp_path,name)==tmp_path/'notebooks/comparisons'/name
