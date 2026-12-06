import hashlib
import json
import pytest
from labelprop.provenance import PORTABLE_ROOT, verify_notebook_computation


def test_only_root_relocation_is_accepted(tmp_path):
    old = ["ROOT = next(p for p in roots if p.name == 'label-propagation-local')\nx = 2\n"]
    digest = hashlib.sha256(json.dumps(old).encode()).hexdigest()
    folder = tmp_path/'results/local/scratch/provenance'
    folder.mkdir(parents=True)
    (folder/f'code_{digest}.json').write_text(json.dumps(old))
    current = old[0].replace("p.name == 'label-propagation-local'", PORTABLE_ROOT)
    path = tmp_path/'test.ipynb'
    def write(source):
        path.write_text(json.dumps({'cells':[{'cell_type':'code','source':source}]}))
    write(current)
    assert verify_notebook_computation(tmp_path,'test.ipynb',digest,1) == 1
    write(current.replace('x = 2','x = 3'))
    with pytest.raises(AssertionError,match='Scientific computation'):
        verify_notebook_computation(tmp_path,'test.ipynb',digest,1)
    write(current)
    (folder/f'code_{digest}.json').write_text(json.dumps(['tampered']))
    with pytest.raises(AssertionError,match='snapshot hash'):
        verify_notebook_computation(tmp_path,'test.ipynb',digest,1)
