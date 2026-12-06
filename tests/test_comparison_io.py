import numpy as np
from labelprop.comparison_io import reference_accuracy, plan_digest, save_archive


def test_reference_axes_distinguish_graph_rule_draw_and_policy():
    fixed=np.arange(2*2*2).reshape(2,2,2,1)/100
    cv=np.arange(2*2*3*2).reshape(2,2,3,2,1)/100
    plan={'budgets':np.array([7]),'draws':np.zeros((2,7),dtype=int),
          'sigma_index':np.array([[[0,1,2],[0,2,1]]])}
    refs=reference_accuracy({'fixed_reference':fixed,'cv_reference':cv},plan)
    assert refs[0,0,6]==fixed[0,0,0,0]
    assert refs[0,1,7]==fixed[0,1,1,0]
    assert refs[0,0,8]==cv[0,0,1,0,0]
    assert refs[0,0,9]==cv[1,0,1,0,0]
    assert refs[0,1,12]==cv[0,1,1,1,0]
    assert np.isnan(refs[:,:,:6]).all()


def test_atomic_checkpoint_and_plan_tamper_detection(tmp_path):
    plan={'x':np.array([1,2]),'y':np.array([[True,False]])}
    before=plan_digest(plan)
    path=tmp_path/'result.npz'
    save_archive(path,plan,{'scope':'small unit example'})
    assert path.exists() and not path.with_name('result.npz.tmp').exists()
    with np.load(path,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['x'],plan['x'])
    plan['x'][0]=3
    assert plan_digest(plan)!=before
