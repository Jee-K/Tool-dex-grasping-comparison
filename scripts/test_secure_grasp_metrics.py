"""Security must reject pinches, unsupported finger counts and table presses."""
from types import SimpleNamespace
import torch
from secure_grasp_metrics import grasp_quality

def env_for(forces,lifted=True,stable=True,proximal=False):
    e=SimpleNamespace(num_envs=1,device='cpu',goal=torch.zeros((1,3)))
    e.contact_sensors={}
    names=('thumb_mcp','index_int_dist','middle_int_dist','ring_int_dist','pinky_int_dist','ability_hand')
    for name,value in zip(names,forces):
        v=torch.tensor([[[[float(value),0.,0.]]]])
        e.contact_sensors[name]=SimpleNamespace(data=SimpleNamespace(force_matrix_w=SimpleNamespace(torch=v)))
    for f in ('index','middle','ring','pinky'):
        name=f+'_prox';v=torch.zeros((1,1,1,3))
        if proximal:
            v=e.contact_sensors[f+'_int_dist'].data.force_matrix_w.torch.clone()
            e.contact_sensors[f+'_int_dist'].data.force_matrix_w.torch.zero_()
        e.contact_sensors[name]=SimpleNamespace(data=SimpleNamespace(force_matrix_w=SimpleNamespace(torch=v)))
    pose=torch.zeros((1,7))
    e.measurements=lambda:(pose,pose,torch.ones(1),torch.ones(1),torch.tensor([.1 if lifted else 0.]),torch.tensor([stable and lifted]))
    return e

def test_thumb_and_index_pinch_is_not_secure():
    q=grasp_quality(env_for((5,5,0,0,0,1)))
    assert q['finger_count'].item()==1
    assert not q['secure'].item()

def test_minimum_wrap_requires_palm():
    assert not grasp_quality(env_for((1,1,1,1,1,0)))['secure'].item()
    assert grasp_quality(env_for((1,1,1,1,0,1)))['secure'].item()

def test_all_four_is_separate_from_minimum_wrap():
    assert not grasp_quality(env_for((1,1,1,1,0,1)))['all_four_secure'].item()
    assert grasp_quality(env_for((1,1,1,1,1,1)))['all_four_secure'].item()

def test_table_press_and_unstable_lift_fail():
    assert not grasp_quality(env_for((1,1,1,1,1,1),lifted=False))['secure'].item()
    assert not grasp_quality(env_for((1,1,1,1,1,1),stable=False))['secure'].item()

def test_proximal_contacts_are_counted():
    assert grasp_quality(env_for((1,1,1,1,1,1),proximal=True))['all_four_secure'].item()

if __name__=='__main__':
    tests=[value for name,value in globals().copy().items() if name.startswith('test_')]
    for test in tests:test()
    print(f'{len(tests)} secure-grasp metric checks passed')
