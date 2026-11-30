"""Independent geometry checks for the retention curriculum."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from grip_retention_math import upright_rotation_vector,rotation_goal

def test_head_alignment():
    initial=Rotation.random(100,random_state=42)
    q=torch.tensor(initial.as_quat())
    v=upright_rotation_vector(q).numpy()
    final=Rotation.from_rotvec(v)*initial
    np.testing.assert_allclose(final.apply(np.tile([1.,0,0],(100,1))),np.tile([0.,0,1],(100,1)),atol=1e-10)
    # Exact parallel and antiparallel head directions must stay finite.
    initial=Rotation.from_euler('y',[[-90],[90]],degrees=True)
    v=upright_rotation_vector(torch.tensor(initial.as_quat())).numpy()
    np.testing.assert_allclose((Rotation.from_rotvec(v)*initial).apply([[1.,0,0],[1.,0,0]]),[[0,0,1],[0,0,1]],atol=1e-10)

def test_measured_grasp_pivot():
    tool=Rotation.from_euler('xyz',[.1,.2,.3]);wrist=Rotation.from_euler('xyz',[-.2,.3,.4])
    wrist_pos=np.array([.4,.1,.7]);offset=np.array([.02,-.01,-.09])
    relation=tool.inv()*wrist
    for amount in (0.,np.deg2rad(15),np.deg2rad(90)):
        rv=np.array([0.,amount,0.])
        pos,q=rotation_goal(torch.tensor(wrist_pos[None]),torch.tensor(offset[None]),torch.tensor(relation.as_quat()[None]),torch.tensor(tool.as_quat()[None]),torch.tensor(rv[None]))
        expected_tool=Rotation.from_rotvec(rv)*tool;expected_wrist=expected_tool*relation
        np.testing.assert_allclose(pos,wrist_pos[None]+expected_wrist.apply(offset)[None],atol=1e-10)
        np.testing.assert_allclose(Rotation.from_quat(q.numpy()).as_matrix()[0],expected_tool.as_matrix(),atol=1e-10)
    pos,_=rotation_goal(torch.tensor(wrist_pos[None]),torch.tensor(offset[None]),torch.tensor(relation.as_quat()[None]),torch.tensor(tool.as_quat()[None]),torch.zeros((1,3),dtype=torch.float64))
    np.testing.assert_allclose(pos,wrist_pos[None]+wrist.apply(offset)[None],atol=1e-10)

if __name__=='__main__':
    test_head_alignment();test_measured_grasp_pivot();print('2 retention geometry tests passed')
