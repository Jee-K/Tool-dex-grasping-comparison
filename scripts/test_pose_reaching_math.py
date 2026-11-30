"""Check pose goals and servo geometry against independent SciPy transforms."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from pose_reaching_math import rotation_error,swing_pose,feedback_wrist_pose,qrot,qeuler,relative_grasp_velocity

def test_shortest_orientation_errors():
    random=np.random.default_rng(90)
    a=Rotation.random(100,random_state=random);b=Rotation.random(100,random_state=random)
    x=torch.tensor(a.as_quat());y=torch.tensor(b.as_quat())
    expected=(b*a.inv()).as_rotvec()
    np.testing.assert_allclose(rotation_error(x,y),expected,atol=1e-10)
    np.testing.assert_allclose(rotation_error(-x,y),expected,atol=1e-10)

def test_upright_and_swing_pivot():
    q=qeuler(torch.tensor([[0.,-np.pi/2,0.]],dtype=torch.float64))
    center=torch.tensor([[.46,-.03,.54]],dtype=torch.float64)
    np.testing.assert_allclose(qrot(q,torch.tensor([[1.,0,0]],dtype=torch.float64)),[[0,0,1]],atol=1e-10)
    pos,rot=swing_pose(center,q,torch.tensor([.4],dtype=torch.float64))
    offset=torch.tensor([[-.04,0,0]],dtype=torch.float64)
    np.testing.assert_allclose(pos+qrot(rot,offset),center+qrot(q,offset),atol=1e-10)

def test_pose_servo_keeps_grasp_transform():
    w=torch.tensor([[.48,0,.64,0,0,0,1]],dtype=torch.float64)
    o=torch.tensor([[.48,.02,.54,0,0,0,1]],dtype=torch.float64)
    goal=torch.tensor([[.49,.02,.54]],dtype=torch.float64)
    q=qeuler(torch.tensor([[.03,.04,.05]],dtype=torch.float64))
    pos,rot=feedback_wrist_pose(w,o,goal,q,torch.zeros((1,12),dtype=torch.float64))
    np.testing.assert_allclose(pos+qrot(rot,o[:,:3]-w[:,:3]),goal,atol=1e-10)
    np.testing.assert_allclose(rotation_error(rot,q),0,atol=1e-10)

def test_rigid_swing_is_not_slip():
    wrist=torch.tensor([[.4,0,.6,0,0,0,1]],dtype=torch.float64)
    tool=torch.tensor([[.5,.02,.5,0,0,0,1]],dtype=torch.float64)
    velocity=torch.tensor([[.1,.2,.3,.4,.5,.6]],dtype=torch.float64)
    tool_velocity=velocity.clone()
    tool_velocity[:,:3]+=torch.linalg.cross(velocity[:,3:],tool[:,:3]-wrist[:,:3])
    linear,angular=relative_grasp_velocity(wrist,velocity,tool,tool_velocity)
    np.testing.assert_allclose(linear,0,atol=1e-10);np.testing.assert_allclose(angular,0,atol=1e-10)

if __name__=='__main__':
    for f in (test_shortest_orientation_errors,test_upright_and_swing_pivot,test_pose_servo_keeps_grasp_transform,test_rigid_swing_is_not_slip):f()
    print('4 pose geometry tests passed')
