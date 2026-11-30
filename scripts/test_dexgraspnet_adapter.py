"""Independent checks against analytic distances, finite differences and MuJoCo FK."""
import mujoco,numpy as np,torch,trimesh
from scipy.spatial.transform import Rotation
from dexgraspnet_geometry import MeshDistance
from dexgraspnet_psyonic import PsyonicHand,MOTORS

def check_distance():
    field=MeshDistance(trimesh.creation.box(extents=(.1,.1,.1)),'cpu')
    points=torch.tensor([[.06,.01,.02],[.02,.01,0.],[.08,.07,0.]],requires_grad=True)
    distance,normals=field.distance(points,True)
    np.testing.assert_allclose(distance.detach(),[-.01,.03,-np.sqrt(.03**2+.02**2)],atol=2e-6)
    gradient=torch.autograd.grad(distance.sum(),points)[0].numpy()
    expected=np.array([[-1,0,0],[-1,0,0],[-.03,-.02,0]/np.sqrt(.03**2+.02**2)],dtype=float)
    np.testing.assert_allclose(gradient,expected,atol=2e-5)
    loss=distance.square().sum()+.01*normals.square().sum()
    # A second fresh graph checks a normal-dependent gradient against finite differences.
    x=points.detach().clone().requires_grad_()
    def f(p):
        d,n=field.distance(p,True);return d.sum()+.01*n[:,0].sum()
    analytic=torch.autograd.grad(f(x),x)[0].numpy();numeric=np.zeros_like(analytic)
    for i in range(len(x)):
        for j in range(3):
            delta=torch.zeros_like(x);delta[i,j]=1e-5
            numeric[i,j]=float((f(x.detach()+delta)-f(x.detach()-delta))/(2e-5))
    np.testing.assert_allclose(analytic,numeric,atol=4e-4)

def check_fk():
    hand=PsyonicHand('cpu');m=hand.model;data=mujoco.MjData(m);rng=np.random.default_rng(61)
    for _ in range(3):
        q=rng.uniform(hand.joints_lower.numpy()+.05,hand.joints_upper.numpy()-.05)
        for name,value in zip(MOTORS,q):
            j=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,name);data.qpos[m.jnt_qposadr[j]]=value
        for f in ('index','middle','ring','pinky'):
            j=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,f+'_pip');data.qpos[m.jnt_qposadr[j]]=np.clip(.72349796+1.05851325*q[MOTORS.index(f+'_mcp')],.767,2.609)
        mujoco.mj_forward(m,data);origin=data.xpos[hand.root];R=data.xmat[hand.root].reshape(3,3)
        fk=hand.fk(torch.tensor(q[None],dtype=torch.float32))
        for i in hand.bodies:
            expected=np.eye(4);expected[:3,:3]=R.T@data.xmat[i].reshape(3,3);expected[:3,3]=R.T@(data.xpos[i]-origin)
            np.testing.assert_allclose(fk[hand.names[i]].get_matrix()[0].detach(),expected,atol=2e-6)
    # PIP coupling must propagate a real gradient through the independent MCP.
    q=torch.tensor(q[None],dtype=torch.float32,requires_grad=True)
    point=hand.fk(q)['index_int_dist'].get_matrix()[:,:3,3].sum()
    g=torch.autograd.grad(point,q)[0];assert torch.isfinite(g).all() and abs(float(g[0,0]))>1e-4

if __name__=='__main__':check_distance();check_fk();print('Analytic distance, distance/normal gradients and all-link coupled FK checks passed')
