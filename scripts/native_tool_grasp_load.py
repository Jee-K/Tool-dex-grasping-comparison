"""Native hand-only PhysX evaluation on the five full-scale v3 tools.

A contact can contribute only when the physical tool touches a hand link. Each
load starts in a fresh environment restored from one scored ten-second hold.
Run with ./isaacgym.sh for the released Preview 4 hand assets.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import argparse
from native_tool_metrics import score, load_settle
import json
from pathlib import Path

from isaacgym import gymapi, gymtorch
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from native_tool_hand_cases import OUT, TOOLS, config, cases
from grasp_robustness_protocol import conditions, wrench

HZ=60
DT=1/HZ
TABLE=.4
def pose(p):
    return gymapi.Transform(gymapi.Vec3(*p[:3]),gymapi.Quat(*p[3:]))

def compose(p,q):
    r=Rotation.from_quat(p[3:])
    return np.r_[p[:3]+r.apply(q[:3]),(r*Rotation.from_quat(q[3:])).as_quat()]

def report(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False))
    temp.replace(path)

def array(x):
    return np.asarray(x,dtype=np.float32)

def vertices(asset):
    # Clearance against the collision pieces uses their actual vertices.
    return array([[float(n) for n in l.split()[1:4]] for path in asset['collision_parts']
                  for l in Path(path).read_text().splitlines() if l.startswith('v ')])

class NativeBatch:
    def __init__(self,method,asset,starts,load_rows=False):
        self.g=gymapi.acquire_gym()
        g=self.g
        sp=gymapi.SimParams();sp.dt=DT;sp.substeps=4;sp.up_axis=gymapi.UP_AXIS_Z
        sp.gravity=gymapi.Vec3(0,0,-9.81);sp.physx.solver_type=1;sp.physx.num_threads=4
        sp.physx.num_position_iterations=8;sp.physx.num_velocity_iterations=2
        sp.physx.contact_offset=.002;sp.physx.rest_offset=0
        sp.physx.contact_collection=gymapi.ContactCollection.CC_ALL_SUBSTEPS
        # CPU PhysX exposes pair-resolved contact forces; the GPU-pipeline net
        # force can cancel opposing fingertips and cannot identify both bodies.
        sp.physx.use_gpu=False;sp.use_gpu_pipeline=False
        self.sim=g.create_sim(0,-1,gymapi.SIM_PHYSX,sp)
        if not self.sim:raise RuntimeError('PhysX initialization failed')
        base,filename,kp,kd,palm=config(method)
        hand_opt=gymapi.AssetOptions();hand_opt.fix_base_link=True;hand_opt.disable_gravity=True
        hand_opt.collapse_fixed_joints=method in ('dexgraspnet','dro')
        if method=='gendexgrasp':
            hand_opt.armature=.01;hand_opt.density=10000
            hand_opt.override_com=True;hand_opt.override_inertia=True
            hand_opt.vhacd_enabled=True;hand_opt.vhacd_params.resolution=1000000
        if method=='dexfuncgrasp':hand_opt.armature=.01
        hand=g.load_asset(self.sim,str(base),filename,hand_opt)
        obj_opt=gymapi.AssetOptions();obj_opt.override_com=False;obj_opt.override_inertia=False
        tool_path=Path(asset['urdf'])
        obj=g.load_asset(self.sim,str(tool_path.parent),tool_path.name,obj_opt)
        names=g.get_asset_dof_names(hand)
        self.names=names
        self.body_names=g.get_asset_rigid_body_names(hand)
        self.palm=self.body_names.index(palm)
        assert g.get_asset_rigid_body_count(obj)==1
        if g.get_asset_rigid_shape_count(obj)!=len(asset['collision_parts']):
            raise ValueError('Mismatch in tool collision pieces')
        self.n=len(starts);self.obj_id=len(self.body_names)
        self.nbody=self.obj_id+1
        self.envs=[];self.target=[];self.initial=[]
        for i,start in enumerate(starts):
            env=g.create_env(self.sim,gymapi.Vec3(-1,-1,-.5),gymapi.Vec3(1,1,1.5),max(1,int(np.sqrt(self.n))))
            self.envs.append(env)
            h=g.create_actor(env,hand,pose(start['hand']),'hand',i,{'dexfuncgrasp':1,'gendexgrasp':0}.get(method,-1))
            o=g.create_actor(env,obj,pose(start['object']),'tool',i,0)
            props=g.get_actor_dof_properties(env,h)
            props['driveMode'].fill(gymapi.DOF_MODE_POS)
            props['stiffness'].fill(kp);props['damping'].fill(kd)
            if method=='gendexgrasp':props['velocity'].fill(.8)
            g.set_actor_dof_properties(env,h,props)
            for actor in [h,o]:
                shapes=g.get_actor_rigid_shape_properties(env,actor)
                for shape in shapes:shape.friction=asset['friction'];shape.restitution=0.
                g.set_actor_rigid_shape_properties(env,actor,shapes)
            mass=g.get_actor_rigid_body_properties(env,o)[0].mass
            if not np.isclose(mass,asset['mass_kg'],rtol=.002):raise ValueError(f'Tool mass readback {mass}, expected {asset["mass_kg"]}')
            idx=[names.index(n) for n in start['names']] if start['names'] is not None else np.arange(len(names))
            initial=array(start['initial']);target=array(start['target'])
            if len(initial)!=len(idx) or len(idx)!=len(names):raise ValueError(f'Unexpected hand coordinates {names}')
            state=np.zeros(len(names),dtype=gymapi.DofState.dtype);state['pos'][idx]=initial
            g.set_actor_dof_states(env,h,state,gymapi.STATE_ALL)
            targets=np.zeros(len(names),dtype=np.float32);targets[idx]=target
            g.set_actor_dof_position_targets(env,h,targets)
            self.target.append(targets);self.initial.append(state['pos'].copy())
        g.prepare_sim(self.sim)
        self.bodies=gymtorch.wrap_tensor(g.acquire_rigid_body_state_tensor(self.sim)).reshape(self.n,self.nbody,13)
        self.dofs=gymtorch.wrap_tensor(g.acquire_dof_state_tensor(self.sim)).reshape(self.n,len(names),2)
        self.roots=gymtorch.wrap_tensor(g.acquire_actor_root_state_tensor(self.sim)).reshape(self.n,2,13)
        self.refresh()
        # Gym's prepare_sim performs a warm-up physics tick. Reset the full
        # tool state and hand DOFs after that tick, including cloned load cases.
        self.obj_actor_indices=torch.arange(1,2*self.n,2,dtype=torch.int32)
        self.tool_start=torch.zeros_like(self.roots[:,1])
        self.tool_start[:,:7]=torch.from_numpy(array([s['object'] for s in starts]))
        self.pin()
        self.dofs[:,:,0]=torch.from_numpy(np.stack(self.initial))
        self.dofs[:,:,1]=0
        g.set_dof_state_tensor(self.sim,gymtorch.unwrap_tensor(self.dofs))
        self.refresh()
        self.force=torch.zeros((self.n,self.nbody,3));self.torque=torch.zeros_like(self.force)
        self.targets=torch.tensor(np.stack(self.target),dtype=torch.float32)
        self.verts=vertices(asset)
        self.asset=asset
        expected_pos=np.array([s['object'][:3] for s in starts])
        if not np.allclose(self.roots[:,1,:3].numpy(),expected_pos,atol=1e-4):raise ValueError(f'Initial tool positions {self.tool_start[:4,:3]} vs {expected_pos[:4]}')
        self.starts=starts

    def refresh(self):
        for fn in [self.g.refresh_rigid_body_state_tensor,self.g.refresh_actor_root_state_tensor,self.g.refresh_dof_state_tensor]:
            fn(self.sim)

    def pin(self):
        self.roots[:,1]=self.tool_start
        self.g.set_actor_root_state_tensor_indexed(self.sim,gymtorch.unwrap_tensor(self.roots),gymtorch.unwrap_tensor(self.obj_actor_indices),self.n)

    def step(self,pin=False,ft=None):
        if pin:self.pin()
        if ft is not None:
            self.force[:,self.obj_id]=torch.as_tensor(ft[:,:3],dtype=torch.float32)
            self.torque[:,self.obj_id]=torch.as_tensor(ft[:,3:],dtype=torch.float32)
            ok=self.g.apply_rigid_body_force_tensors(self.sim,gymtorch.unwrap_tensor(self.force),gymtorch.unwrap_tensor(self.torque),gymapi.ENV_SPACE)
            if not ok:raise RuntimeError('PhysX rejected tool wrenches')
        self.g.simulate(self.sim);self.g.fetch_results(self.sim,True);self.refresh()
        if pin:self.pin()

    def observe(self):
        obj=self.roots[:,1,:7].numpy()
        hand=self.bodies[:,self.palm,:7].numpy()
        palm=Rotation.from_quat(hand[:,3:]).inv()
        orientation=Rotation.from_quat(obj[:,3:])
        relative_p=palm.apply(obj[:,:3]-hand[:,:3])
        relative_q=(palm*orientation).as_quat()
        # Only the vertical component of each rotated vertex is needed.
        lowest=obj[:,2]+np.min(orientation.as_matrix()[:,2,:] @ self.verts.T,axis=1)
        return relative_p,relative_q,lowest,obj[:,2]
    def touching(self):
        out=np.zeros(self.n,dtype=bool)
        for i,env in enumerate(self.envs):
            # Consume the binding's env-local view before requesting another.
            pair=self.g.get_env_rigid_contacts(env)
            h0,h1=pair['body0'],pair['body1']
            mask=((h0==self.obj_id)&(h1>=0)&(h1<self.obj_id))|((h1==self.obj_id)&(h0>=0)&(h0<self.obj_id))
            if mask.any():
                body=np.where(h0[mask]==self.obj_id,h1[mask],h0[mask])
                normals=pair['normal'][mask]
                normal=np.column_stack([normals[k] for k in ('x','y','z')])
                force=np.zeros((self.obj_id,3))
                magnitude=pair['lambda'][mask]*np.where(h0[mask]==self.obj_id,1,-1)
                np.add.at(force,body,normal*magnitude[:,None])
                out[i]=np.linalg.norm(force,axis=1).sum()>.1
        return out
    def set_targets(self,t):
        self.g.set_dof_position_target_tensor(self.sim,gymtorch.unwrap_tensor(t.contiguous()))
    def close(self):
        self.g.destroy_sim(self.sim)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method',choices=['dexgraspnet','dexfuncgrasp','gendexgrasp','dro'],required=True)
    parser.add_argument('--tool',choices=list(TOOLS),required=True)
    parser.add_argument('--seed',type=int,default=81)
    parser.add_argument('--limit',type=int,default=32)
    parser.add_argument('--output',type=Path,default=OUT/'physics')
    args=parser.parse_args()
    out=args.output/args.method/str(args.seed)/args.tool
    asset=TOOLS[args.tool];rng=np.random.default_rng(args.seed)
    proposals=cases(args.method,args.tool)[:args.limit]
    xy=rng.uniform(-.015,.015,(len(proposals),2));yaw=rng.uniform(-15,15,len(proposals))
    starts=[];height=TABLE-asset['bounds_m'][0][2]
    for i,(p,q0,target,names) in enumerate(proposals):
        obj=np.r_[xy[i],height+.25,Rotation.from_euler('z',yaw[i],degrees=True).as_quat()]
        starts.append(dict(trial=i,hand=compose(obj,p),object=obj,initial=q0,target=target,names=names))
    sim=NativeBatch(args.method,asset,starts);sim.floor_centers=height
    try:
        # Fixed tool during candidate closure. It is free under gravity thereafter.
        for t in range(180):
            if args.method=='dexfuncgrasp' and args.tool=='screwdriver' and t in (0,60,78,96):
                targ=torch.zeros_like(sim.targets)
                if t==60:
                    cols=[16,11,7,3];targ[:,cols]=sim.targets[:,cols]*.5;targ[:,20]=sim.targets[:,20];targ[:,19]=-.6228
                if t==78:
                    cols=[16,17,11,12,7,8,3,4,22];targ[:,cols]=sim.targets[:,cols]*.5;targ[:,20]=sim.targets[:,20]
                if t==96:targ=sim.targets
                sim.set_targets(targ)
            sim.step(pin=True)
        for _ in range(120):sim.step()
        result=score(sim,600,None)
        restores={}
        for i,row in enumerate(result):
            row['trial']=i
            if row['success']:
                restores[i]=dict(hand=starts[i]['hand'],object=sim.roots[i,1,:7].numpy().copy(),
                                 initial=sim.dofs[i,:,0].numpy().copy(),target=sim.targets[i].numpy().copy(),names=sim.names)
        report(out/'retention.json',dict(method=args.method,tool=args.tool,seed=args.seed,trials=result,retained=len(restores),attempts=len(result),
            hand_asset=str(config(args.method)[0]/config(args.method)[1]),arm='published hand-only setup',mass_kg=asset['mass_kg'],
            friction=asset['friction'],engine='Isaac Gym Preview 4 / PhysX CPU',closure_s=3,settle_s=2,hold_s=10,
            threshold='1 cm, 15 degrees; 90% hand contact, last 1 s stable, airborne clearance; 100 ms velocity window'))
    finally:sim.close()
    load_results=[]
    # Each clone receives exactly one world-frame condition from a saved state.
    for k in range(0,len(restores),4):
        subset=list(restores)[k:k+4]
        jobs=[(i,c) for i in subset for c in conditions()]
        sim=NativeBatch(args.method,asset,[restores[i] for i,c in jobs],load_rows=True);sim.floor_centers=height
        try:
            stable=load_settle(sim)
            limits=np.stack([np.concatenate(wrench(c,asset['mass_kg'])) for i,c in jobs])
            measured=score(sim,660,limits,True)
            for j,((i,c),row) in enumerate(zip(jobs,measured)):
                row.update(trial=i,condition=c['name'],settled=bool(stable[j]),success=bool(stable[j] and row['success']))
                load_results.append(row)
        finally:sim.close()
    winners=[i for i in restores if sum(r['success'] for r in load_results if r['trial']==i)==18]
    assert len(load_results)==18*len(restores)
    summary=dict(method=args.method,tool=args.tool,seed=args.seed,attempts=len(result),retained=len(restores),all18=len(winners),
                 all18_indices=winners,load_trials=len(load_results))
    report(out/'loads.json',dict(summary=summary,conditions=load_results))
    print('COMPLETED',summary,flush=True)
if __name__=='__main__':main()
