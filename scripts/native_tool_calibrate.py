"""Reference tests for the force units and world-frame load path in the hand-only screen."""
import json
import xml.etree.ElementTree as ET
from isaacgym import gymapi
import numpy as np
from native_tool_hand_cases import TOOLS,OUT,cases
from native_tool_grasp_load import NativeBatch,DT,report
from grasp_robustness_protocol import conditions,wrench

def forces():
    asset=TOOLS['hammer'];q0,target,names=cases('dexfuncgrasp','hammer')[0][1:]
    start=dict(hand=[-.8,-.8,1,0,0,0,1],object=[0,0,1.,0,0,0,1],initial=q0,target=target,names=names)
    batch=NativeBatch('dexfuncgrasp',asset,[start]*4)
    try:
        chosen=[next(c for c in conditions() if c['name']==s) for s in ['gravity_nz','gravity_pz','pull_px','twist_px']]
        ft=np.stack([np.concatenate(wrench(c,asset['mass_kg'])) for c in chosen])
        v0=batch.roots[:,1,7:13].numpy().copy()
        batch.step(ft=ft)
        acceleration=(batch.roots[:,1,7:13].numpy()-v0)/DT
        inertia=float(ET.parse(asset['urdf']).find('.//inertia').attrib['ixx'])
        measured=acceleration[[0,1,2,3],[2,2,0,3]]
        expected=np.array([-9.81,9.81,5./asset['mass_kg'],.1/inertia])
        if not np.allclose(measured,expected,rtol=.025):raise RuntimeError((measured,expected))
        assert not batch.touching().any()
        return dict(conditions=[c['name'] for c in chosen],measured=measured.tolist(),expected=expected.tolist())
    finally:batch.close()
def normal():
    g=gymapi.acquire_gym();params=gymapi.SimParams();params.dt=DT;params.substeps=4
    params.up_axis=gymapi.UP_AXIS_Z;params.gravity=gymapi.Vec3(0,0,-9.81)
    params.physx.contact_collection=gymapi.ContactCollection.CC_ALL_SUBSTEPS
    sim=g.create_sim(0,-1,gymapi.SIM_PHYSX,params)
    try:
        opts=gymapi.AssetOptions();opts.fix_base_link=True
        base=g.create_box(sim,.5,.5,.1,opts)
        box=g.create_box(sim,.1,.1,.1,gymapi.AssetOptions())
        envs=[]
        for i in range(2):
            e=g.create_env(sim,gymapi.Vec3(-1,-1,0),gymapi.Vec3(1,1,2),2);envs.append(e)
            g.create_actor(e,base,gymapi.Transform(),'base',i,0)
            t=gymapi.Transform();t.p.z=.1001;b=g.create_actor(e,box,t,'box',i,0)
            assert abs(g.get_actor_rigid_body_properties(e,b)[0].mass-1.)<1e-4
        g.prepare_sim(sim)
        for _ in range(120):g.simulate(sim);g.fetch_results(sim,True)
        readings=[float(g.get_env_rigid_contacts(e)['lambda'].sum()) for e in envs]
        assert np.allclose(readings,9.81,rtol=.01),readings
        return readings
    finally:g.destroy_sim(sim)
if __name__=='__main__':
    data=dict(hand_contact_reference_1kg_N=normal(),unconstrained_hammer=forces())
    report(OUT/'calibration.json',data);print(data)
