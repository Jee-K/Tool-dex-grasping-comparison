"""Inspect actual imported collider geometry/materials independently of FK checks."""
import argparse,json,os,sys
from pathlib import Path
from isaaclab.app import add_launcher_args,launch_simulation
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('artifacts/experiment-audit-v1/scene-audit'));add_launcher_args(p);a=p.parse_args()
import numpy as np,torch,trimesh
import isaaclab.sim as su
import native_grasp_task as ng
from grasp_benchmark_shared import custom_scene
from dexgraspnet_psyonic import PsyonicHand
ROOT=Path(__file__).resolve().parents[1]
def execute(sim):
    from pxr import Usd,UsdGeom,UsdPhysics,UsdShade
    asset=json.loads((ROOT/'artifacts/dexgraspnet/assets/manifest.json').read_text())[0]
    original=ng.scene_config;ng.scene_config=custom_scene(asset,original,'scene audit','static')
    try:e=ng.NativeGraspEnv(sim,1,81,scene='tabletop',full_hand_contacts=True)
    finally:ng.scene_config=original
    hand=PsyonicHand('cpu');stage=sim.stage;cache=UsdGeom.XformCache()
    bodies={name:next((x for x in Usd.PrimRange(stage.GetPrimAtPath('/World/envs/env_0/Robot')) if x.GetName()==name and x.HasAPI(UsdPhysics.RigidBodyAPI)),None) for name in hand.names.values()}
    meshes=[];materials=[];body_errors={}
    for name,prim in bodies.items():
        if not prim:continue
        world_body=np.asarray(cache.GetLocalToWorldTransform(prim));points=[]
        for child in Usd.PrimRange(prim,Usd.TraverseInstanceProxies()):
            if not child.HasAPI(UsdPhysics.CollisionAPI):continue
            owner=child
            while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
            if owner!=prim:continue
            if child.IsA(UsdGeom.Mesh):
                mesh=UsdGeom.Mesh(child);v=np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
                transform=np.asarray(cache.GetLocalToWorldTransform(child))@np.linalg.inv(world_body)
                local=(np.c_[v,np.ones(len(v))]@transform)[:,:3];points.append(local)
                meshes.append(dict(body=name,path=str(child.GetPath()),bounds=np.stack([local.min(0),local.max(0)]).tolist(),vertices=len(v)))
            binding=UsdShade.MaterialBindingAPI(child).ComputeBoundMaterial(materialPurpose='physics')[0]
            d=dict(body=name,collider=str(child.GetPath()),material=str(binding.GetPath()) if binding else None)
            if binding:
                api=UsdPhysics.MaterialAPI(binding.GetPrim());d.update(static_friction=api.GetStaticFrictionAttr().Get(),dynamic_friction=api.GetDynamicFrictionAttr().Get())
            materials.append(d)
        if points and name in hand.mesh:
            cloud=np.concatenate(points);expected=trimesh.util.concatenate(hand.mesh[name])
            _,dist,_=trimesh.proximity.closest_point_naive(expected,cloud)
            body_errors[name]=dict(max_imported_vertex_to_optimizer_surface_m=float(dist.max()),median_m=float(np.median(dist)),
                imported_bounds=np.stack([cloud.min(0),cloud.max(0)]).tolist(),optimizer_bounds=expected.bounds.tolist())
    for child in Usd.PrimRange(stage.GetPrimAtPath('/World/envs/env_0/Hammer'),Usd.TraverseInstanceProxies()):
        if not child.HasAPI(UsdPhysics.CollisionAPI):continue
        binding=UsdShade.MaterialBindingAPI(child).ComputeBoundMaterial(materialPurpose='physics')[0]
        d=dict(body='tool',collider=str(child.GetPath()),material=str(binding.GetPath()) if binding else None)
        if binding:
            api=UsdPhysics.MaterialAPI(binding.GetPrim());d.update(static_friction=api.GetStaticFrictionAttr().Get(),dynamic_friction=api.GetDynamicFrictionAttr().Get())
        materials.append(d)
    def array(name):
        try:
            v=getattr(e.robot.data,name);return (v.torch if hasattr(v,'torch') else v).cpu().tolist()
        except Exception as ex:return str(ex)
    report=dict(body_geometry=body_errors,colliders=meshes,materials=materials,joint_names=e.names,
        stiffness=array('joint_stiffness'),damping=array('joint_damping'),effort_limits=array('joint_effort_limits'),
        hardware_joint_limits=array('joint_pos_limits'),operational_lower=e.lower.cpu().tolist(),operational_upper=e.upper.cpu().tolist())
    a.output.mkdir(parents=True,exist_ok=True);(a.output/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print('SCENE AUDIT',json.dumps(report,indent=2),flush=True)
def main():
    cfg=su.SimulationCfg(device=a.device,dt=1/240,render_interval=4)
    with launch_simulation(cfg,a):execute(su.SimulationContext(cfg));sys.stdout.flush();os._exit(0)
if __name__=='__main__':main()
