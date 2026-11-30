"""PSYONIC HandModel/ObjectModel interface for the official DexGraspNet optimizer.

Six independent controls; four PIP angles follow the same manufacturer coupling
as the Isaac scene. FK and collision geometry are derived from its actual MJCF.
"""
import importlib.util
import os
from pathlib import Path
import mujoco,numpy as np,torch,trimesh
from scipy.spatial.transform import Rotation
from dexgraspnet_geometry import MeshDistance,ConvexUnionDistance
ROOT=Path(__file__).resolve().parents[1]
MOTORS=('index_mcp','middle_mcp','ring_mcp','pinky_mcp','thumb_mcp','thumb_cmc')

def upstream(name):
    file=ROOT/'vendor/DexGraspNet-table/grasp_generation/utils'/f'{name}.py'
    spec=importlib.util.spec_from_file_location('dgn_'+name,file);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
rotation6d=upstream('rot6d').robust_compute_rotation_matrix_from_ortho6d

def axis_rotation(axis,angle):
    # Rodrigues with a fixed local hinge axis.
    x,y,z=axis;zero=torch.zeros((),device=angle.device,dtype=angle.dtype)
    K=torch.stack((zero,-z,y,z,zero,-x,-y,x,zero)).reshape(3,3)
    return torch.eye(3,device=angle.device)[None]+angle.sin()[:,None,None]*K+(1-angle.cos())[:,None,None]*(K@K)

class Status:
    def __init__(self,matrix):self.matrix=matrix
    def get_matrix(self):return self.matrix

class Chain:
    def __init__(self,hand):self.hand=hand
    def forward_kinematics(self,q):return self.hand.fk(q)

class PsyonicHand:
    def __init__(self,device='cuda:0',seed=1):
        self.device=torch.device(device);self.n_dofs=6
        self.model=mujoco.MjModel.from_xml_path(str(ROOT/'artifacts/tabletop-grasp/ur5e_ability.xml'))
        m=self.model;root=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'ability_hand')
        selected=[]
        for i in range(root,m.nbody):
            parent=i
            while parent>root:parent=int(m.body_parentid[parent])
            if parent==root:selected.append(i)
        self.root=root;self.bodies=selected;self.names={i:mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,i) for i in selected}
        self.motor_indices={n:i for i,n in enumerate(MOTORS)}
        jids=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n) for n in MOTORS]
        lower=m.jnt_range[jids,0];upper=m.jnt_range[jids,1].copy()
        self.range_profile=os.environ.get('GRASP_HAND_RANGE','legacy')
        if self.range_profile not in ('legacy','manufacturer'):raise ValueError(self.range_profile)
        if self.range_profile=='legacy':upper[:5]=np.minimum(upper[:5],1.4)
        self.joints_lower=torch.tensor(lower,dtype=torch.float32,device=device);self.joints_upper=torch.tensor(upper,dtype=torch.float32,device=device)
        self.body_pose={};self.body_joint={};self.mesh={};self.candidates={};self.surface={};self.geometry={}
        self.rng=np.random.default_rng(seed);self.chain=Chain(self)
        for i in selected:
            matrix=np.eye(4);matrix[:3,:3]=Rotation.from_quat(m.body_quat[i][[1,2,3,0]]).as_matrix();matrix[:3,3]=m.body_pos[i]
            self.body_pose[i]=torch.tensor(matrix,dtype=torch.float32,device=device)
            if m.body_jntnum[i]:
                j=int(m.body_jntadr[i]);self.body_joint[i]=(mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j),torch.tensor(m.jnt_axis[j],dtype=torch.float32,device=device))
            meshes=[];contacts=[]
            for g in range(m.ngeom):
                if m.geom_bodyid[g]!=i or not m.geom_contype[g]:continue
                typ=m.geom_type[g]
                if typ==mujoco.mjtGeom.mjGEOM_MESH:
                    mi=m.geom_dataid[g];va=m.mesh_vertadr[mi];vn=m.mesh_vertnum[mi];fa=m.mesh_faceadr[mi];fn=m.mesh_facenum[mi]
                    mesh=trimesh.Trimesh(m.mesh_vert[va:va+vn].copy(),m.mesh_face[fa:fa+fn].copy(),process=True)
                elif typ==mujoco.mjtGeom.mjGEOM_CYLINDER:mesh=trimesh.creation.cylinder(radius=m.geom_size[g,0],height=2*m.geom_size[g,1],sections=24)
                else:raise ValueError(f'Unhandled collision geometry {typ}')
                T=np.eye(4);T[:3,:3]=Rotation.from_quat(m.geom_quat[g][[1,2,3,0]]).as_matrix();T[:3,3]=m.geom_pos[g];mesh.apply_transform(T)
                mesh=mesh.convex_hull;meshes.append(mesh)
                if mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g)!='wrist_coll':
                    pts,_=trimesh.sample.sample_surface(mesh,24,seed=self.rng);contacts.append(pts)
            if not meshes:continue
            self.mesh[self.names[i]]=meshes
            self.geometry[i]=[MeshDistance(mesh,device) for mesh in meshes]
            self.surface[i]=torch.tensor(np.concatenate([np.asarray(x.vertices) for x in meshes]),dtype=torch.float32,device=device)
            # FSR sites are sensor-volume centers, 2--6mm inside the colliders.
            # Contact optimization needs skin points, not those internal centers.
            sites=m.site_pos[m.site_bodyid==i]
            if len(sites):
                skin=trimesh.util.concatenate(meshes)
                projected,_,_=trimesh.proximity.closest_point_naive(skin,sites)
                contacts.append(projected)
            self.candidates[i]=torch.tensor(np.concatenate(contacts) if contacts else np.zeros((0,3)),dtype=torch.float32,device=device)
        self.contact_body=torch.cat([torch.full((len(self.candidates[i]),),i,dtype=torch.long,device=device) for i in self.candidates])
        self.n_contact_candidates=len(self.contact_body)
        self.global_index_to_link_index=self.contact_body
        self.hand_pose=None;self.contact_point_indices=None

    def fk(self,q):
        q=q.clamp(self.joints_lower,self.joints_upper);n=len(q);status={}
        eye=torch.eye(4,device=q.device).expand(n,-1,-1)
        for i in self.bodies:
            if i==self.root:matrix=eye
            else:
                matrix=status[self.names[int(self.model.body_parentid[i])]].get_matrix()@self.body_pose[i]
                if i in self.body_joint:
                    name,axis=self.body_joint[i]
                    if name.endswith('_pip'):angle=(.72349796+1.05851325*q[:,self.motor_indices[name.replace('_pip','_mcp')]]).clamp(.767,2.609)
                    else:angle=q[:,self.motor_indices[name]]
                    motion=eye.clone();motion[:,:3,:3]=axis_rotation(axis,angle);matrix=matrix@motion
            status[self.names[i]]=Status(matrix)
        return status

    def set_parameters(self,hand_pose,contact_point_indices=None):
        self.hand_pose=hand_pose
        if hand_pose.requires_grad:hand_pose.retain_grad()
        self.global_translation=hand_pose[:,:3];self.global_rotation=rotation6d(hand_pose[:,3:9])
        self.current_status=self.fk(hand_pose[:,9:])
        if contact_point_indices is not None:self.contact_point_indices=contact_point_indices
        if self.contact_point_indices is not None:
            candidates=[]
            for i in self.candidates:candidates.append(self.transform(self.candidates[i],i))
            all_points=torch.cat(candidates,1)
            self.contact_points=all_points.gather(1,self.contact_point_indices[:,:,None].expand(-1,-1,3))

    def transform(self,points,i):
        T=self.current_status[self.names[i]].get_matrix()
        local=points[None]@T[:,:3,:3].transpose(1,2)+T[:,None,:3,3]
        return local@self.global_rotation.transpose(1,2)+self.global_translation[:,None]

    def inverse_points(self,points,i):
        local=(points-self.global_translation[:,None])@self.global_rotation
        T=self.current_status[self.names[i]].get_matrix()
        return (local-T[:,None,:3,3])@T[:,:3,:3]

    def cal_distance(self,points):
        fields=[]
        for i in self.geometry:
            local=self.inverse_points(points,i)
            fields.extend(mesh.distance(local) for mesh in self.geometry[i])
        return torch.stack(fields).max(0).values

    def cal_dis_plane(self,plane):
        distances=[]
        for i in self.surface:
            points=self.transform(self.surface[i],i)
            distances.append(((points*plane[:,None,:3]).sum(-1)+plane[:,None,3]).min(-1).values)
        return torch.stack(distances,-1)

    def self_penetration(self):
        # Interior keypoints of non-adjacent links, excluding intentional joint overlap.
        points=[];owners=[]
        for i in self.surface:
            centroid=self.surface[i].mean(0,keepdim=True)
            points.append(self.transform(centroid,i));owners.append(i)
        points=torch.cat(points,1);penalties=[]
        for i in self.geometry:
            allowed=[j for j,b in enumerate(owners) if b!=i and self.model.body_parentid[b]!=i and self.model.body_parentid[i]!=b]
            if not allowed:continue
            local=self.inverse_points(points[:,allowed],i)
            inside=torch.stack([g.distance(local) for g in self.geometry[i]]).max(0).values
            penalties.append(inside.clamp_min(0).sum(-1))
        return torch.stack(penalties).sum(0)

    def get_surface_points(self):return torch.cat([self.transform(self.surface[i],i) for i in self.surface],1)

class ToolObject:
    def __init__(self,asset,batch_size,device='cuda:0',num_samples=512,seed=1):
        self.device=device;self.batch_size_each=batch_size
        self.mesh=trimesh.load(asset['collision'],force='mesh',process=True)
        self.distance_field=ConvexUnionDistance([trimesh.load(file,force='mesh') for file in asset['collision_parts']],device)
        self.object_scale_tensor=torch.ones((1,batch_size),device=device)
        points,_=trimesh.sample.sample_surface(self.mesh,num_samples,seed=seed)
        self.surface_points_tensor=torch.tensor(points,dtype=torch.float32,device=device)[None].expand(batch_size,-1,-1)
        self.plane_parameters=torch.tensor([0.,0.,1.,-asset['bounds_m'][0][2]],device=device).expand(batch_size,-1)
    def cal_distance(self,points):return self.distance_field.distance(points,with_normals=True)

class ToolBatch:
    def __init__(self,assets,batch_size,device='cuda:0',num_samples=2000,seed=1):
        self.device=device;self.batch_size_each=batch_size
        self.models=[ToolObject(asset,batch_size,device,num_samples,seed+i) for i,asset in enumerate(assets)]
        self.object_scale_tensor=torch.cat([x.object_scale_tensor for x in self.models],0)
        self.surface_points_tensor=torch.cat([x.surface_points_tensor for x in self.models],0)
        self.plane_parameters=torch.cat([x.plane_parameters for x in self.models],0)
    def cal_distance(self,points):
        distances=[];normals=[]
        for model,p in zip(self.models,points.split(self.batch_size_each)):
            d,n=model.cal_distance(p);distances.append(d);normals.append(n)
        return torch.cat(distances),torch.cat(normals)
