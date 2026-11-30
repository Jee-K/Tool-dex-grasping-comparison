"""Actual six-control Ability point-cloud/FK adapter for released D(R,O) Grasp."""
import json,sys,xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
import mujoco,numpy as np,torch,trimesh
from scipy.spatial.transform import Rotation
from dexgraspnet_psyonic import PsyonicHand,ROOT,MOTORS
REPO=ROOT/'vendor/DRO-Grasp'
sys.path.insert(0,str(REPO))
from model.network import Network
from model.encoder import Encoder
from utils.pretrain_utils import dist2weight,infonce_loss,mean_order
from utils.multilateration import multilateration
from utils.se3_transform import compute_link_pose

class AbilityDRO(PsyonicHand):
    def __init__(self,device='cuda:0',seed=91):
        super().__init__(device,seed);self.links_pc={};self.points_by_body={};rng=np.random.default_rng(seed);n=len(self.geometry)
        for i,body in enumerate(self.geometry):
            mesh=trimesh.util.concatenate(self.mesh[self.names[body]]);count=512//n+int(i<512%n)
            points,_=trimesh.sample.sample_surface(mesh,count,seed=rng);value=torch.tensor(points,dtype=torch.float32,device=device)
            self.links_pc[self.names[body]]=value;self.points_by_body[body]=value
        assert sum(len(v) for v in self.links_pc.values())==512
    def cloud(self,q):
        self.set_parameters(q);return torch.cat([self.transform(points,body) for body,points in self.points_by_body.items()],1)
    def initial(self,q=None,n=1):
        if q is not None:
            out=q.clone();direction=-q[:,:3].detach().cpu().numpy();length=np.linalg.norm(direction,axis=-1,keepdims=True)
            direction=np.where(length>1e-8,direction/np.maximum(length,1e-8),np.array([0.,0.,1.]))
            axis=np.random.randn(len(q),3);axis-=(axis*direction).sum(-1,keepdims=True)*direction;axis/=np.maximum(np.linalg.norm(axis,axis=-1,keepdims=True),1e-8)
            R=Rotation.from_rotvec(axis*np.random.uniform(0,np.pi/6,(len(q),1))).as_matrix()
            rotations=torch.tensor(R,dtype=q.dtype,device=q.device)
            out[:,3:6]=(rotations@q[:,3:6,None]).squeeze(-1);out[:,6:9]=(rotations@q[:,6:9,None]).squeeze(-1)
        else:
            out=torch.zeros((n,15),device=self.device);R=torch.tensor(Rotation.random(n).as_matrix(),device=self.device,dtype=torch.float32)
            out[:,3:6]=R[:,:,0];out[:,6:9]=R[:,:,1]
        portion=torch.empty(len(out),1,device=self.device).uniform_(.65,.85)
        out[:,9:]=self.joints_lower*portion+self.joints_upper*(1-portion)
        return out

def network(mode='train',pretrained=None,device='cuda:0'):
    cfg=SimpleNamespace(emb_dim=512,latent_dim=64,pretrain=None,center_pc=True,block_computing=True)
    net=Network(cfg,mode).to(device)
    if pretrained is not None:
        net.encoder_robot.load_state_dict(torch.load(pretrained,map_location=device,weights_only=True));net.cfg.pretrain=str(pretrained)
        net.encoder_robot.requires_grad_(False)
    return net

def register_hand():
    out=ROOT/'artifacts/dro-grasp/ability-model';out.mkdir(parents=True,exist_ok=True);hand=AbilityDRO('cpu');m=hand.model
    robot=ET.Element('robot',name='psyonic_ability');ET.SubElement(robot,'link',name='world')
    previous='world'
    for axis,name in zip(np.eye(3).tolist()+np.eye(3).tolist(),('world_tx','world_ty','world_tz','world_rx','world_ry','world_rz')):
        child=name+'_link';ET.SubElement(robot,'link',name=child);j=ET.SubElement(robot,'joint',name=name,type='prismatic' if '_t' in name else 'revolute')
        ET.SubElement(j,'parent',link=previous);ET.SubElement(j,'child',link=child);ET.SubElement(j,'axis',xyz=' '.join(map(str,axis)));ET.SubElement(j,'limit',lower='-6.2831853',upper='6.2831853',effort='1',velocity='1');previous=child
    annotations={}
    for body in hand.bodies:
        name=hand.names[body];link=ET.SubElement(robot,'link',name=name)
        if body in hand.geometry:
            mesh=trimesh.util.concatenate(hand.mesh[name]);mesh.export(out/(name+'.stl'))
            for tag in ('visual','collision'):
                ET.SubElement(ET.SubElement(ET.SubElement(link,tag),'geometry'),'mesh',filename=str(out/(name+'.stl')))
        jnt=int(m.body_jntadr[body]) if m.body_jntnum[body] else None
        joint_name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,jnt) if jnt is not None else name+'_fixed'
        j=ET.SubElement(robot,'joint',name=joint_name,type='revolute' if jnt is not None else 'fixed')
        ET.SubElement(j,'parent',link=previous if body==hand.root else hand.names[int(m.body_parentid[body])]);ET.SubElement(j,'child',link=name)
        R=Rotation.from_quat(m.body_quat[body][[1,2,3,0]]).as_euler('xyz')
        ET.SubElement(j,'origin',xyz=' '.join(map(str,m.body_pos[body] if body!=hand.root else [0,0,0])),rpy=' '.join(map(str,R if body!=hand.root else [0,0,0])))
        if jnt is not None:
            ET.SubElement(j,'axis',xyz=' '.join(map(str,m.jnt_axis[jnt])));lo,hi=m.jnt_range[jnt]
            if joint_name in MOTORS and joint_name!='thumb_cmc':hi=min(hi,1.4)
            ET.SubElement(j,'limit',lower=str(lo),upper=str(hi),effort='1',velocity='1.5')
            if joint_name.endswith('_pip'):ET.SubElement(j,'mimic',joint=joint_name.replace('_pip','_mcp'),multiplier='1.05851325',offset='.72349796')
            annotations[name]=dict(joint=joint_name,positive_axis_local=m.jnt_axis[jnt].tolist())
    ET.ElementTree(robot).write(out/'ability.urdf',encoding='unicode',xml_declaration=True)
    np.savez_compressed(out/'link-points.npz',**{k:v.numpy() for k,v in hand.links_pc.items()})
    record=dict(robot='psyonic_ability',urdf=str(out/'ability.urdf'),point_cloud=str(out/'link-points.npz'),removed_links=[],link_dir=annotations,
                motor_names=MOTORS,points=512,adapter='Validated manufacturer FK; actual six independent controls and clipped PIP coupling',
                urdf_note='URDF mimic expresses linear interior; actual optimizer/FK additionally clips PIPs at [.767,2.609]',
                execution='Shared UR5e approach/closure controller; stock free-hand link-direction controller is not used')
    (out/'adapter.json').write_text(json.dumps(record,indent=2)+'\n');return record

if __name__=='__main__':print(json.dumps(register_hand(),indent=2))
