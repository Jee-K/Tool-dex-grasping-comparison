"""The official GenDexGrasp CMapAdam with a six-control PSYONIC hand adapter."""
import importlib.util,sys,types
from pathlib import Path
import numpy as np,torch,trimesh
from scipy.spatial.transform import Rotation
from dexgraspnet_psyonic import PsyonicHand,ROOT,MOTORS
REPO=ROOT/'vendor/GenDexGrasp'
USE_FUSED_NEAREST=False

class GenDexHand(PsyonicHand):
    def __init__(self,batch_size,device,seed=71,surface_per_link=128):
        super().__init__(device,seed)
        self.batch_size=batch_size;self.revolute_joints=list(MOTORS)
        self.revolute_joints_q_lower=self.joints_lower[None].expand(batch_size,-1)
        self.revolute_joints_q_upper=self.joints_upper[None].expand(batch_size,-1)
        self.surface_samples={}
        rng=np.random.default_rng(seed)
        for body in self.geometry:
            mesh=trimesh.util.concatenate(self.mesh[self.names[body]])
            points,_=trimesh.sample.sample_surface(mesh,surface_per_link,seed=rng)
            self.surface_samples[body]=torch.tensor(points,dtype=torch.float32,device=device)
    def update_kinematics(self,q):self.set_parameters(q)
    def get_surface_points(self,q=None,downsample=True):
        if q is not None:self.update_kinematics(q)
        return torch.cat([self.transform(points,body) for body,points in self.surface_samples.items()],1)
    def get_surface_points_new(self,q=None,downsample=True):return self.get_surface_points(q,downsample)

def load_official_optimizer():
    # The published optimizer imports a hand-model factory which instantiates
    # only its five known hands. Supply our model through that same interface,
    # without importing their unrelated URDF/visualization dependencies.
    name='utils.get_models';parent='utils';old=sys.modules.get(name);old_parent=sys.modules.get(parent)
    stub=types.ModuleType(name);stub.get_handmodel=lambda robot,batch,device,hand_scale=1.:GenDexHand(batch,device)
    if old_parent is None:
        package=types.ModuleType(parent);package.__path__=[];sys.modules[parent]=package
    sys.modules[name]=stub
    try:
        file=REPO/'utils_model/CMapAdam.py';spec=importlib.util.spec_from_file_location('released_gendex_cmap_adam',file)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    finally:
        if old is None:sys.modules.pop(name,None)
        else:sys.modules[name]=old
        if old_parent is None:sys.modules.pop(parent,None)
    return module.CMapAdam

OfficialCMapAdam=load_official_optimizer()

def aligned_energy(hand,points,normal,target):
    """Algebraically identical released loss, without repeated B*N*M*3 tensors."""
    # Min-distance derivatives depend only on the winning pairs. Select them
    # without retaining enormous pairwise autograd tensors, then recompute
    # those pairs exactly with gradients. This is the same piecewise derivative
    # as the release's min reduction, including its discrete closest points.
    with torch.no_grad():
        if USE_FUSED_NEAREST and hand.is_cuda:
            from gendexgrasp_fused import nearest_indices
            contact_index,nearest_index=nearest_indices(hand,points,normal)
        else:
            distance=torch.cdist(hand,points[None].expand(len(hand),-1,-1),compute_mode='donot_use_mm_for_euclid_dist')
            object_distance=distance.transpose(1,2)
            aligned_dot=(hand@normal.T).transpose(1,2)-(points*normal).sum(-1)[None,:,None]
            aligned=object_distance*torch.exp(2*(1-aligned_dot/(object_distance+1e-5)))
            contact_index=aligned.argmin(-1)
            nearest_index=distance.argmin(-1)
            del distance,object_distance,aligned_dot,aligned
    matched=hand.gather(1,contact_index[:,:,None].expand(-1,-1,3))
    difference=matched-points[None];distance=difference.norm(dim=-1)
    alignment=(difference*normal[None]).sum(-1)/(distance+1e-5)
    contact_distance=(distance*torch.exp(2*(1-alignment))).clamp_min(1e-12).sqrt()
    contact=2-2*torch.sigmoid(10*contact_distance)
    target_batch=target[None] if target.ndim==1 else target
    contact_error=(contact-target_batch).abs().mean(-1)
    nearest_points=points[nearest_index];nearest_normals=normal[nearest_index]
    nearest_distance=(hand-nearest_points).norm(dim=-1)
    signs=(((nearest_points-hand)*nearest_normals).sum(-1)>0).float()
    penetration=(signs*nearest_distance).mean(-1)
    return contact_error+100*penetration,penetration,contact_error,contact

class PsyonicCMapAdam(OfficialCMapAdam):
    def reset(self,contact_map_goal,running_name,energy_func_name='align_dist'):
        if energy_func_name!='align_dist':raise ValueError('This comparison uses the published aligned-distance objective')
        self.compute_energy=self.compute_energy_align_dist
        self.running_name=running_name;self.is_pruned=False;self.best_index=None;self.global_step=0;self.distance_init=1.
        self.contact_map_goal=contact_map_goal.to(self.device)
        self.object_point_cloud=self.contact_map_goal[:,:3];self.object_normal_cloud=self.contact_map_goal[:,3:6]
        self.contact_value_goal=self.contact_map_goal[:,6]
        self.object_radius=self.object_point_cloud.norm(dim=1).max()
        q=torch.zeros((self.num_particles,15),device=self.device)
        random_rot=torch.tensor(Rotation.random(self.num_particles).as_matrix(),dtype=torch.float32,device=self.device)
        # Same row-to-6D initialization convention as the release, with modern SciPy.
        q[:,3:9]=random_rot.reshape(self.num_particles,9)[:,:6]
        center=self.handmodel.get_surface_points(q).mean(1)
        # Manufacturer FSR locations and palm collision surface face +Y.
        normal=(random_rot.transpose(1,2)@torch.tensor([0.,1.,0.],device=self.device)[:,None]).squeeze(-1)
        q[:,:3]=-center-normal*self.object_radius
        q[:,9:]=self.init_random_scale*torch.rand_like(q[:,9:])*(self.q_joint_upper-self.q_joint_lower)+self.q_joint_lower
        self.q_current=q.detach().requires_grad_();self.optimizer=torch.optim.Adam([self.q_current],lr=self.learning_rate)
        self.limit_projection_events=torch.zeros(self.num_particles,dtype=torch.long,device=self.device)

    def compute_energy_align_dist(self):
        hand=self.handmodel.get_surface_points_new()
        energy,penetration,contact_error,contact=aligned_energy(hand,self.object_point_cloud,self.object_normal_cloud,self.contact_value_goal)
        z_norm=torch.nn.functional.relu(self.q_current[:,9:]-self.q_joint_upper)+torch.nn.functional.relu(self.q_joint_lower-self.q_current[:,9:])
        self.energy=energy+z_norm.sum(-1)
        return (energy,penetration,z_norm) if self.verbose_energy else energy

    def step(self):
        per_map=getattr(self,'particles_per_map',self.num_particles)
        if per_map==self.num_particles:super().step()
        else:
            # Independent maps share a GPU batch, not an optimization objective:
            # retain the exact 1/particles-per-map gradient normalization.
            self.optimizer.zero_grad();self.handmodel.update_kinematics(self.q_current)
            energy=self.compute_energy();(energy.sum()/per_map).backward();self.optimizer.step();self.global_step+=1
        with torch.no_grad():
            outside=((self.q_current[:,9:]<self.q_joint_lower)|(self.q_current[:,9:]>self.q_joint_upper)).any(-1)
            self.limit_projection_events+=outside.long()
            # Feasible independent motor coordinates; PIPs follow the validated coupling in FK.
            self.q_current[:,9:].clamp_(self.q_joint_lower,self.q_joint_upper)

def fit_metrics(optimizer):
    """Report map fit separately from collision/physical validity."""
    optimizer.handmodel.update_kinematics(optimizer.q_current)
    hand=optimizer.handmodel.get_surface_points_new()
    points=optimizer.object_point_cloud;normal=optimizer.object_normal_cloud
    _,_,_,contact=aligned_energy(hand,points,normal,optimizer.contact_value_goal)
    target=optimizer.contact_value_goal[None] if optimizer.contact_value_goal.ndim==1 else optimizer.contact_value_goal
    high=target>.5;predicted=contact>.5
    tp=(high&predicted).sum(-1).float();precision=tp/predicted.sum(-1).clamp_min(1);recall=tp/high.sum(-1).clamp_min(1)
    f1=2*precision*recall/(precision+recall).clamp_min(1e-8)
    mae=(contact-target).abs().mean(-1)
    active=high.sum(-1)>0
    return dict(mae=mae,precision=precision,recall=recall,f1=f1,active=active.expand_as(mae),
                contact=contact,match_passed=active&(mae<=.10)&(f1>=.5))
