"""Check efficient loss/gradients against untouched release and enforce six-control limits."""
import numpy as np,torch
from gendexgrasp_psyonic import PsyonicCMapAdam,OfficialCMapAdam,ROOT
torch.set_num_threads(2);torch.manual_seed(71);np.random.seed(71)
data=np.load(ROOT/'artifacts/gendexgrasp/maps-v1/hammer/contact_maps.npz')
goal=torch.tensor(np.c_[data['points'][:128],data['normals'][:128],data['values'][0,:128]],device='cuda:0',dtype=torch.float32)
model=PsyonicCMapAdam('psyonic',num_particles=2,device='cuda:0');model.reset(goal,'loss-check','align_dist')
model.handmodel.update_kinematics(model.q_current)
reference=OfficialCMapAdam.compute_energy_align_dist(model)
reference_gradient=torch.autograd.grad(reference.sum(),model.q_current)[0]
model.handmodel.update_kinematics(model.q_current)
efficient=model.compute_energy_align_dist()
efficient_gradient=torch.autograd.grad(efficient.sum(),model.q_current)[0]
torch.testing.assert_close(efficient,reference,atol=3e-6,rtol=3e-5)
torch.testing.assert_close(efficient_gradient,reference_gradient,atol=3e-5,rtol=5e-4)
for _ in range(3):model.step()
assert bool((model.q_current[:,9:]>=model.q_joint_lower).all()) and bool((model.q_current[:,9:]<=model.q_joint_upper).all())
assert bool(torch.isfinite(model.q_current).all())
print('Released-vs-efficient aligned loss and all 15 gradients match; constrained optimizer steps passed')

# Batching different maps must not change a particle's Adam update.
initial=model.q_current.detach().clone();targets=[goal[:,6],goal[:,6].flip(0)]
single=[]
for i,target in enumerate(targets):
    m=PsyonicCMapAdam('psyonic',num_particles=1,device='cuda:0');m.reset(goal,'single','align_dist')
    m.contact_value_goal=target;m.q_current=initial[i:i+1].clone().requires_grad_()
    m.optimizer=torch.optim.Adam([m.q_current],lr=m.learning_rate);m.step();single.append(m.q_current.detach())
batch=PsyonicCMapAdam('psyonic',num_particles=2,device='cuda:0');batch.reset(goal,'batch','align_dist')
batch.q_current=initial.clone().requires_grad_();batch.optimizer=torch.optim.Adam([batch.q_current],lr=batch.learning_rate)
batch.contact_value_goal=torch.stack(targets);batch.particles_per_map=1;batch.step()
torch.testing.assert_close(batch.q_current,torch.cat(single),atol=2e-6,rtol=2e-5)
print('Batched independent-map Adam updates match separate-map updates')
