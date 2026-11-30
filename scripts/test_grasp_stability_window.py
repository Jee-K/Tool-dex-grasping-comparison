"""Verify scored pose speeds detect drift and ignore bounded contact-scale jitter."""
import torch
from grasp_stability_window import RelativePoseSpeed
from pose_reaching_math import qrot,qconj,qmul
DT=1/60
for linear,angular in ((0.,0.),(.1,0.),(0.,1.)):
 metric=RelativePoseSpeed(DT)
 for i in range(30):
  t=i*DT;p=torch.tensor([[linear*t,0.,0.]])
  q=torch.tensor([[0.,0.,torch.sin(torch.tensor(angular*t/2)),torch.cos(torch.tensor(angular*t/2))]])
  lv,av=metric.update(p,q)
 torch.testing.assert_close(lv,torch.tensor([linear]),atol=1e-5,rtol=1e-4)
 torch.testing.assert_close(av,torch.tensor([angular]),atol=1e-5,rtol=1e-4)
metric=RelativePoseSpeed(DT)
for i in range(30):
 angle=(1 if i%2 else -1)*.001
 lv,av=metric.update(torch.tensor([[0.,0.,.1]]),torch.tensor([[0.,0.,torch.sin(torch.tensor(angle/2)),torch.cos(torch.tensor(angle/2))]]))
assert lv.item()<.05 and av.item()<.5
# Rigidly co-moving wrist/tool have zero relative speed despite world motion.
metric=RelativePoseSpeed(DT)
for i in range(30):
 t=i*DT;w=torch.tensor([[t,.2*t,0.]]);q=torch.tensor([[0.,0.,torch.sin(torch.tensor(t/2)),torch.cos(torch.tensor(t/2))]])
 offset=torch.tensor([[.04,.06,.1]]);tool=w+qrot(q,offset)
 rp=qrot(qconj(q),tool-w);rq=qmul(qconj(q),q)
 lv,av=metric.update(rp,rq)
assert lv.item()<1e-5 and av.item()<1e-5
print('PASS: known drift/rotation speeds, bounded small jitter, rigid co-motion')
