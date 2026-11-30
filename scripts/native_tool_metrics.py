"""Common 60 Hz metrics for the native-embodiment tool screens."""
from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation

TABLE=.4
def rotation_distance(q):
    return 2*np.arctan2(np.linalg.norm(q[:,:3],axis=1),np.abs(q[:,3]))

def score(sim,frames,limits,active_load=False):
    ref_p,ref_q,_,_=sim.observe()
    ref_r=Rotation.from_quat(ref_q)
    count=np.zeros(sim.n,dtype=int);stable_count=count.copy()
    slip_max=np.zeros(sim.n);angle_max=np.zeros(sim.n)
    invalid=np.zeros(sim.n,dtype=bool);history=deque([(ref_p.copy(),ref_q.copy())],maxlen=7)
    for t in range(frames):
        weight=min(1.,(t+1)/60.) if active_load else 0.
        w=limits*weight if active_load else None
        if w is not None:w[invalid]=0
        sim.step(ft=w)
        p,q,z,h=sim.observe();touch=sim.touching()
        d=np.linalg.norm(p-ref_p,axis=1)
        theta=rotation_distance((ref_r.inv()*Rotation.from_quat(q)).as_quat())
        clear=(z>TABLE+.02)&(h>=sim.floor_centers+.08)
        invalid |= (d>.01)|(theta>np.deg2rad(15))|~clear
        slip_max=np.maximum(slip_max,d);angle_max=np.maximum(angle_max,theta)
        history.append((p.copy(),q.copy()))
        lin=np.linalg.norm(p-history[0][0],axis=1)/.1
        ang=rotation_distance((Rotation.from_quat(history[0][1]).inv()*Rotation.from_quat(q)).as_quat())/.1
        stable=touch & clear & (lin<.05)&(ang<.5)&(len(history)==7)
        if not active_load or t>=60:
            count+=touch
            stable_count=np.where(stable,stable_count+1,0)
    return [dict(success=bool(not invalid[i] and count[i]>=540 and stable_count[i]>=60),
                 contact_frames=int(count[i]),final_stable_frames=int(stable_count[i]),max_slip_m=float(slip_max[i]),
                 max_angle_deg=float(np.rad2deg(angle_max[i]))) for i in range(sim.n)]

def load_settle(sim):
    p0,q0,_,_=sim.observe();r0=Rotation.from_quat(q0)
    history=deque(maxlen=7);ticks=np.zeros(sim.n,int)
    for _ in range(120):
        sim.step();p,q,z,h=sim.observe();history.append((p.copy(),q.copy()))
        stable=(np.linalg.norm(p-p0,axis=1)<=.01)&(rotation_distance((r0.inv()*Rotation.from_quat(q)).as_quat())<=np.deg2rad(15))
        stable &= (z>TABLE+.02)&(h>=sim.floor_centers+.08)&sim.touching()
        stable &= (len(history)==7)&(np.linalg.norm(p-history[0][0],axis=1)/.1<.05)
        stable &= rotation_distance((Rotation.from_quat(history[0][1]).inv()*Rotation.from_quat(q)).as_quat())/.1<.5
        ticks=np.where(stable,ticks+1,0)
    return ticks>=60

