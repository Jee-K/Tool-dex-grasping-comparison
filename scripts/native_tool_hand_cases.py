"""Physical candidates on each method's unretargeted hand, in the raw v3 tool frame."""
from pathlib import Path
import json
import re
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'artifacts/native-tool-baselines-v1'
DGN = ROOT/'artifacts/validity-v3/dexgraspnet-native/repo/grasp_generation'
DFG = ROOT/'artifacts/dexfuncgrasp/native-v1/repo/Annotation/IsaacGym'
GEN = ROOT/'artifacts/validity-v3/gendexgrasp-native/repo'
DRO = OUT/'dro-release'
TOOLS = {a['name']:a for a in json.loads((ROOT/'artifacts/tool-assets-v3/manifest.json').read_text())}
IDENTITY = np.array([0.,0.,0.,0.,0.,0.,1.])
FINGERS = [f'robot0:{joint}J{i}' for joint,maximum in [('FF',3),('MF',3),('RF',3),('LF',4),('TH',4)] for i in range(maximum,-1,-1)]

def config(method):
    if method=='dexfuncgrasp':
        base=DFG/'assets/mjcf/open_ai_assets'
        return base,'hand/shadow_hand.xml',400.,40.,'robot0:palm'
    if method=='dexgraspnet':
        return DGN/'open_ai_assets','hand/shadow_hand.xml',1000.,0.,'robot0:palm'
    if method=='gendexgrasp':
        return GEN/'envs/assets','movable_hand_urdf/shadowhand/robots/movable_shadowhand.urdf',400.,400.,'palm'
    if method=='dro':
        return DRO/'data/data_urdf/robot/allegro','allegro_hand_left_extended.urdf',1000.,200.,'virtual_link_yaw'
    raise ValueError(method)

def dexfunc(tool):
    path=ROOT/'artifacts/grasp-comparison-v3/generation/dexfuncgrasp'/tool
    meta=json.loads((path/'shadow.json').read_text())
    back=Rotation.from_matrix(meta['mesh_to_canonical_row_rotation'])
    offset=np.asarray(meta['mesh_to_canonical_translation_m'])
    for f in sorted((path/'shadow-refined').glob('*.xml')):
        robot=ET.parse(f).find('robot')
        text=robot.findtext('transform/fullTransform')
        q,t=re.fullmatch(r'\(([^)]+)\)\[([^\]]+)\]',text).groups()
        rot=Rotation.from_quat(np.fromstring(q,sep=' ')[[1,2,3,0]])
        pos=np.fromstring(t,sep=' ')*.001
        # Original validator's GraspIt wrist -> modified MJCF mount.
        pos+=rot.apply([-.037,-.011,0])
        rot=rot*Rotation.from_euler('Y',90,degrees=True)*Rotation.from_euler('Z',-90,degrees=True)
        pos+=rot.apply([0,-.01,-.256])
        a=np.fromstring(robot.findtext('dofValues'),sep=' ')
        finger=np.r_[0.,0.,a[13:17],a[9:13],a[5:9],a[:5],a[17:]]
        finger[[2,6,-2,-1]]*=-1
        yield (np.r_[back.apply(pos-offset),(back*rot).as_quat()], (np.zeros(24) if tool=='screwdriver' else finger), finger, None)

def cases(method,tool):
    if method=='dexfuncgrasp':
        return list(dexfunc(tool))
    if method=='dexgraspnet':
        raw=np.load(OUT/'dexgraspnet/raw'/(tool+'.npy'),allow_pickle=True)
        targets=np.load(OUT/'dexgraspnet/native-targets'/(tool+'.npz'))
        assert len(raw)==len(targets['joints'])==32
        result=[]
        for i,row in enumerate(raw):
            q=row['qpos'];assert row['scale']==1.
            t=[q['WRJT'+c] for c in 'xyz'];r=[q['WRJR'+c] for c in 'xyz']
            target=targets['joints'][i]
            # The stock validator initializes and holds the gradient-preloaded posture.
            result.append((np.r_[t,Rotation.from_euler('xyz',r).as_quat()],target,target,FINGERS))
        return result
    if method=='gendexgrasp':
        files=sorted((OUT/method/tool).glob('*.npz'))
        assert len(files)==32
        result=[]
        for f in files:
            with np.load(f) as row:
                result.append((IDENTITY,row['start'],row['target'],None))
        return result
    if method=='dro':
        with np.load(OUT/method/(tool+'.npz')) as data:
            return [(IDENTITY,a,b,list(data['names'])) for a,b in zip(data['outer'],data['inner'])]
    raise ValueError(method)
