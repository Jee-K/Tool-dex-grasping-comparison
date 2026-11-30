"""Convert manufacturer MJCF geometry/axes to a six-control GraspIt! DH hand."""
import argparse,json,math,xml.etree.ElementTree as ET
from pathlib import Path
import mujoco,numpy as np,trimesh
from scipy.spatial.transform import Rotation
from dexgraspnet_psyonic import PsyonicHand,MOTORS,ROOT

p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'artifacts/graspit/model');a=p.parse_args()
OUT=a.output;OUT.mkdir(parents=True,exist_ok=True)
GEO=OUT/'iv';GEO.mkdir(exist_ok=True)
hand=PsyonicHand('cpu',71);m=hand.model;data=mujoco.MjData(m);mujoco.mj_forward(m,data)
root_id=hand.root;W=np.eye(4);W[:3,:3]=data.xmat[root_id].reshape(3,3);W[:3,3]=data.xpos[root_id];invW=np.linalg.inv(W)
def text(parent,tag,value):ET.SubElement(parent,tag).text=str(value)
def vector(value):return ' '.join(f'{x:.12g}' for x in value)
def pose(body):
    T=np.eye(4);T[:3,:3]=data.xmat[body].reshape(3,3);T[:3,3]=data.xpos[body];return invW@T
def iv(mesh,path):
    vertices=np.asarray(mesh.vertices);faces=np.asarray(mesh.faces)
    path.write_text('#Inventor V2.1 ascii\nSeparator { Coordinate3 { point [\n'+',\n'.join(vector(v) for v in vertices)+
                    '\n] } IndexedFaceSet { coordIndex [\n'+',\n'.join(', '.join(map(str,(*f,-1))) for f in faces)+'\n] } }\n')
virtual=ET.Element('virtual_contacts');text(virtual,'robot_name','Ability');count_node=ET.SubElement(virtual,'num_contacts');contact_count=0
def geometry(body,G,name,finger,link):
    global contact_count
    mesh=trimesh.util.concatenate(hand.mesh[hand.names[body]]);mesh.apply_transform(G);mesh.apply_scale(1000)
    iv(mesh,GEO/(name+'.iv'))
    node=ET.Element('root');text(node,'material','rubber');text(node,'mass',100);text(node,'geometryFile',name+'.iv')
    ET.ElementTree(node).write(GEO/(name+'.xml'),encoding='unicode',xml_declaration=True)
    sites=m.site_pos[m.site_bodyid==body]
    original=trimesh.util.concatenate(hand.mesh[hand.names[body]])
    if len(sites):
        points,_,faces=trimesh.proximity.closest_point_naive(original,sites[:4]);normals=original.face_normals[faces]
    else:
        points,faces=trimesh.sample.sample_surface(original,300,seed=71+body);normals=original.face_normals[faces]
        desired=pose(body)[:3,:3].T@np.array([0.,1.,0.]);indices=np.flatnonzero(normals@desired>.65)
        indices=indices[np.linspace(0,len(indices)-1,min(4,len(indices))).astype(int)] if len(indices) else np.arange(4)
        points=points[indices];normals=normals[indices]
    points=trimesh.transform_points(points,G)*1000;normals=normals@G[:3,:3].T
    for point,normal in zip(points,normals):
        node=ET.SubElement(virtual,'virtual_contact');text(node,'finger_number',finger);text(node,'link_number',link)
        text(node,'num_friction_edges',8);edges=ET.SubElement(node,'friction_edges')
        for angle in np.linspace(0,2*np.pi,8,endpoint=False):text(edges,'friction_edge',vector([math.cos(angle),math.sin(angle),0,0,0,0]))
        z=normal/np.linalg.norm(normal);x=np.cross([1,0,0] if abs(z[0])<.9 else [0,1,0],z);x/=np.linalg.norm(x);y=np.cross(z,x)
        q=Rotation.from_matrix(np.stack([x,y,z],1)).as_quat()[[3,0,1,2]]
        text(node,'location',vector(point));text(node,'rotation',vector(q));text(node,'translation',vector(point));text(node,'normal',vector(normal));text(node,'sCof',.8);contact_count+=1
    return name+'.xml'
robot=ET.Element('robot',type='Hand',DBName='Ability');text(robot,'palm',geometry(root_id,np.eye(4),'palm',-1,-1))
for motor in MOTORS:
    dof=ET.SubElement(robot,'dof',type='r')
    for tag,val in [('defaultVelocity',-1 if motor=='thumb_cmc' else 1),('maxEffort',1e6),('Kp',1e7),('Kd',1e5),('draggerScale',20)]:text(dof,tag,val)
chains=[]
for f,names in enumerate([(x+'_mcp',x+'_pip') for x in ('index','middle','ring','pinky')]+[('thumb_cmc','thumb_mcp')]):
    jids=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n) for n in names]
    bodies=[int(m.jnt_bodyid[j]) for j in jids]
    points=[(invW@np.r_[data.xanchor[j],1])[:3] for j in jids]
    axes=[invW[:3,:3]@data.xaxis[j] for j in jids];p1,p2=points;z1,z2=axes
    if np.linalg.norm(np.cross(z1,z2))<1e-7:
        o1=p1;o2=p2-z1*np.dot(p2-p1,z1)
    else:
        t,s=np.linalg.lstsq(np.stack([z1,-z2],1),p2-p1,rcond=None)[0];o1=p1+t*z1;o2=p2+s*z2
    difference=o2-o1;a=np.linalg.norm(difference)
    x=difference/a if a>1e-8 else np.cross(z1,z2)/np.linalg.norm(np.cross(z1,z2))
    R=np.stack([x,np.cross(z1,x),z1],1);alpha=np.arctan2(np.dot(x,np.cross(z1,z2)),np.dot(z1,z2))
    J=np.eye(4);J[:3,:3]=R;J[:3,3]=o1
    A=np.eye(4);A[:3,:3]=Rotation.from_rotvec([alpha,0,0]).as_matrix();A[0,3]=a
    F=J@A;assert np.allclose(F[:3,2],z2,atol=1e-6)
    chain=ET.SubElement(robot,'chain');transform=ET.SubElement(chain,'transform')
    text(transform,'translation',vector(J[:3,3]*1000));text(transform,'rotationMatrix',vector(R.T.reshape(-1)))
    links=[];offsets=[]
    for k,(name,body) in enumerate(zip(names,bodies)):
        joint=ET.SubElement(chain,'joint',type='Revolute')
        if name.endswith('_pip'):
            # GraspIt joint limits bound the variable DH component, excluding
            # its constant theta offset (unlike MuJoCo's physical angle bounds).
            expression=f'd{f}*1.05851325+{np.rad2deg(.72349796):.12g}';low=np.rad2deg(.767-.72349796);high=np.rad2deg(1.05851325*float(hand.joints_upper[f]))
        else:
            index=MOTORS.index(name);expression=f'd{index}';low=np.rad2deg(-2.09 if name=='thumb_cmc' else .05 if f<4 else 0);high=np.rad2deg(float(hand.joints_upper[index]))
        text(joint,'theta',expression);text(joint,'d',0);text(joint,'a',a*1000 if k==0 else 0);text(joint,'alpha',np.rad2deg(alpha) if k==0 else 0)
        text(joint,'minValue',low);text(joint,'maxValue',high);text(joint,'viscousFriction',1)
        G=np.linalg.inv(F)@pose(body);links.append(geometry(body,G,hand.names[body],f,k));offsets.append(G.tolist())
    for filename in links:ET.SubElement(chain,'link',dynamicJointType='Revolute').text=filename
    chains.append(dict(joints=names,bodies=[hand.names[b] for b in bodies],base=J.tolist(),a=a,alpha=alpha,body_to_graspit_frame=offsets))
direction=ET.SubElement(robot,'approachDirection');text(direction,'referenceLocation','0 0 0');text(direction,'direction','0 1 0')
text(robot,'virtualContacts','virtual.xml');count_node.text=str(contact_count)
ET.ElementTree(robot).write(OUT/'Ability.xml',encoding='unicode',xml_declaration=True)
ET.ElementTree(virtual).write(OUT/'virtual.xml',encoding='unicode',xml_declaration=True)
record=dict(robot=str(OUT/'Ability.xml'),motor_names=MOTORS,units='mm/rad internally; joint XML degrees',chains=chains,virtual_contacts=contact_count,range_profile=hand.range_profile,
            extra_constraint='Finger MCP >=0.05rad so linear PIP expression stays above clamp floor; all output poses satisfy actual coupled FK',posture='identity six motor coordinates')
(OUT/'model.json').write_text(json.dumps(record,indent=2)+'\n');print('Prepared GraspIt Ability',contact_count,'virtual contacts')
