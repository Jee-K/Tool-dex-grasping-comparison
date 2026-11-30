"""Geometric SHARPA <-> right Ability hand mapping; no learned parameters.

The source policy keeps its 29-coordinate interface. Its 22 hand coordinates
are fitted from measured Ability fingertips, then policy target fingertips are
projected into the six Ability motor coordinates with exact URDF mimic coupling.
This is an experimental virtual-hand observation adapter, not direct checkpoint
compatibility with the replacement hand.
"""
from copy import deepcopy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
SOURCE_URDF = ROOT / "vendor/simtoolreal/assets/urdf/kuka_sharpa_description/iiwa14_left_sharpa_adjusted_restricted.urdf"
ABILITY_URDF = ROOT / "vendor/ability-hand-api/URDF/ability_hand_right_large_no_fsr.urdf"
FINGERS = ("index", "middle", "ring", "thumb", "pinky")
ARM = tuple(f"iiwa14_joint_{i}" for i in range(1, 8))
MOTORS = ("index_q1", "middle_q1", "ring_q1", "pinky_q1", "thumb_q1", "thumb_q2")
SOURCE_PALM = np.array([0., -.02, .16])
ABILITY_PALM = np.array([0., 0., .065])


class UrdfFK:
    """Small FK implementation with analytic point Jacobians and mimic joints."""
    def __init__(self, path, names=None):
        root = ET.parse(path).getroot()
        self.joints = {}
        children = set()
        for node in root.findall('joint'):
            origin = node.find('origin')
            transform = np.eye(4)
            if origin is not None:
                transform[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
                transform[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
            axis = node.find('axis')
            axis = np.fromstring(axis.get('xyz', '1 0 0'), sep=' ') if axis is not None else np.array([1., 0., 0.])
            mimic = node.find('mimic')
            limit = node.find('limit')
            self.joints[node.get('name')] = {'parent': node.find('parent').get('link'), 'child': node.find('child').get('link'),
                'origin': transform, 'axis': axis, 'type': node.get('type'),
                'mimic': None if mimic is None else (mimic.get('joint'), float(mimic.get('multiplier', '1')), float(mimic.get('offset', '0'))),
                'lower': float(limit.get('lower', '-3.14159')) if limit is not None else -np.pi,
                'upper': float(limit.get('upper', '3.14159')) if limit is not None else np.pi}
            children.add(node.find('child').get('link'))
        self.root = next(n.get('name') for n in root.findall('link') if n.get('name') not in children)
        self.names = list(names) if names is not None else [n for n, j in self.joints.items() if j['type'] != 'fixed' and j['mimic'] is None]
        self.indices = {n:i for i,n in enumerate(self.names)}
        self.lower = np.array([self.joints[n]['lower'] for n in self.names])
        self.upper = np.array([self.joints[n]['upper'] for n in self.names])
        self.order, self.ancestors = [], {self.root: []}
        pending = list(self.joints)
        while pending:
            ready = [n for n in pending if self.joints[n]['parent'] in self.ancestors]
            if not ready:
                raise ValueError('Disconnected/cyclic URDF')
            for name in ready:
                j = self.joints[name]
                self.order.append(name)
                self.ancestors[j['child']] = self.ancestors[j['parent']] + [name]
                pending.remove(name)

    def forward(self, q):
        transforms = {self.root: np.eye(4)}
        self.axes, self.origins, self.derivatives = {}, {}, {}
        values = dict(zip(self.names, q))
        for name in self.order:
            j = self.joints[name]
            before = transforms[j['parent']] @ j['origin']
            motion = np.eye(4)
            value = values.get(name, 0.)
            derivative = {self.indices[name]: 1.} if name in self.indices else {}
            if j['mimic'] is not None and name not in self.indices:
                master, multiplier, offset = j['mimic']
                value = values[master] * multiplier + offset
                derivative = {self.indices[master]: multiplier}
            values[name] = value
            if j['type'] in ('revolute', 'continuous'):
                motion[:3, :3] = Rotation.from_rotvec(j['axis'] * value).as_matrix()
            elif j['type'] == 'prismatic':
                motion[:3, 3] = j['axis'] * value
            self.axes[name] = before[:3, :3] @ j['axis']
            self.origins[name] = before[:3, 3]
            self.derivatives[name] = derivative
            transforms[j['child']] = before @ motion
        return transforms

    def point(self, transforms, link, offset):
        point = transforms[link][:3, :3] @ offset + transforms[link][:3, 3]
        jac = np.zeros((3, len(self.names)))
        for name in self.ancestors[link]:
            j = self.joints[name]
            if j['type'] == 'fixed':
                continue
            derivative = self.axes[name] if j['type'] == 'prismatic' else np.cross(self.axes[name], point-self.origins[name])
            for index, multiplier in self.derivatives[name].items():
                jac[:, index] += multiplier * derivative
        return point, jac


class HandGeometry:
    def __init__(self, kind):
        self.kind = kind
        self.fk = UrdfFK(SOURCE_URDF if kind == 'sharpa' else ABILITY_URDF)
        self.hand_indices = [i for i,n in enumerate(self.fk.names) if n not in ARM]
        self.names = [self.fk.names[i] for i in self.hand_indices]
        self.lower = self.fk.lower[self.hand_indices] + 1e-5
        self.upper = self.fk.upper[self.hand_indices] - 1e-5
        self.reference = np.clip(np.zeros(len(self.names)), self.lower, self.upper)
        points, _ = self.raw(self.reference)
        z = points[[0, 1, 2, 4]].mean(axis=0)
        z /= np.linalg.norm(z)
        test = self.reference.copy()
        middle_name = 'left_3_middle_MCP_FE' if kind == 'sharpa' else 'middle_q1'
        test[self.names.index(middle_name)] += .1
        shifted, _ = self.raw(test)
        y = shifted[1]-points[1]
        y -= z * np.dot(y, z)
        y /= np.linalg.norm(y)
        x = np.cross(y,z); x /= np.linalg.norm(x)
        self.frame = np.stack((x, np.cross(z,x), z), axis=1)
        self.scale = float(np.median(np.linalg.norm(points[[0,1,2,4]], axis=1)))
        self.side = float(np.sign(np.dot(points[0]-points[4], x)))

    def raw(self, qhand):
        q = np.zeros(len(self.fk.names)); q[self.hand_indices] = qhand
        transforms = self.fk.forward(q)
        if self.kind == 'sharpa':
            base = transforms['iiwa14_link_7']
            origin = base[:3,:3] @ SOURCE_PALM + base[:3,3]
            links = [f'left_{f}_DP' for f in FINGERS]
            offsets = [np.array([.02,.002,0.])] * 5
        else:
            base = np.eye(4); origin = ABILITY_PALM
            links = ['index_anchor','middle_anchor','ring_anchor','thumb_anchor','pinky_anchor']
            offsets = [np.zeros(3)] * 5
        positions, jacobians = [], []
        for link, offset in zip(links, offsets):
            point, jac = self.fk.point(transforms,link,offset)
            positions.append((point-origin) @ base[:3,:3])
            jacobians.append(base[:3,:3].T @ jac[:,self.hand_indices])
        return np.stack(positions), np.stack(jacobians)

    def features(self, qhand, reflect=1.):
        points, jac = self.raw(qhand)
        matrix = self.frame @ np.diag([reflect,1.,1.]) / self.scale
        return (points @ matrix).reshape(-1), np.einsum('ab,nbj->naj',matrix.T,jac).reshape(15,-1)


class HandRetargeter:
    def __init__(self):
        self.source, self.target = HandGeometry('sharpa'), HandGeometry('ability')
        self.reflection = self.source.side / self.target.side
        self.source_q = self.source.reference.copy()
        self.target_q = self.target.reference.copy()

    @staticmethod
    def fit(geometry, desired, previous, reflect=1.):
        previous = np.clip(previous,geometry.lower,geometry.upper)
        ranges = geometry.upper-geometry.lower
        regularization = .025 / ranges
        def fun(q):
            features,_ = geometry.features(q,reflect)
            return np.concatenate((features-desired,regularization*(q-previous)))
        def jac(q):
            _,j = geometry.features(q,reflect)
            return np.concatenate((j,np.diag(regularization)),axis=0)
        solution = least_squares(fun,previous,jac=jac,bounds=(geometry.lower,geometry.upper),max_nfev=10,
                                 ftol=1e-5,xtol=1e-5,gtol=1e-5)
        features,_ = geometry.features(solution.x,reflect)
        return solution.x, float(np.sqrt(np.mean((features-desired)**2))*geometry.scale)

    def to_ability(self, source_hand_q):
        features,_ = self.source.features(source_hand_q)
        self.target_q,error = self.fit(self.target,features,self.target_q,self.reflection)
        return self.target_q.copy(),error

    def to_virtual_sharpa(self, measured_ability_q, measured_points=None):
        if measured_points is None:
            features,_ = self.target.features(measured_ability_q,self.reflection)
        else:
            features=(measured_points @ self.target.frame @ np.diag([self.reflection,1.,1.]) / self.target.scale).reshape(-1)
        self.source_q,error = self.fit(self.source,features,self.source_q)
        return self.source_q.copy(),error

    def build_robot(self, destination):
        """Preserve the seven-joint KUKA arm and replace only the hand subtree."""
        root = ET.Element('robot',name='iiwa14_psyonic_right_large')
        source = ET.parse(SOURCE_URDF).getroot()
        kept = {f'iiwa14_link_{i}' for i in range(8)} | {'iiwa14_link_ee'}
        for element in source:
            if (element.tag=='link' and element.get('name') in kept) or (element.tag=='joint' and element.find('parent').get('link') in kept and element.find('child').get('link') in kept):
                root.append(deepcopy(element))
        for mesh in root.iter('mesh'):
            mesh.set('filename',str((SOURCE_URDF.parent / mesh.get('filename')).resolve()))
        hand = ET.parse(ABILITY_URDF).getroot()
        for element in hand:
            if element.tag not in ('link','joint'):
                continue
            element=deepcopy(element)
            element.set('name','ability_'+element.get('name'))
            for tag in ('parent','child'):
                item=element.find(tag)
                if item is not None:item.set('link','ability_'+item.get('link'))
            mimic=element.find('mimic')
            if mimic is not None:mimic.set('joint','ability_'+mimic.get('joint'))
            for mesh in element.iter('mesh'):
                mesh.set('filename',str((ABILITY_URDF.parent / mesh.get('filename')).resolve()))
            root.append(element)
        rotation=self.source.frame @ self.target.frame.T
        translation=SOURCE_PALM-rotation @ ABILITY_PALM
        joint=ET.SubElement(root,'joint',name='ability_mount_joint',type='fixed')
        ET.SubElement(joint,'parent',link='iiwa14_link_7')
        ET.SubElement(joint,'child',link='ability_base')
        ET.SubElement(joint,'origin',xyz=' '.join(map(str,translation)),rpy=' '.join(map(str,Rotation.from_matrix(rotation).as_euler('xyz'))))
        destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
        ET.indent(root)
        destination.write_text(ET.tostring(root,encoding='unicode'))
        metadata={'source_robot':'KUKA iiwa14 + left SHARPA','target_robot':'same KUKA iiwa14 + right-large PSYONIC',
                  'source_hand_joints':self.source.names,'target_hand_motors':self.target.names,
                  'source_palm_offset_m':SOURCE_PALM.tolist(),'target_palm_offset_m':ABILITY_PALM.tolist(),
                  'mount_rotation':rotation.tolist(),'mount_translation_m':translation.tolist(),
                  'lateral_reflection':self.reflection,'source_length_scale_m':self.source.scale,'target_length_scale_m':self.target.scale,
                  'coupled_targets':'software PIP = 1.05851325 * MCP; manufacturer URDF joint origin includes fixed flexion offset; not a calibrated linkage constraint',
                  'training_run':False,'policy_weights_modified':False}
        destination.with_suffix('.json').write_text(json.dumps(metadata,indent=2)+'\n')
        return destination
