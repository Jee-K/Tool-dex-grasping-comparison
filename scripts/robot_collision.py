"""Configuration collision checks with the manufacturer's MJCF collision shapes.

MuJoCo is used only for geometric queries, never for stepping this PhysX scene.
Checks cover robot self-collision, floor and static table; tool contact is allowed.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


class RobotCollisionChecker:
    def __init__(self, bench=True, conservative_visual=True, table_center=None, table_size=None):
        source = Path(__file__).resolve().parents[1] / "vendor/ability-hand-api/python/ah_simulators/mujoco_xml/universal_robots_ur5e/ur5e.xml"
        root = ET.parse(source).getroot()
        root.find("compiler").set("meshdir", str(source.parent / "assets"))
        world = root.find("worldbody")
        if conservative_visual:
            visual_classes = set()
            for default in root.iter("default"):
                if default.get("class") in ("visual", "visual_ah"):
                    visual_classes.update(d.get("class") for d in default.iter("default"))
            for geom in world.iter("geom"):
                if geom.get("class") in visual_classes:
                    geom.set("contype", "1")
                    geom.set("conaffinity", "1")
        world.find("body[@name='base']").set("pos", "0 0 0.12")
        ET.SubElement(world, "geom", name="check_floor", type="plane", size="2 2 .1")
        center = "0.65 -0.03 0.32" if bench else "0.3 -0.03 0.12"
        if table_center is not None:center=' '.join(map(str,table_center))
        size='.225 .21 .02' if table_size is None else ' '.join(str(v/2) for v in table_size)
        ET.SubElement(world, "geom", name="check_table", type="box", pos=center, size=size)
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        self.qids = {mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i): self.model.jnt_qposadr[i]
                     for i in range(self.model.njnt)}

    def check(self, names, positions, tolerance=0.0005):
        for name, value in zip(names, positions):
            self.data.qpos[self.qids[name]] = value
        mujoco.mj_forward(self.model, self.data)
        collisions = []
        for contact in self.data.contact[:self.data.ncon]:
            if contact.dist < -tolerance:
                geoms = [int(contact.geom1), int(contact.geom2)]
                b1, b2 = (int(self.model.geom_bodyid[g]) for g in geoms)
                # CAD housings deliberately overlap at a shared mechanical joint.
                # Never exclude non-adjacent arm links.
                if b1 and b2 and (self.model.body_parentid[b1] == b2 or self.model.body_parentid[b2] == b1):
                    continue
                bodies = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[g]))
                          if self.model.geom_bodyid[g] else mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in geoms]
                collisions.append({"bodies": bodies, "penetration_m": float(-contact.dist)})
        return collisions

    def choose_pregrasp(self, names, initial, arm_names, method="inspection", tool_pose=None):
        from ur5_kinematics import UR5Kinematics
        orientation = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
        kinematics = UR5Kinematics()
        seeds = ([0., -1.7, -1.7, -2.8, -1.57, -3.1], [0., -1.2, 1.6, -1.8, -1.57, 0.], [0., -1.2, -1.6, -1.8, 1.57, 0.],
                 [-1.57, -1.57, 1.57, -1.57, -1.57, 0.], [1.57, -1., 1.5, -1., 1.57, 0.])
        rejected = []
        poses = [(np.array([0.53, -0.13, 0.50]), orientation, None)]
        if method == "checkpoint":
            # Use the upstream Ability initializer, including its hand-frame
            # convention and 18 cm wrist offset. Only solve IK and check geometry;
            # no policy rollouts or rewards are used to choose a pose.
            import importlib.util
            import trimesh
            from scipy.spatial.transform import Rotation
            project = Path(__file__).resolve().parents[1]
            path = project / "vendor/DexGrasp-Zero/helper/initial_pose_final.py"
            spec = importlib.util.spec_from_file_location("dexgrasp_initial_pose", path)
            helper = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(helper)
            mesh = trimesh.load_mesh(project / "vendor/simtoolreal/assets/urdf/dextoolbench/hammer/claw_hammer/claw_hammer.obj")
            target = np.asarray(mesh.centroid).copy()
            target[2] = mesh.bounds[1, 2] - 0.01
            object_rotation = Rotation.from_quat(tool_pose[3:]).as_matrix()
            poses = []
            for twist in (np.pi/2, -np.pi/2, 0., -np.pi/10):
                rot, pos, _ = helper.get_initial_pose_faive_label(
                    mesh, None, hand_type="ability", load_dir=np.array([[0., 0., 1.]]),
                    load_offset=np.array([twist]), load_center=target[None],
                )
                poses.append((object_rotation @ pos[0] + tool_pose[:3],
                              object_rotation @ Rotation.from_rotvec(rot[0]).as_matrix(), float(twist)))
        for position, orientation, twist in poses:
            for seed in seeds:
                try:
                    solution = kinematics.inverse(position, orientation, np.asarray(seed))
                except RuntimeError:
                    continue
                candidate = np.asarray(initial).copy()
                for name, value in zip(arm_names, solution):
                    candidate[names.index(name)] = value
                candidate[names.index("thumb_cmc")] = -1.9
                collisions = self.check(names, candidate)
                if not collisions:
                    return candidate, {"initial_collisions": [], "rejected_ik_solutions": rejected,
                                       "initializer": method, "upstream_twist_rad": twist,
                                       "table_center_m": [0.65, -0.03, 0.32], "target_wrist_m": position.tolist(),
                                       "target_wrist_orientation_matrix": orientation.tolist(),
                                       "check_geometry": "manufacturer collision shapes plus conservative convex hulls of visible meshes"}
                rejected.append(collisions)
        raise RuntimeError(f"No collision-free pregrasp IK solution; refused startup. Contacts: {rejected}")
