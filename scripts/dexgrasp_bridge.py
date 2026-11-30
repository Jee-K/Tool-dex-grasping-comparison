"""Experimental inference bridge: DexGrasp-Zero Ability actor -> UR5e/Ability.

Ground-truth simulator geometry/state, whole-tool affordance, differential IK,
and analytic projection onto the manufacturer's finger command linkage.
This is a transfer experiment, not a reproduction of the RaiSim benchmark.
"""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import torch
import trimesh

from dexgrasp_model import load_actor, SOURCE, WEIGHTS
from ur5_kinematics import UR5Kinematics
from filter_robot_commands import filter_commands

FINGERS = ("index", "middle", "ring", "pinky")
RAW_JOINTS = ("thumb_cmc", "thumb_mcp") + tuple(j for f in FINGERS for j in (f + "_mcp", f + "_pip"))
CONTACT_BODIES = ("ability_hand", "thumb_metacarp", "thumb_mcp") + tuple(j for f in FINGERS for j in (f + "_prox", f + "_int_dist"))
NODE_BODIES = ("ability_hand", "thumb_metacarp", "thumb_mcp", "thumb_mcp") + tuple(j for f in FINGERS for j in (f + "_prox", f + "_int_dist", f + "_int_dist"))


def rotation(quat):
    return Rotation.from_quat(np.asarray(quat)).as_matrix()


class DexGraspBridge:
    def __init__(self, robot, tool, sensors, adapter, max_steps=600, bench=False,
                 lift_after_steps=0, lift_height=0.2, lift_contact_gate=False):
        self.robot, self.tool, self.sensors, self.adapter = robot, tool, sensors, adapter
        self.device = robot.device
        self.actor, self.hand_type = load_actor(self.device)
        self.max_steps = max_steps
        self.steps = 0
        self.lift_after_steps = lift_after_steps
        self.lift_height = lift_height
        self.lift_contact_gate = lift_contact_gate
        self.qids = [robot.joint_names.index(n) for n in RAW_JOINTS]
        self.armids = adapter.indices[:6]
        from robot_collision import RobotCollisionChecker
        self.collision_checker = RobotCollisionChecker(bench=bench)
        self.bodyids = [robot.body_names.index(n) for n in NODE_BODIES]
        self.wrist_id = self.bodyids[0]
        self.offsets = np.zeros((16, 3))
        self.offsets[3] = [0.065, 0.016, 0.0]
        self.offsets[[6, 9, 12, 15]] = [0.035, -0.018, 0.0]
        project = Path(__file__).resolve().parents[1]
        mesh = trimesh.load_mesh(project / "vendor/simtoolreal/assets/urdf/dextoolbench/hammer/claw_hammer/claw_hammer.obj")
        self.cloud_local = trimesh.sample.sample_surface(mesh, 200, seed=1)[0]
        self.center_local = np.asarray(mesh.centroid)
        self.joints = ET.parse(SOURCE / "rsc/ability_hand/ability_hand_right_envusing.urdf").getroot().findall("joint")
        self.report = {
            "policy": "DexGrasp-Zero full_2700_r", "strict_weights_loaded": True,
            "checkpoint_sha256": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
            "training_run": False, "experimental_transfer": True,
            "original_backend": "RaiSim", "current_backend": "PhysX",
            "observation_dim": 184, "policy_action_dim": 16, "native_motor_dim": 12,
            "observations": "ground-truth keypoints, tool mesh/pose, velocities, position errors, tool-filtered contact forces",
            "affordance": "whole hammer treated as graspable; no handle/head segmentation",
            "mapping": "wrist pose through damped differential IK; thumb identity; four MCP/PIP pairs projected onto linear command coupling",
            "limitations": ["not tool operation", "different dynamics/PD gains", "UR5e reachability limits", "no hardware calibration", "no benchmark equivalence"],
            "self_collision_enabled": True, "collision_guard": "manufacturer MJCF geometry: robot, floor, static table; tool contact allowed",
            "command_filter": "arm group plus independent hand motors, rechecking the combined coupled command",
            "target_error_feedback": "actual rate-limited applied targets, mapped through verified wrist FK",
            "lift_guidance": {"enabled": lift_after_steps > 0, "after_policy_steps": lift_after_steps,
                              "height_m": lift_height, "contact_gate": lift_contact_gate,
                              "controller": "scripted wrist lift; learned finger actor stays active",
                              "target": "latched wrist position" if lift_contact_gate else "upstream object-following world-Z bias"},
        }
        self.history = []
        self.kinematics = UR5Kinematics()
        self.reset()

    def keypoints(self):
        poses = self.robot.data.body_link_pose_w.torch[0, self.bodyids].cpu().numpy()
        matrices = Rotation.from_quat(poses[:, 3:]).as_matrix()
        return poses[:, :3] + np.einsum("nij,nj->ni", matrices, self.offsets)

    def verify_fk(self, q):
        """Check the policy's URDF keypoint convention against the actual imported MJCF."""
        names = ("thumb_q1", "thumb_q2") + tuple(j for f in FINGERS for j in (f + "_q1", f + "_q2"))
        values = dict(zip(names, q))
        transforms = {"world": np.eye(4)}
        frames = {}
        for joint in self.joints:
            parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
            origin = joint.find("origin")
            xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
            rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
            transform = np.eye(4)
            transform[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
            transform[:3, 3] = xyz
            angle = values.get(joint.get("name"), 0.0)
            axis = joint.find("axis")
            motion = np.eye(4)
            if axis is not None and joint.get("type") == "revolute":
                motion[:3, :3] = Rotation.from_rotvec(np.fromstring(axis.get("xyz"), sep=" ") * angle).as_matrix()
            transforms[child] = transforms[parent] @ transform @ motion
            frames[joint.get("name")] = transforms[child][:3, 3]
        node_names = ("z_rotation_joint", "thumb_q1", "thumb_q2", "thumb_tip_joint") + tuple(j for f in FINGERS for j in (f + "_q1", f + "_q2", f + "_tip_joint"))
        reference = np.stack([frames[n] for n in node_names])
        native_local = (self.keypoints() - self.initial_wrist[:3]) @ self.initial_rotation
        error = np.linalg.norm(reference - native_local, axis=1)
        self.report["keypoint_fk_error_m"] = error.tolist()
        if error.max() > 0.005:
            raise RuntimeError(f"Policy/native hand geometry differs by {error.max():.4f} m; refusing control")

    def reset(self):
        self.steps = 0
        self.history = []
        self.lift_step = None
        self.lift_wrist_target = None
        self.contact_streak = 0
        self.initial_tool_height = float(self.tool.data.root_link_pose_w.torch[0, 2])
        self.initial_wrist = self.robot.data.body_link_pose_w.torch[0, self.wrist_id].cpu().numpy().copy()
        self.initial_rotation = rotation(self.initial_wrist[3:])
        self.initial_object_rotation = rotation(self.tool.data.root_link_pose_w.torch[0, 3:].cpu().numpy())
        points = self.keypoints()
        self.hand_center = ((points[[5, 8, 11, 14]].mean(axis=0) + points[3]) / 2 - points[0]) @ self.initial_rotation
        q = self.robot.data.joint_pos.torch[0, self.qids].cpu().numpy()
        self.last_raw_target = np.concatenate((np.zeros(6), q))
        self.verify_fk(q)
        collisions = self.collision_checker.check(self.robot.joint_names, self.robot.data.joint_pos.torch[0].cpu().numpy())
        self.report["initial_collisions"] = collisions
        if collisions:
            raise RuntimeError(f"Robot is in collision after settling; refusing policy control: {collisions}")
        arm_q = self.robot.data.joint_pos.torch[0, self.armids].cpu().numpy()
        fk = self.kinematics.forward(arm_q)
        error = np.linalg.norm(fk[:3, 3] - self.initial_wrist[:3])
        rot_error = np.linalg.norm(Rotation.from_matrix(fk[:3, :3] @ self.initial_rotation.T).as_rotvec())
        self.report["arm_fk_position_error_m"] = float(error)
        self.report["arm_fk_orientation_error_rad"] = float(rot_error)
        if error > 0.002 or rot_error > 0.002:
            raise RuntimeError(f"UR5e kinematics mismatch: {error} m, {rot_error} rad")

    def act(self, dt):
        if self.steps >= self.max_steps:
            return None
        robot, tool = self.robot, self.tool
        q = robot.data.joint_pos.torch[0, self.qids].cpu().numpy()
        wrist = robot.data.body_link_pose_w.torch[0, self.wrist_id].cpu().numpy()
        rw = rotation(wrist[3:])
        obj = tool.data.root_link_pose_w.torch[0].cpu().numpy()
        ro = rotation(obj[3:])
        wvel = robot.data.body_link_vel_w.torch[0, self.wrist_id].cpu().numpy()
        ovel = tool.data.root_link_vel_w.torch[0].cpu().numpy()
        goal_rotation = ro @ self.initial_object_rotation.T @ self.initial_rotation
        relative_euler = Rotation.from_matrix(self.initial_rotation.T @ rw).as_euler("XYZ")
        goal_euler = Rotation.from_matrix(self.initial_rotation.T @ goal_rotation).as_euler("XYZ")
        root_local = (wrist[:3] - self.initial_wrist[:3]) @ self.initial_rotation
        raw_q = np.concatenate((root_local, relative_euler, q))
        target_center = ro @ self.center_local + obj[:3]
        center_error = (target_center - wrist[:3]) @ rw - self.hand_center
        forces = []
        for name in CONTACT_BODIES:
            matrix = self.sensors.policy_contacts[name].data.force_matrix_w.torch
            forces.append(float(torch.linalg.vector_norm(matrix[0].sum(dim=(0, 1))).item()))
        forces = np.asarray(forces)
        contacting_fingers = sum(bool(np.any(forces[i:i+2] > 0.05)) for i in (1, 3, 5, 7, 9))
        self.contact_streak = self.contact_streak + 1 if contacting_fingers >= 2 else 0
        if self.lift_after_steps > 0 and self.lift_step is None and self.steps >= self.lift_after_steps:
            if not self.lift_contact_gate or self.contact_streak >= 20:
                self.lift_step = self.steps
                self.lift_wrist_target = wrist[:3].copy() + np.array([0., 0., self.lift_height])
        # Contact impulses use the physics time step, matching the upstream last
        # integration-step impulse rather than accumulating an entire episode.
        impulses = forces * dt
        contacts = (forces > 1e-4).astype(float)
        nodes = self.keypoints()
        cloud = self.cloud_local @ ro.T + obj[:3]
        nearest = cloud[np.linalg.norm(nodes[:, None] - cloud[None], axis=-1).argmin(axis=1)]
        displacement_wrist = (nearest - nodes) @ rw
        obs = np.concatenate((
            center_error, relative_euler - goal_euler, q,
            self.last_raw_target - raw_q, wvel[:3] @ rw, wvel[3:] @ rw,
            contacts, impulses, (ovel[:3] - wvel[:3]) @ rw, (ovel[3:] - wvel[3:]) @ rw,
            np.zeros(22), displacement_wrist.reshape(-1), np.zeros(48),
        )).astype(np.float32)
        if obs.shape != (184,) or not np.isfinite(obs).all():
            raise RuntimeError("Invalid native policy observation")
        with torch.inference_mode():
            action = self.actor(torch.from_numpy(obs[None]).to(self.device), self.hand_type)[0].cpu().numpy()
        if action.shape != (16,) or not np.isfinite(action).all():
            raise RuntimeError("Invalid learned action")
        finger_target = q + 0.015 * action[6:]
        desired_position = target_center - rw @ self.hand_center + self.initial_rotation @ (0.005 * action[:3])
        if self.lift_step is not None:
            if self.lift_contact_gate:
                desired_position = self.lift_wrist_target.copy()
            else:
                # Original evaluator calls switch_root_guidance(True), whose
                # ABILITY_TEST implementation adds 0.2 m world Z to the bias.
                desired_position[2] += self.lift_height
        desired_rotation = goal_rotation @ Rotation.from_euler("XYZ", 0.005 * action[3:6]).as_matrix()
        position_error = desired_position - wrist[:3]
        orientation_error = Rotation.from_matrix(desired_rotation @ rw.T).as_rotvec()
        error = torch.as_tensor(np.concatenate((position_error, orientation_error)), device=self.device, dtype=torch.float32)
        qarm = robot.data.joint_pos.torch[0, self.armids].cpu().numpy()
        numerical_jacobian = self.kinematics.jacobian(qarm)
        if self.steps == 0:
            backend_jacobian = robot.data.body_link_jacobian_w.torch[0, self.wrist_id - 1][:, self.armids]
            jac_error = np.max(np.abs(backend_jacobian.cpu().numpy() - numerical_jacobian))
            self.report["backend_jacobian_vs_fk_max_error"] = float(jac_error)
            self.report["ik_jacobian"] = "finite differences of manufacturer MJCF FK; FK checked against simulator"
        live_fk = self.kinematics.forward(qarm)
        if np.linalg.norm(live_fk[:3, 3] - wrist[:3]) > 0.002:
            raise RuntimeError("UR5e FK no longer agrees with the simulator")
        jacobian = torch.as_tensor(numerical_jacobian, device=self.device, dtype=torch.float32)
        damping = 0.05
        delta = jacobian.T @ torch.linalg.solve(jacobian @ jacobian.T + damping**2 * torch.eye(6, device=self.device), error)
        motor = robot.data.joint_pos.torch[:, self.adapter.indices].clone()
        # Scale the entire vector to preserve the Cartesian descent direction.
        delta *= min(1.0, 0.0035 / max(float(delta.abs().max()), 1e-8))
        motor[:, :6] += delta
        motor[0, 10] = float(finger_target[1])
        motor[0, 11] = float(finger_target[0])
        k, b = 1.05851325, 0.72349796
        for i in range(4):
            mcp, pip = finger_target[2 + i * 2:4 + i * 2]
            motor[0, 6 + i] = float((mcp + k * (pip - b)) / (1 + k*k))
        motor = torch.clamp(motor, min=self.adapter.bounds[..., 0], max=self.adapter.bounds[..., 1])
        motor, filtering = filter_commands(self.adapter, self.collision_checker, motor, dt)
        payload = self.adapter.schema()
        payload["positions"] = motor[0].tolist()
        self.steps += 1
        self.history.append({"step": self.steps, "distance_to_goal_m": float(np.linalg.norm(position_error)),
                             "lift_active": self.lift_step is not None, "contacting_finger_count": contacting_fingers,
                             "blocked_collisions": filtering["blocked_request"], "command_filter": filtering,
                             "wrist_position_m": wrist[:3].tolist(), "arm_position_rad": robot.data.joint_pos.torch[0, self.armids].tolist(),
                             "action": action.tolist(), "motor_targets_rad": motor[0].tolist(),
                             "tool_position_m": obj[:3].tolist(), "contact_force_N": forces.tolist(),
                             "observation": obs.tolist()})
        return payload

    def observe_applied_target(self, target):
        """Update feedback only after the command adapter has actually applied it."""
        arm_target = target[0, self.armids].cpu().numpy()
        wrist_target = self.kinematics.forward(arm_target)
        self.last_raw_target = np.concatenate((
            (wrist_target[:3, 3] - self.initial_wrist[:3]) @ self.initial_rotation,
            Rotation.from_matrix(self.initial_rotation.T @ wrist_target[:3, :3]).as_euler("XYZ"),
            target[0, self.qids].cpu().numpy(),
        ))
        if self.history:
            self.history[-1]["applied_simulated_targets_rad"] = target[0].tolist()
            self.history[-1]["applied_raw_target"] = self.last_raw_target.tolist()

    def save(self, destination):
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.report.update({"connected_to_robot": self.steps > 0, "policy_steps": self.steps,
                            "rollout": self.history, "grasp_success_validated": False})
        pose = self.tool.data.root_link_pose_w.torch[0].cpu().numpy()
        q = self.robot.data.joint_pos.torch[0].cpu().numpy()
        wrist = self.robot.data.body_link_pose_w.torch[0, self.wrist_id].cpu().numpy()
        center_error = rotation(pose[3:]) @ self.center_local + pose[:3] - (rotation(wrist[3:]) @ self.hand_center + wrist[:3])
        heights = [x["tool_position_m"][2] - self.initial_tool_height for x in self.history]
        self.report["lift_result"] = {
            "triggered_at_step": self.lift_step, "initial_tool_height_m": self.initial_tool_height,
            "current_wrist_rise_since_lift_m": None if self.lift_wrist_target is None else float(wrist[2] - (self.lift_wrist_target[2] - self.lift_height)),
            "maximum_tool_rise_m": max(heights, default=0.), "current_tool_rise_m": float(pose[2] - self.initial_tool_height),
            "tool_hand_center_distance_m": float(np.linalg.norm(center_error)),
            "lift_retention_check_passed": bool(self.lift_step is not None and len(heights) >= 50
                and min(heights[-50:]) >= .1 and pose[2] - self.initial_tool_height >= .1
                and np.linalg.norm(center_error) < .1),
        }
        self.report["current_configuration_collisions"] = self.collision_checker.check(self.robot.joint_names, q)
        self.report["current_joint_position_rad"] = q.tolist()
        self.report["current_joint_names"] = self.robot.joint_names
        self.report["current_tool_pose_world_m_xyzw"] = pose.tolist()
        destination.write_text(json.dumps(self.report, indent=2) + "\n")
