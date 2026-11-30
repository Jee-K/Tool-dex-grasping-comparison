"""Simulation observations for the PSYONIC/UR5e control interface."""
from __future__ import annotations

import io
import time

import imageio.v2 as imageio
import numpy as np
import torch

from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
import isaaclab.sim as sim_utils
from isaaclab.utils.math import quat_apply
from isaaclab_physx.renderers import IsaacRtxRendererCfg
from pxr import Usd, UsdPhysics

from robot_interface import ROBOT_ID


class RobotSensors:
    def __init__(self, sim, robot, tools, camera_enabled: bool, learned_policy: bool = False):
        self.sim, self.robot, self.tools = sim, robot, tools
        self.contacts = {}
        self.policy_contacts = {}
        stage = sim.stage
        self.self_collision_enabled = any(
            prim.GetAttribute("physxArticulation:enabledSelfCollisions").Get() is True
            for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Hand"))
            if prim.HasAttribute("physxArticulation:enabledSelfCollisions")
        )
        if not self.self_collision_enabled:
            raise RuntimeError("UR5e scene must have PhysX self-collision enabled")
        distal = {"index_int_dist", "middle_int_dist", "ring_int_dist", "pinky_int_dist", "thumb_mcp"}
        for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Hand")):
            if prim.GetName() in distal and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                self.contacts[prim.GetName()] = ContactSensor(ContactSensorCfg(
                    prim_path=str(prim.GetPath()), update_period=0.0, track_friction_forces=True,
                ))
        for tool in tools:
            name = tool.cfg.prim_path.rsplit("/", 1)[-1]
            bodies = [p for p in Usd.PrimRange(stage.GetPrimAtPath(tool.cfg.prim_path)) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
            if len(bodies) != 1:
                raise RuntimeError(f"Expected one rigid body for {name}; found {len(bodies)}")
            self.contacts[name] = ContactSensor(ContactSensorCfg(
                prim_path=str(bodies[0].GetPath()), update_period=0.0, track_friction_forces=True,
            ))
        if len(self.contacts) != 5 + len(tools):
            raise RuntimeError(f"Unexpected contact body mapping: {list(self.contacts)}")
        if learned_policy:
            from dexgrasp_bridge import CONTACT_BODIES
            hammer = self.contacts["claw_hammer"].cfg.prim_path
            for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Hand")):
                if prim.GetName() in CONTACT_BODIES and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    self.policy_contacts[prim.GetName()] = ContactSensor(ContactSensorCfg(
                        prim_path=str(prim.GetPath()), filter_prim_paths_expr=[hammer], update_period=0.0,
                    ))
            if len(self.policy_contacts) != 11:
                raise RuntimeError(f"Expected eleven policy contact bodies, got {list(self.policy_contacts)}")
        self.camera = None
        if camera_enabled:
            self.camera = Camera(CameraCfg(
                prim_path="/World/PolicyCamera", update_period=0.1,
                width=320, height=240, data_types=["rgb", "distance_to_image_plane"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=32.0, clipping_range=(0.05, 4.0)),
                renderer_cfg=IsaacRtxRendererCfg(),
            ))

    def initialize(self):
        if self.camera is not None:
            self.camera.set_world_poses_from_view(
                eyes=torch.tensor([[1.0, -1.2, 1.0]], device=self.sim.device),
                targets=torch.tensor([[0.15, 0.0, 0.35]], device=self.sim.device),
            )
        self.wrist_index = self.robot.body_names.index("ability_hand")

    def update(self, dt):
        for sensor in (*self.contacts.values(), *self.policy_contacts.values()):
            sensor.update(dt)
        if self.camera is not None:
            self.camera.update(dt)

    def snapshot(self, adapter, step):
        q = self.robot.data.joint_pos.torch
        qd = self.robot.data.joint_vel.torch
        wrist = self.robot.data.body_link_pose_w.torch[:, self.wrist_index]
        tensors = [q, qd, wrist]
        state = {
            "ready": True, "robot": ROBOT_ID, "simulation_step": step,
            "simulation_time_s": step * self.sim.get_physics_dt(), "wall_time_s": time.time(),
            "quaternion_order": "xyzw", "joint_names": list(adapter.schema()["joint_names"]),
            "joint_position_rad": q[0, adapter.indices].tolist(),
            "joint_velocity_rad_s": qd[0, adapter.indices].tolist(),
            "simulated_joint_names": self.robot.joint_names,
            "simulated_joint_position_rad": q[0].tolist(),
            "target_position_rad": adapter.last_target[0, adapter.indices].tolist(),
            "requested_position_rad": adapter.requested[0].tolist(),
            "accepted_action_count": adapter.accepted_actions,
            "wrist_link_pose_world_m_xyzw": wrist[0].tolist(),
            "tools": {}, "contact_forces_world_N": {},
            "contact_modality": "simulated distal-link/tool forces; not calibrated PSYONIC FSR tactile readings",
            "robot_gravity_compensation": True, "self_collision_enabled": self.self_collision_enabled,
            "learned_policy_connected": adapter.learned_policy_connected,
            "policy_status": adapter.policy_status,
        }
        for tool in self.tools:
            name = tool.cfg.prim_path.rsplit("/", 1)[-1]
            pose = tool.data.root_link_pose_w.torch
            tensors.append(pose)
            state["tools"][name] = {"pose_world_m_xyzw": pose[0].tolist()}
        for name, sensor in self.contacts.items():
            force = sensor.data.net_forces_w.torch
            tensors.append(force)
            state["contact_forces_world_N"][name] = force[0].reshape(-1, 3).sum(dim=0).tolist()
        if not all(torch.isfinite(t).all().item() for t in tensors):
            raise RuntimeError("Non-finite robot, tool, or force observation")
        if self.camera is None:
            return state, None, None
        output = self.camera.data.output
        rgb = output["rgb"].torch[0, ..., :3].cpu().numpy().astype(np.uint8)
        depth = output["distance_to_image_plane"].torch[0, ..., 0]
        valid = torch.isfinite(depth) & (depth > 0.05) & (depth < 4.0)
        clean_depth = torch.where(valid, depth, 0.0)
        intrinsics = self.camera.data.intrinsic_matrices.torch[0]
        camera_pos = self.camera.data.pos_w.torch[0]
        camera_rot = self.camera.data.quat_w_ros.torch[0]
        v, u = torch.meshgrid(torch.arange(240, device=depth.device), torch.arange(320, device=depth.device), indexing="ij")
        points = torch.stack(((u - intrinsics[0, 2]) * clean_depth / intrinsics[0, 0], (v - intrinsics[1, 2]) * clean_depth / intrinsics[1, 1], clean_depth), dim=-1)[valid]
        points = quat_apply(camera_rot.expand(len(points), -1), points) + camera_pos
        colors = output["rgb"].torch[0, ..., :3][valid].to(torch.float32) / 255.0
        roi = (points[:, 0] > -0.4) & (points[:, 0] < 0.9) & (points[:, 1] > -0.6) & (points[:, 1] < 0.7) & (points[:, 2] > 0.05) & (points[:, 2] < 1.4)
        cloud = torch.cat((points[roi], colors[roi]), dim=-1)
        if len(cloud) > 10000:
            cloud = cloud[torch.linspace(0, len(cloud) - 1, 10000, device=cloud.device).long()]
        arrays = {
            "rgb": rgb, "depth_m": clean_depth.cpu().numpy(), "depth_valid": valid.cpu().numpy(),
            "intrinsics": intrinsics.cpu().numpy(), "camera_position_world_m": camera_pos.cpu().numpy(),
            "camera_quaternion_ros_xyzw": camera_rot.cpu().numpy(),
            "scene_pointcloud_world_xyz_rgb": cloud.cpu().numpy(),
        }
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        state["camera"] = {
            "width": 320, "height": 240, "depth_units": "m", "depth_type": "distance_to_image_plane",
            "valid_depth_fraction": valid.float().mean().item(), "scene_point_count": len(cloud),
            "pointcloud_note": "world-frame scene crop, includes robot; no UniDex masking/normalization applied",
            "rgb_endpoint": "/rgb.png", "arrays_endpoint": "/sensors.npz",
        }
        return state, imageio.imwrite("<bytes>", rgb, format="png"), buffer.getvalue()
