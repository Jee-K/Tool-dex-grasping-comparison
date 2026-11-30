"""Inspect the right PSYONIC hand in Isaac Lab with the Isaac Sim viewport.

The slow open/close motion is a scripted preview, not a trained policy or a
calibrated hardware controller. No hardware connection is opened.
"""

import argparse
import math
from pathlib import Path
import time
import xml.etree.ElementTree as ET

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--size", choices=("large", "small"), default="large")
parser.add_argument("--mount", choices=("fixed", "ur5e"), default="fixed")
parser.add_argument("--tools", action="store_true", help="Add benchmark hammer and screwdriver on a physical table.")
parser.add_argument("--motion", choices=("cycle", "open", "closed"), default="cycle")
parser.add_argument("--offscreen", action="store_true", help="Run without a desktop window.")
parser.add_argument("--steps", type=int, default=0, help="Stop after this many steps; 0 runs until closed.")
parser.add_argument("--screenshot", type=Path, help="Save the last frame as a PNG.")
parser.add_argument("--interface", action="store_true", help="Accept simulation motor commands on loopback HTTP.")
parser.add_argument("--camera", action="store_true", help="Publish RGB, depth and scene points through the interface.")
parser.add_argument("--port", type=int, default=8090)
parser.add_argument("--policy", choices=("dexgrasp-zero",), help="Experimental released Ability grasp-policy bridge.")
parser.add_argument("--policy-steps", type=int, default=600, help="Bound learned control, then hold the final pose.")
parser.add_argument("--lift-after-steps", type=int, default=0, help="Enable scripted lift guidance after this many policy steps; 0 disables it.")
parser.add_argument("--lift-height", type=float, default=0.2)
parser.add_argument("--lift-contact-gate", action="store_true", help="Wait for sustained contact on two fingers, then test a fixed wrist-height lift.")
parser.add_argument("--pregrasp-start", action="store_true", help="Initialize a nearby IK grasp-test pose; not a learned approach.")
parser.add_argument("--pregrasp-method", choices=("inspection", "checkpoint"), default="inspection", help="Hand pose convention for the scripted grasp-test initialization.")
parser.add_argument("--bench", action="store_true", help="Use the raised table farther from the robot base.")
parser.add_argument("--hold-policy", action="store_true", help="Hold the starting pose without executing the policy.")
parser.add_argument("--view", choices=("front", "side"), default="front")
add_launcher_args(parser)
args = parser.parse_args()
if args.pregrasp_start:
    args.bench = True
if args.screenshot or args.camera:
    args.enable_cameras = True
if args.offscreen and args.steps <= 0 and not args.interface:
    parser.error("--offscreen requires a positive --steps limit")
if args.mount == "ur5e" and args.size != "large":
    parser.error("The manufacturer's UR5e assembly contains the large right hand.")
if args.interface and args.mount != "ur5e":
    parser.error("The motor interface requires --mount ur5e")
if args.camera and not args.interface:
    parser.error("--camera requires --interface")
if args.policy and (not args.interface or not args.tools or args.policy_steps < 1):
    parser.error("--policy requires --interface --tools and positive --policy-steps")
if args.lift_after_steps < 0 or not 0 < args.lift_height <= 0.25:
    parser.error("Lift step must be nonnegative and lift height must be in (0, 0.25] metres")
if args.lift_after_steps and (not args.policy or args.lift_after_steps >= args.policy_steps):
    parser.error("Lift guidance requires a policy and a lift step below --policy-steps")

import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg
from isaaclab_visualizers.kit import KitVisualizerCfg

PROJECT = Path(__file__).resolve().parents[1]
ARM_HOME = {
    "shoulder_pan_joint": -1.5708, "shoulder_lift_joint": -1.5708,
    "elbow_joint": 1.5708, "wrist_1_joint": -1.5708,
    "wrist_2_joint": -1.5708, "wrist_3_joint": 0.0,
}


def prepare_model() -> Path:
    """Create a fixed-base copy with absolute mesh paths; preserve vendor files."""
    assets = PROJECT / "vendor/ability-hand-api/python/ah_simulators/mujoco_xml"
    if args.mount == "ur5e":
        assets = assets / "universal_robots_ur5e"
        source = assets / "ur5e.xml"
    else:
        source = assets / "hands" / f"abh_right_{args.size}.xml"
    tree = ET.parse(source)
    tree.getroot().find("compiler").set("meshdir", str(assets / "assets"))
    for keyframes in list(tree.getroot().findall("keyframe")):
        tree.getroot().remove(keyframes)
    for body in tree.getroot().iter("body"):
        for joint in list(body.findall("joint")):
            if joint.get("type") == "free":
                body.remove(joint)
    destination = PROJECT / "artifacts" / f"ability_hand_right_{args.size}_{args.mount}_preview.xml"
    destination.parent.mkdir(parents=True, exist_ok=True)
    text = ET.tostring(tree.getroot(), encoding="unicode")
    if not destination.exists() or destination.read_text() != text:
        destination.write_text(text)
    return destination


def main() -> None:
    model_path = prepare_model()
    cfg = sim_utils.SimulationCfg(
        device=args.device,
        dt=0.01 if args.policy else 1.0 / 120.0,
        render_interval=2,
        gravity=(0.0, 0.0, -9.81 if args.tools else 0.0),
        visualizer_cfgs=[KitVisualizerCfg(
            headless=args.offscreen,
            eye=((-0.4, -1.5, 0.85) if args.view == "side" else (1.1, -1.3, 1.1)) if args.mount == "ur5e" else ((0.65, -0.75, 0.55) if args.tools else (0.32, -0.42, 0.34)),
            lookat=(0.3, 0.0, 0.45) if args.mount == "ur5e" else ((0.15, 0.0, 0.2) if args.tools else (0.0, 0.0, 0.22)),
            window_width=1280,
            window_height=720,
        )],
    )
    with launch_simulation(cfg, args):
        sim = sim_utils.SimulationContext(cfg)
        ground = sim_utils.GroundPlaneCfg()
        ground.func("/World/Ground", ground)
        light = sim_utils.DomeLightCfg(intensity=3000.0, color=(0.9, 0.93, 1.0))
        light.func("/World/Light", light)
        stand = sim_utils.CylinderCfg(
            radius=0.022, height=0.12,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.3, 0.4)),
        )
        stand.func("/World/Stand", stand, translation=(0.0, 0.0, 0.06))
        tools = []
        if args.tools:
            table = sim_utils.CuboidCfg(
                size=(0.45, 0.42, 0.04), collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.22, 0.12)),
            )
            table.func("/World/ToolTable", table, translation=(0.65, -0.03, 0.32) if args.bench else (0.3, -0.03, 0.12))
            for category, name, position in (
                ("hammer", "claw_hammer", (0.22, -0.13, 0.24)),
                ("screwdriver", "long_screwdriver", (0.22, 0.07, 0.24)),
            ):
                if args.bench:
                    # Start on the surface so falling tools cannot strike the
                    # nearby hand before the static pose check has completed.
                    position = (position[0] + 0.35, position[1], 0.351 if name == "claw_hammer" else 0.354)
                path = PROJECT / "vendor/simtoolreal/assets/urdf/dextoolbench" / category / name / f"{name}_decomposed.urdf"
                tools.append(RigidObject(RigidObjectCfg(
                    prim_path=f"/World/Tools/{name}",
                    spawn=sim_utils.UrdfFileCfg(
                        asset_path=str(path), fix_base=False, joint_drive=None,
                        activate_contact_sensors=args.interface,
                        usd_dir=str(PROJECT / "artifacts/usd/tools" / name),
                        articulation_props=PhysxArticulationCfg(articulation_enabled=False),
                    ),
                    init_state=RigidObjectCfg.InitialStateCfg(pos=position),
                )))
        joint_initial = {".*_mcp": 0.01, "thumb_cmc": -0.01, ".*_pip": 0.77}
        actuators = {"preview": ImplicitActuatorCfg(
            joint_names_expr=[".*_mcp|.*_pip|thumb_cmc"],
            stiffness=2.0, damping=0.1, joint_effort_limit=1.0,
        )}
        if args.mount == "ur5e":
            joint_initial.update(ARM_HOME)
            actuators["arm_hold"] = ImplicitActuatorCfg(
                joint_names_expr=[".*_joint"], stiffness=1000.0,
                damping=80.0, joint_effort_limit=150.0,
            )
        robot = Articulation(ArticulationCfg(
            prim_path="/World/Hand",
            spawn=sim_utils.MjcfFileCfg(
                asset_path=str(model_path),
                usd_dir=str(PROJECT / "artifacts" / "usd" / f"right_{args.size}_{args.mount}"),
                fix_base=True,
                activate_contact_sensors=args.interface,
                self_collision=args.mount == "ur5e",
                articulation_props=PhysxArticulationCfg(enabled_self_collisions=args.mount == "ur5e"),
                rigid_props=PhysxRigidBodyCfg(disable_gravity=True),
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, 0.12),
                joint_pos=joint_initial,
            ),
            actuators=actuators,
        ))
        endpoint = None
        sensors = None
        policy = None
        if args.interface:
            from robot_interface import JointCommandAdapter, RobotEndpoint
            from robot_sensors import RobotSensors
            sensors = RobotSensors(sim, robot, tools, args.camera, learned_policy=bool(args.policy))
        sim.reset()
        dt = sim.get_physics_dt()
        target = robot.data.default_joint_pos.torch.clone()
        names = robot.joint_names
        if args.pregrasp_start:
            if not args.policy:
                raise ValueError("--pregrasp-start requires --policy")
            from robot_collision import RobotCollisionChecker
            collision_checker = RobotCollisionChecker(bench=args.bench)
            solution, collision_report = collision_checker.choose_pregrasp(
                names, target[0].cpu().numpy(), list(ARM_HOME), method=args.pregrasp_method,
                tool_pose=tools[0].data.root_link_pose_w.torch[0].cpu().numpy(),
            )
            target[:] = torch.as_tensor(solution, device=target.device, dtype=target.dtype)
            destination = PROJECT / "artifacts/dexgrasp-zero/initial-collision-check.json"
            destination.parent.mkdir(parents=True, exist_ok=True)
            import json
            destination.write_text(json.dumps(collision_report, indent=2) + "\n")
            robot.write_joint_state_to_sim_index(position=target, velocity=torch.zeros_like(target))
            robot.data.default_joint_pos.torch[:] = target
            robot.reset()
            robot.update(0.0)
            print("Initialized scripted IK pregrasp test pose (not a learned approach).", flush=True)
        if sensors is not None:
            sensors.initialize()
            adapter = JointCommandAdapter(names, robot.data.joint_pos_limits.torch, target)
            if args.policy:
                adapter.policy_status = {"name": args.policy, "phase": "held_initial" if args.hold_policy else "warming_up", "training_run": False}
            endpoint = RobotEndpoint(adapter, args.port)
            print(f"Simulation motor interface: http://127.0.0.1:{args.port}/schema", flush=True)
        print(f"\nPSYONIC right-{args.size} preview ready. Joints: {names}", flush=True)
        print("Policy HELD: inspecting initial pose." if args.hold_policy else ("Experimental learned grasp bridge pending warm-up." if args.policy else "Simulation commands only; no learned policy connected."), flush=True)
        print("No hardware connection. Close the window or press Ctrl+C to stop.", flush=True)
        count = 0
        try:
            while sim.is_running() and (args.steps == 0 or count < args.steps):
                start = time.monotonic()
                if endpoint is not None:
                    action, reset, stop = endpoint.poll()
                    if stop:
                        break
                    if reset:
                        robot.write_joint_state_to_sim_index(
                            position=robot.data.default_joint_pos.torch,
                            velocity=torch.zeros_like(robot.data.default_joint_pos.torch),
                        )
                        robot.reset()
                        for tool in tools:
                            tool.write_root_pose_to_sim_index(root_pose=tool.data.default_root_pose.torch)
                            tool.write_root_velocity_to_sim_index(root_velocity=tool.data.default_root_vel.torch)
                            tool.reset()
                        for sensor in (*sensors.contacts.values(), *sensors.policy_contacts.values()):
                            sensor.reset()
                        adapter.reset()
                        if policy is not None:
                            policy.reset()
                    if args.policy and not args.hold_policy and count >= 120:
                        if policy is None:
                            from dexgrasp_bridge import DexGraspBridge
                            policy = DexGraspBridge(
                                robot, tools[0], sensors, adapter, args.policy_steps, bench=args.bench,
                                lift_after_steps=args.lift_after_steps, lift_height=args.lift_height,
                                lift_contact_gate=args.lift_contact_gate,
                            )
                            policy.report["pregrasp_initializer"] = args.pregrasp_method
                            print("Released DexGrasp-Zero Ability actor connected through experimental IK/linkage bridge.", flush=True)
                        learned_action = policy.act(dt)
                        if learned_action is not None:
                            action = learned_action
                        adapter.learned_policy_connected = policy.steps > 0
                        adapter.policy_status = {"name": args.policy, "phase": "running" if policy.steps < args.policy_steps else "holding_after_bounded_rollout", "steps": policy.steps, "step_limit": args.policy_steps, "training_run": False}
                    if action is not None:
                        adapter.accept(action)
                    target = adapter.step(dt)
                    if policy is not None and learned_action is not None:
                        policy.observe_applied_target(target)
                        if policy.steps % 100 == 0:
                            policy.save(PROJECT / "artifacts/dexgrasp-zero/native-rollout.json")
                amount = {"open": 0.0, "closed": 1.0}.get(args.motion)
                if amount is None:
                    amount = 0.5 - 0.5 * math.cos(2.0 * math.pi * count * dt / 8.0)
                for index, name in enumerate(names):
                    if endpoint is not None:
                        break
                    if name.endswith("_pip"):
                        # Manufacturer's approximate MCP/PIP relation, clipped to the model limits.
                        target[:, index] = max(0.77, 0.72349796 + 1.05851325 * amount)
                    elif name.endswith("_mcp"):
                        target[:, index] = amount
                    elif name == "thumb_cmc":
                        target[:, index] = -0.7 * amount
                limits = robot.data.joint_pos_limits.torch
                target[:] = torch.maximum(torch.minimum(target, limits[..., 1] - 0.001), limits[..., 0] + 0.001)
                robot.actuators.target_command.set_position_index(value=target)
                robot.write_data_to_sim()
                sim.step()
                robot.update(dt)
                for tool in tools:
                    tool.update(dt)
                    if not torch.isfinite(tool.data.root_pos_w.torch).all():
                        raise RuntimeError("Non-finite tool position")
                count += 1
                if sensors is not None:
                    sensors.update(dt)
                    if count >= 24 and count % 12 == 0:
                        endpoint.publish(*sensors.snapshot(adapter, count))
                if not torch.isfinite(robot.data.joint_pos.torch).all():
                    raise RuntimeError("Non-finite hand joint state")
                if not args.offscreen or args.interface:
                    time.sleep(max(0.0, dt - (time.monotonic() - start)))
            if args.screenshot:
                import imageio.v2 as imageio

                args.screenshot.parent.mkdir(parents=True, exist_ok=True)
                for _ in range(8):
                    frame = sim.visualizers[0].render_rgb_array()
                imageio.imwrite(args.screenshot, frame)
                print(f"Saved screenshot: {args.screenshot}", flush=True)
            print(f"Completed {count} simulation steps with finite joint states.", flush=True)
            displacement = (robot.data.joint_pos.torch - robot.data.default_joint_pos.torch).abs().max().item()
            print(f"Largest joint displacement from initial pose: {displacement:.3f} rad", flush=True)
            for tool in tools:
                position = tool.data.root_pos_w.torch[0].tolist()
                table_top = 0.34 if args.bench else 0.14
                if args.offscreen and not args.policy and not table_top <= position[2] <= table_top + 0.06:
                    raise RuntimeError(f"Tool did not settle on the tabletop: {position}")
                print(f"Tool settled at {position}", flush=True)
            if args.pregrasp_start:
                collisions = collision_checker.check(names, robot.data.joint_pos.torch[0].cpu().numpy())
                collision_report["settled_collisions"] = collisions
                collision_report["self_collision_enabled_in_usd"] = sensors.self_collision_enabled
                collision_report["policy_held"] = args.hold_policy
                destination.write_text(json.dumps(collision_report, indent=2) + "\n")
                if args.hold_policy and collisions:
                    raise RuntimeError(f"Static scene developed a collision: {collisions}")
        except KeyboardInterrupt:
            print("Preview stopped.", flush=True)
        finally:
            if policy is not None:
                policy.save(PROJECT / "artifacts/dexgrasp-zero/native-rollout.json")
            if endpoint is not None:
                endpoint.close()
            sim_utils.SimulationContext.clear_instance()


if __name__ == "__main__":
    main()
