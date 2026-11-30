"""Simulation-only action contract for a right PSYONIC Ability Hand on UR5e."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from typing import Any

import torch

ROBOT_ID = "ur5e_psyonic_right_large_v1"
ARM_JOINTS = (
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
)
HAND_MOTORS = ("index_mcp", "middle_mcp", "ring_mcp", "pinky_mcp", "thumb_mcp", "thumb_cmc")
ACTION_NAMES = ARM_JOINTS + HAND_MOTORS
COUPLINGS = {f"{finger}_pip": f"{finger}_mcp" for finger in ("index", "middle", "ring", "pinky")}


class JointCommandAdapter:
    """Map 12 named motor targets to 16 simulated joints, independent of engine ordering.

    Coupling follows the manufacturer's linear simulation approximation. It is
    command coupling, not a calibrated four-bar mechanical constraint.
    """

    def __init__(self, joint_names, limits: torch.Tensor, initial: torch.Tensor):
        self.names = list(joint_names)
        expected = set(ACTION_NAMES) | set(COUPLINGS)
        if len(self.names) != 16 or set(self.names) != expected:
            raise ValueError(f"Expected the 16-joint UR5e/right-PSYONIC model, got {self.names}")
        self.indices = [self.names.index(name) for name in ACTION_NAMES]
        self.limits = limits.clone()
        self.initial = initial.clone()
        self.last_target = initial.clone()
        self.requested = initial[:, self.indices].clone()
        self.bounds = limits[:, self.indices, :].clone()
        self.bounds[..., 0] += 0.001
        self.bounds[..., 1] -= 0.001
        self.speed = initial.new_tensor([0.35] * 6 + [1.0] * 6)
        self.accepted_actions = 0
        self.learned_policy_connected = False
        self.policy_status = {"phase": "manual", "training_run": False}

    def schema(self) -> dict:
        return {
            "robot": ROBOT_ID,
            "action_type": "absolute_joint_positions",
            "units": "rad",
            "joint_names": list(ACTION_NAMES),
            "positions": self.initial[0, self.indices].tolist(),
            "limits_rad": self.bounds[0].tolist(),
            "max_target_speed_rad_s": self.speed.tolist(),
            "quaternion_order": "xyzw",
            "world_units": "m",
            "linkage": "command-level linear MCP/PIP approximation; not hardware-calibrated",
            "learned_policy_connected": self.learned_policy_connected,
            "policy_status": self.policy_status,
        }

    def validate(self, payload: dict) -> torch.Tensor:
        if not isinstance(payload, dict):
            raise ValueError("Action must be a JSON object")
        for key, expected in (
            ("robot", ROBOT_ID), ("action_type", "absolute_joint_positions"),
            ("units", "rad"), ("joint_names", list(ACTION_NAMES)),
        ):
            if payload.get(key) != expected:
                raise ValueError(f"Action contract mismatch for {key}; expected {expected!r}")
        value = torch.as_tensor(payload.get("positions"), dtype=self.initial.dtype, device=self.initial.device)
        if value.shape != (12,) or not torch.isfinite(value).all():
            raise ValueError("positions must contain exactly 12 finite motor targets")
        if ((value < self.bounds[0, :, 0]) | (value > self.bounds[0, :, 1])).any():
            raise ValueError("Motor target outside the advertised joint limits")
        return value.unsqueeze(0)

    def accept(self, payload: dict) -> None:
        self.requested = self.validate(payload)
        self.accepted_actions += 1

    def preview(self, motor_targets: torch.Tensor, dt: float) -> torch.Tensor:
        """Predict exactly the rate-limited, coupled command without changing state."""
        if not 0.0 < dt <= 0.1:
            raise ValueError("Control time step must be in (0, 0.1] seconds")
        if motor_targets.shape != self.requested.shape or not torch.isfinite(motor_targets).all():
            raise ValueError("Expected finite motor targets with shape (1, 12)")
        motor_targets = torch.clamp(motor_targets, min=self.bounds[..., 0], max=self.bounds[..., 1])
        result = self.last_target.clone()
        previous = self.last_target[:, self.indices]
        delta = torch.clamp(motor_targets - previous, min=-self.speed * dt, max=self.speed * dt)
        result[:, self.indices] = previous + delta
        for pip, mcp in COUPLINGS.items():
            index = self.names.index(pip)
            coupled = 0.72349796 + 1.05851325 * result[:, self.names.index(mcp)]
            result[:, index] = torch.clamp(
                coupled, min=self.limits[:, index, 0] + 0.001, max=self.limits[:, index, 1] - 0.001,
            )
        return result

    def step(self, dt: float) -> torch.Tensor:
        self.last_target = self.preview(self.requested, dt)
        return self.last_target

    def reset(self) -> None:
        self.last_target = self.initial.clone()
        self.requested = self.initial[:, self.indices].clone()


class RobotEndpoint:
    """Loopback-only observation/action endpoint; simulator access stays on its main thread."""

    def __init__(self, adapter: JointCommandAdapter, port: int = 8090):
        self.adapter = adapter
        self.lock = threading.Lock()
        self.pending = None
        self.reset_requested = False
        self.stop_requested = False
        self.state: dict[str, Any] = {"ready": False}
        self.rgb = None
        self.sensor_data = None
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def send(self, status, data, content_type="application/json"):
                body = json.dumps(data, allow_nan=False).encode() if content_type == "application/json" else data
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                with endpoint.lock:
                    if self.path == "/schema":
                        self.send(200, endpoint.adapter.schema())
                    elif self.path == "/state":
                        self.send(200, endpoint.state)
                    elif self.path in ("/rgb.png", "/sensors.npz"):
                        data = endpoint.rgb if self.path == "/rgb.png" else endpoint.sensor_data
                        self.send(200 if data else 503, data or b"Sensors not ready", "image/png" if self.path == "/rgb.png" else "application/octet-stream")
                    else:
                        self.send(404, {"error": "Use /schema, /state, /rgb.png or /sensors.npz"})

            def do_POST(self):
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if length > 16384:
                        raise ValueError("Action payload is too large")
                    payload = json.loads(self.rfile.read(length) or b"{}")
                    with endpoint.lock:
                        if self.path == "/action":
                            if endpoint.adapter.policy_status.get("phase") == "running":
                                raise ValueError("Learned policy owns control during this bounded rollout; wait for holding phase or stop the scene")
                            endpoint.adapter.validate(payload)
                            endpoint.pending = payload
                        elif self.path == "/reset":
                            endpoint.reset_requested = True
                        elif self.path == "/stop":
                            endpoint.stop_requested = True
                        else:
                            self.send(404, {"error": "Unknown endpoint"})
                            return
                    self.send(202, {"queued": True})
                except (ValueError, TypeError, RuntimeError) as exc:
                    self.send(400, {"error": str(exc)})

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def poll(self) -> tuple[dict | None, bool, bool]:
        with self.lock:
            result = self.pending, self.reset_requested, self.stop_requested
            self.pending = None
            self.reset_requested = False
            return result

    def publish(self, state, rgb=None, sensor_data=None) -> None:
        with self.lock:
            self.state = state
            if rgb is not None:
                self.rgb = rgb
                self.sensor_data = sensor_data

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
