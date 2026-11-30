"""UR5e wrist kinematics from the same manufacturer's MJCF used by the scene."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


class UR5Kinematics:
    def __init__(self):
        source = Path(__file__).resolve().parents[1] / "vendor/ability-hand-api/python/ah_simulators/mujoco_xml/universal_robots_ur5e/ur5e.xml"
        root = ET.parse(source).getroot()
        self.chain = []
        body = root.find("worldbody/body[@name='base']")
        while body is not None:
            pose = np.eye(4)
            pose[:3, 3] = np.fromstring(body.get("pos", "0 0 0"), sep=" ")
            if body.get("quat"):
                wxyz = np.fromstring(body.get("quat"), sep=" ")
                pose[:3, :3] = Rotation.from_quat(wxyz[[1, 2, 3, 0]]).as_matrix()
            elif body.get("euler"):
                pose[:3, :3] = Rotation.from_euler("xyz", np.fromstring(body.get("euler"), sep=" ")).as_matrix()
            joint = body.find("joint")
            axis = None if joint is None else np.fromstring(joint.get("axis", "0 1 0"), sep=" ")
            self.chain.append((pose, axis))
            if body.get("name") == "ability_hand":
                break
            body = body.find("body")

    def forward(self, q):
        transform = np.eye(4)
        transform[2, 3] = 0.12
        i = 0
        for pose, axis in self.chain:
            transform = transform @ pose
            if axis is not None:
                motion = np.eye(4)
                motion[:3, :3] = Rotation.from_rotvec(axis * q[i]).as_matrix()
                transform = transform @ motion
                i += 1
        return transform

    def jacobian(self, q):
        pose = self.forward(q)
        columns = []
        for i in range(6):
            delta = np.zeros(6)
            delta[i] = 1e-5
            shifted = self.forward(q + delta)
            columns.append(np.concatenate(((shifted[:3, 3] - pose[:3, 3]) / 1e-5,
                Rotation.from_matrix(shifted[:3, :3] @ pose[:3, :3].T).as_rotvec() / 1e-5)))
        return np.stack(columns, axis=1)

    def inverse(self, position, orientation, seed):
        def residual(q):
            pose = self.forward(q)
            return np.concatenate((pose[:3, 3] - position,
                0.3 * Rotation.from_matrix(orientation @ pose[:3, :3].T).as_rotvec()))
        solution = least_squares(residual, seed, bounds=(-2*np.pi, 2*np.pi), max_nfev=400)
        if np.linalg.norm(residual(solution.x)) > 0.002:
            raise RuntimeError(f"Pregrasp pose unreachable: {residual(solution.x)}")
        return (solution.x + np.pi) % (2*np.pi) - np.pi
