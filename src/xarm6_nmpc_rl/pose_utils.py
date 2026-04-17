"""Pose utilities shared by NMPC and RL modules."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml


@dataclass(frozen=True)
class TargetPose:
    """Desired terminal orientation."""

    rotation_matrix: np.ndarray
    quaternion_xyzw: np.ndarray


def _matrix_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to quaternion [x, y, z, w]."""
    m = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n <= 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return q / n


def so3_angle_error(R_des: np.ndarray, R_cur: np.ndarray) -> float:
    """Geodesic angular distance between two rotations (radians)."""
    Rd = np.asarray(R_des, dtype=np.float64).reshape(3, 3)
    Rc = np.asarray(R_cur, dtype=np.float64).reshape(3, 3)
    Rerr = Rd.T @ Rc
    c = float((np.trace(Rerr) - 1.0) * 0.5)
    c = float(np.clip(c, -1.0, 1.0))
    return float(np.arccos(c))


def load_target_pose_config(path: str | Path) -> TargetPose:
    """Load target orientation from YAML config."""
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Target pose config not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        data: Dict[str, Any] = yaml.safe_load(f)
    if "target_orientation" not in data:
        raise KeyError("Missing key: target_orientation")
    ori = data["target_orientation"]
    R = np.asarray(ori["rotation_matrix"], dtype=np.float64).reshape(3, 3)
    q = ori.get("quaternion_xyzw", None)
    if q is None:
        q_arr = _matrix_to_quat_xyzw(R)
    else:
        q_arr = np.asarray(q, dtype=np.float64).reshape(4)
        qn = float(np.linalg.norm(q_arr))
        if qn <= 1e-12:
            q_arr = _matrix_to_quat_xyzw(R)
        else:
            q_arr = q_arr / qn
    return TargetPose(rotation_matrix=R, quaternion_xyzw=q_arr)

