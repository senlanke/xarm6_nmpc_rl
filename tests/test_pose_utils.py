from pathlib import Path

import numpy as np

from xarm6_nmpc_rl.pose_utils import load_target_pose_config, so3_angle_error


def test_load_target_pose_config():
    root = Path(__file__).resolve().parents[1]
    cfg = root / "config" / "target_pose_from_xarm6_reach.yaml"
    pose = load_target_pose_config(cfg)
    assert pose.rotation_matrix.shape == (3, 3)
    assert pose.quaternion_xyzw.shape == (4,)
    assert np.isfinite(pose.rotation_matrix).all()
    assert np.isfinite(pose.quaternion_xyzw).all()


def test_so3_angle_error_identity():
    I = np.eye(3, dtype=np.float64)
    err = so3_angle_error(I, I)
    assert abs(err) <= 1e-12

