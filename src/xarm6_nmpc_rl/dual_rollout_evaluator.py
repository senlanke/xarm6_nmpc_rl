"""Dual-arm rollout evaluator for NMPC parameter tuning with RL.

Code is adapted from:
- improved_rrt_robot/tests/test_dual_robot_rrt_mpc_tracking.py
- improved_rrt_robot/tests/test_dual_robot_rrt_planner.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple
import sys

import mujoco
import numpy as np

from .nmpc_core import JointTrackingNmpc, NmpcWeights
from .pose_utils import so3_angle_error, TargetPose


KE_ROOT = Path(__file__).resolve().parents[3]
IMPROVED_RRT_ROOT = KE_ROOT / "improved_rrt_robot"
IMPROVED_TESTS_DIR = IMPROVED_RRT_ROOT / "tests"

if str(IMPROVED_RRT_ROOT) not in sys.path:
    sys.path.insert(0, str(IMPROVED_RRT_ROOT))
if str(IMPROVED_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(IMPROVED_TESTS_DIR))

import test_dual_robot_rrt_planner as dual_rrt  # noqa: E402
from src.motion_planning.trajectory_planning.path_planning.robot_collision_cpp import (  # noqa: E402
    xarm6_capsules_payloads_single,
)

from .native_accel import load_native_module


@dataclass
class RolloutConfig:
    sim_time: float = 8.0
    mpc_dt: float = 0.04
    mpc_horizon: int = 8
    mpc_ref_s_dot: float = 0.16
    mpc_max_iter: int = 20
    mpc_ftol: float = 5e-4
    mpc_max_joint_vel: float = 1.2
    scene_xml: Path = IMPROVED_RRT_ROOT / "assets" / "ufactory_xarm6" / "scene_dual_xarm6.xml"
    ignore_link_pairs: Tuple[Tuple[int, int], ...] = ((0, 0),)


def _find_progress_along_path(blend_planner, q_now: np.ndarray, s_prev: float) -> float:
    left = max(0.0, float(s_prev) - 0.12)
    right = min(1.0, float(s_prev) + 0.12)
    grid = np.linspace(left, right, 33, dtype=np.float64)
    best_s = float(s_prev)
    best_cost = float("inf")
    for s in grid:
        q_ref = np.asarray(blend_planner.interpolate(float(s)), dtype=np.float64).reshape(-1)
        c = float(np.linalg.norm(q_ref - q_now))
        if c < best_cost:
            best_cost = c
            best_s = float(s)
    return max(float(s_prev), best_s)


def _plan_dual():
    dual_runtime = None
    if dual_rrt.PLANNER_MODE == "dual_seq_seg5_gmm":
        if dual_rrt.USE_CPP_DUAL_SEQ_SEG5_GMM:
            try:
                planner_l, planner_r, dual_runtime = dual_rrt._plan_dual_seq_seg5_gmm(pool=None, monitor=None)
            except ImportError:
                planner_l = dual_rrt._plan_single_arm(
                    "left", dual_rrt.rrt_parameter_l, dual_rrt.CPP_SEED_LEFT, None, monitor=None
                )
                planner_r = dual_rrt._plan_single_arm(
                    "right", dual_rrt.rrt_parameter_r, dual_rrt.CPP_SEED_RIGHT, None, monitor=None
                )
        else:
            planner_l = dual_rrt._plan_single_arm(
                "left", dual_rrt.rrt_parameter_l, dual_rrt.CPP_SEED_LEFT, None, monitor=None
            )
            planner_r = dual_rrt._plan_single_arm(
                "right", dual_rrt.rrt_parameter_r, dual_rrt.CPP_SEED_RIGHT, None, monitor=None
            )
    else:
        planner_l = dual_rrt._plan_single_arm(
            "left", dual_rrt.rrt_parameter_l, dual_rrt.CPP_SEED_LEFT, None, monitor=None
        )
        planner_r = dual_rrt._plan_single_arm(
            "right", dual_rrt.rrt_parameter_r, dual_rrt.CPP_SEED_RIGHT, None, monitor=None
        )
    return planner_l, planner_r, dual_runtime


def _xarm6_payloads_single(
    q: np.ndarray, base_pos: np.ndarray, base_rot: np.ndarray
) -> Sequence[Tuple[Tuple[float, float, float], Tuple[float, ...], float, float]]:
    payloads = xarm6_capsules_payloads_single(
        np.asarray(q, dtype=np.float64).reshape(6).tolist(),
        base_pos=np.asarray(base_pos, dtype=np.float64).reshape(3).tolist(),
        base_rot=np.asarray(base_rot, dtype=np.float64).reshape(9).tolist(),
    )
    if payloads is None:
        raise RuntimeError("xarm6_capsules_payloads_single unavailable; build robot_collision_cpp native module first")
    return payloads


class DualRobotRolloutEvaluator:
    """Run one dual-arm closed-loop rollout and return metrics for RL reward shaping."""

    def __init__(self, config: Optional[RolloutConfig] = None, target_pose: Optional[TargetPose] = None):
        self.cfg = config if config is not None else RolloutConfig()
        self.target_pose = target_pose
        self._native = load_native_module()
        self._blend_l = None
        self._blend_r = None
        self._q_goal_l = None
        self._q_goal_r = None
        self._base_pos_l = np.asarray(dual_rrt.BASE_LEFT.t, dtype=np.float64).reshape(3)
        self._base_pos_r = np.asarray(dual_rrt.BASE_RIGHT.t, dtype=np.float64).reshape(3)
        self._base_rot_l = np.asarray(dual_rrt.BASE_LEFT.R, dtype=np.float64).reshape(9)
        self._base_rot_r = np.asarray(dual_rrt.BASE_RIGHT.R, dtype=np.float64).reshape(9)

    def _capsule_distance_payloads(
        self,
        robot1_capsules_payloads: Sequence[Tuple[Tuple[float, float, float], Tuple[float, ...], float, float]],
        robot2_capsules_payloads: Sequence[Tuple[Tuple[float, float, float], Tuple[float, ...], float, float]],
    ) -> float:
        if self._native is None or not hasattr(self._native, "min_capsule_distance_payloads"):
            raise RuntimeError(
                "xarm6_nmpc_rl_cpp_core.min_capsule_distance_payloads unavailable. "
                "Build xarm6_nmpc_rl native module first."
            )
        return float(
            self._native.min_capsule_distance_payloads(
                robot2_capsules_payloads, robot1_capsules_payloads, list(self.cfg.ignore_link_pairs)
            )
        )

    def _ensure_plan(self) -> None:
        if self._blend_l is not None and self._blend_r is not None:
            return
        planner_l, planner_r, _ = _plan_dual()
        if planner_l is None or planner_r is None or (not planner_l.success) or (not planner_r.success):
            raise RuntimeError("Dual RRT planning failed; cannot run rollout evaluator")
        self._blend_l = dual_rrt._make_blend_planner(planner_l)
        self._blend_r = dual_rrt._make_blend_planner(planner_r)
        self._q_goal_l = np.asarray(self._blend_l.interpolate(1.0), dtype=np.float64).reshape(6)
        self._q_goal_r = np.asarray(self._blend_r.interpolate(1.0), dtype=np.float64).reshape(6)

    def _terminal_orientation_error_robot2(self, q_r: np.ndarray) -> float:
        if self.target_pose is None:
            return 0.0
        dual_rrt.robot_r.set_joint(np.asarray(q_r, dtype=np.float64).reshape(6).tolist())
        R_cur = np.asarray(dual_rrt.robot_r.get_cartesian().R, dtype=np.float64).reshape(3, 3)
        return so3_angle_error(self.target_pose.rotation_matrix, R_cur)

    def evaluate(self, tuned_params: Dict[str, float]) -> Dict[str, float]:
        self._ensure_plan()

        horizon = int(round(float(tuned_params.get("horizon", self.cfg.mpc_horizon))))
        horizon = int(np.clip(horizon, 3, 24))
        ref_s_dot = float(tuned_params.get("ref_s_dot", self.cfg.mpc_ref_s_dot))
        ref_s_dot = float(np.clip(ref_s_dot, 0.02, 0.4))
        w_track = float(tuned_params.get("w_track", 8.0e2))
        w_dctrl = float(tuned_params.get("w_dctrl", 8.0e-2))
        w_obstacle = float(tuned_params.get("w_obstacle", 2.0e4))
        obstacle_clearance = float(tuned_params.get("obstacle_clearance", 0.06))

        model = mujoco.MjModel.from_xml_path(str(self.cfg.scene_xml))
        data = mujoco.MjData(model)
        if model.nkey > 0:
            mujoco.mj_resetDataKeyframe(model, data, 0)
        model.opt.timestep = 0.002
        if model.nq < 12 or model.nv < 12 or model.nu < 12:
            raise RuntimeError(
                f"Expected dual xArm6 velocity-actuated model with nq/nv/nu>=12, got nq={model.nq}, nv={model.nv}, nu={model.nu}"
            )

        q_start_l = np.asarray(self._blend_l.interpolate(0.0), dtype=np.float64).reshape(6)
        q_start_r = np.asarray(self._blend_r.interpolate(0.0), dtype=np.float64).reshape(6)
        data.qpos[:6] = q_start_l
        data.qpos[6:12] = q_start_r
        data.qvel[:12] = 0.0
        data.ctrl[:12] = 0.0
        mujoco.mj_forward(model, data)

        q_min = np.asarray(model.jnt_range[:12, 0], dtype=np.float64)
        q_max = np.asarray(model.jnt_range[:12, 1], dtype=np.float64)
        q_min_l = q_min[:6]
        q_max_l = q_max[:6]
        q_min_r = q_min[6:12]
        q_max_r = q_max[6:12]
        v_limit = np.full(6, float(self.cfg.mpc_max_joint_vel), dtype=np.float64)

        base_weights = NmpcWeights(
            w_track=8.0e2,
            w_terminal=2.0e3,
            w_ctrl=1.0e-2,
            w_dctrl=8.0e-2,
            w_dctrl_prev=1.6e-1,
            w_joint_limit=1.0e5,
            w_obstacle=0.0,
            w_orientation_terminal=0.0,
            obstacle_clearance=0.06,
        )
        tuned_weights = NmpcWeights(
            w_track=w_track,
            w_terminal=2.0e3,
            w_ctrl=1.0e-2,
            w_dctrl=w_dctrl,
            w_dctrl_prev=1.6e-1,
            w_joint_limit=1.0e5,
            w_obstacle=w_obstacle,
            w_orientation_terminal=float(tuned_params.get("w_orientation_terminal", 0.0)),
            obstacle_clearance=obstacle_clearance,
        )

        controller_l = JointTrackingNmpc(
            horizon=horizon,
            dt=self.cfg.mpc_dt,
            q_min=q_min_l,
            q_max=q_max_l,
            v_limit=v_limit,
            ftol=self.cfg.mpc_ftol,
            max_iter=self.cfg.mpc_max_iter,
            weights=base_weights,
        )
        controller_r = JointTrackingNmpc(
            horizon=horizon,
            dt=self.cfg.mpc_dt,
            q_min=q_min_r,
            q_max=q_max_r,
            v_limit=v_limit,
            ftol=self.cfg.mpc_ftol,
            max_iter=self.cfg.mpc_max_iter,
            weights=tuned_weights,
            terminal_orientation_error_fn=self._terminal_orientation_error_robot2,
        )

        s_l = 0.0
        s_r = 0.0
        mpc_update_steps = max(1, int(round(self.cfg.mpc_dt / model.opt.timestep)))
        v_cmd_l = np.zeros(6, dtype=np.float64)
        v_cmd_r = np.zeros(6, dtype=np.float64)
        v_cmd_prev_l = np.zeros(6, dtype=np.float64)
        v_cmd_prev_r = np.zeros(6, dtype=np.float64)
        step_count = 0
        solve_count_l = 0
        solve_count_r = 0
        solve_time_sum_l = 0.0
        solve_time_sum_r = 0.0
        min_capsule_dist = float("inf")
        collision_steps = 0

        while data.time < float(self.cfg.sim_time):
            q_now_l = np.asarray(data.qpos[:6], dtype=np.float64)
            q_now_r = np.asarray(data.qpos[6:12], dtype=np.float64)

            if step_count % mpc_update_steps == 0:
                s_l = _find_progress_along_path(self._blend_l, q_now_l, s_l)
                s_r = _find_progress_along_path(self._blend_r, q_now_r, s_r)

                s_refs_l = np.clip(
                    s_l + ref_s_dot * self.cfg.mpc_dt * np.arange(1, horizon + 1, dtype=np.float64),
                    0.0,
                    1.0,
                )
                s_refs_r = np.clip(
                    s_r + ref_s_dot * self.cfg.mpc_dt * np.arange(1, horizon + 1, dtype=np.float64),
                    0.0,
                    1.0,
                )
                q_refs_l = np.asarray(
                    [np.asarray(self._blend_l.interpolate(float(s)), dtype=np.float64).reshape(6) for s in s_refs_l],
                    dtype=np.float64,
                )
                q_refs_r = np.asarray(
                    [np.asarray(self._blend_r.interpolate(float(s)), dtype=np.float64).reshape(6) for s in s_refs_r],
                    dtype=np.float64,
                )

                # Freeze robot1 capsules (payloads) at current state for robot2's predicted horizon.
                fixed_capsules_l_payload = _xarm6_payloads_single(
                    q_now_l, base_pos=self._base_pos_l, base_rot=self._base_rot_l
                )

                def _obs_dist_fn(q_r_pred: np.ndarray, _stage: int) -> float:
                    caps_r_payload = _xarm6_payloads_single(
                        np.asarray(q_r_pred, dtype=np.float64).reshape(6),
                        base_pos=self._base_pos_r,
                        base_rot=self._base_rot_r,
                    )
                    return self._capsule_distance_payloads(fixed_capsules_l_payload, caps_r_payload)

                controller_r.obstacle_distance_fn = _obs_dist_fn

                result_l = controller_l.solve(q_now_l, q_refs_l, u_prev=v_cmd_prev_l)
                result_r = controller_r.solve(q_now_r, q_refs_r, u_prev=v_cmd_prev_r)
                v_cmd_l = np.clip(result_l["u0"], -v_limit, v_limit)
                v_cmd_r = np.clip(result_r["u0"], -v_limit, v_limit)
                v_cmd_prev_l = v_cmd_l.copy()
                v_cmd_prev_r = v_cmd_r.copy()
                solve_count_l += 1
                solve_count_r += 1
                solve_time_sum_l += float(result_l["solve_time"])
                solve_time_sum_r += float(result_r["solve_time"])

            data.ctrl[:6] = v_cmd_l
            data.ctrl[6:12] = v_cmd_r
            mujoco.mj_step(model, data)

            q_live_l = np.asarray(data.qpos[:6], dtype=np.float64)
            q_live_r = np.asarray(data.qpos[6:12], dtype=np.float64)
            caps_l_payload = _xarm6_payloads_single(
                q_live_l, base_pos=self._base_pos_l, base_rot=self._base_rot_l
            )
            caps_r_payload = _xarm6_payloads_single(
                q_live_r, base_pos=self._base_pos_r, base_rot=self._base_rot_r
            )
            dist_now = self._capsule_distance_payloads(caps_l_payload, caps_r_payload)
            min_capsule_dist = min(min_capsule_dist, float(dist_now))
            if dist_now <= 0.0:
                collision_steps += 1

            q_err_l = float(np.linalg.norm(q_live_l - self._q_goal_l))
            q_err_r = float(np.linalg.norm(q_live_r - self._q_goal_r))
            if s_l >= 0.999 and s_r >= 0.999 and q_err_l <= 0.03 and q_err_r <= 0.03:
                break
            step_count += 1

        q_final_l = np.asarray(data.qpos[:6], dtype=np.float64)
        q_final_r = np.asarray(data.qpos[6:12], dtype=np.float64)
        q_goal_err_l = float(np.linalg.norm(q_final_l - self._q_goal_l))
        q_goal_err_r = float(np.linalg.norm(q_final_r - self._q_goal_r))
        mean_solve_l = (solve_time_sum_l / solve_count_l) if solve_count_l > 0 else 0.0
        mean_solve_r = (solve_time_sum_r / solve_count_r) if solve_count_r > 0 else 0.0
        final_ori_err = self._terminal_orientation_error_robot2(q_final_r)

        return {
            "steps": float(step_count),
            "solves_left": float(solve_count_l),
            "solves_right": float(solve_count_r),
            "mean_solve_left_s": float(mean_solve_l),
            "mean_solve_right_s": float(mean_solve_r),
            "final_q_goal_err_left": float(q_goal_err_l),
            "final_q_goal_err_right": float(q_goal_err_r),
            "min_capsule_distance_m": float(min_capsule_dist),
            "collision_steps": float(collision_steps),
            "final_orientation_error_rad": float(final_ori_err),
        }
