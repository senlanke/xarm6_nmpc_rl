"""Single-arm rollout evaluator for NMPC+RL parameter tuning.

Goal:
- Track planned joint trajectory
- Enforce terminal orientation more strictly near goal
- No obstacle-avoidance term in NMPC cost
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple
import sys

import mujoco
import numpy as np

from .nmpc_core import JointTrackingNmpc, NmpcWeights
from .pose_utils import so3_angle_error, TargetPose


KE_ROOT = Path(__file__).resolve().parents[3]
IMPROVED_RRT_ROOT = KE_ROOT / "improved_rrt_robot"
if str(IMPROVED_RRT_ROOT) not in sys.path:
    sys.path.insert(0, str(IMPROVED_RRT_ROOT))

from src.motion_planning import BlendPlanner, RRTMap, RRTPlanner, RobotRRTParameter  # noqa: E402
from src.motion_planning.trajectory_planning.path_planning.rrt_cpp import CppRRTPlanner  # noqa: E402
from src.robot import XArm6Robot  # noqa: E402


def _build_blend_planner(rrt_planner) -> BlendPlanner:
    path_parameters = rrt_planner.get_path_parameters()
    radii = [0.0 for _ in range(max(0, len(path_parameters) - 1))]
    return BlendPlanner(path_parameters, radii)


def _plan_with_rrt(
    rrt_map: RRTMap,
    rrt_parameter: RobotRRTParameter,
    use_cpp_rrt: bool,
    cpp_rrt_seed: Optional[int],
    cpp_rrt_max_attempts: int,
):
    if not use_cpp_rrt:
        return RRTPlanner(rrt_map, rrt_parameter, pool=None)
    attempt_count = 1 if cpp_rrt_seed is not None else int(max(1, cpp_rrt_max_attempts))
    planner = None
    for _ in range(attempt_count):
        seed = int(cpp_rrt_seed) if cpp_rrt_seed is not None else int(np.random.randint(0, 2**31 - 1))
        try:
            planner = CppRRTPlanner(rrt_map, rrt_parameter, pool=None, seed=seed)
        except ImportError:
            return RRTPlanner(rrt_map, rrt_parameter, pool=None)
        if planner.success:
            return planner
    return planner


def _find_progress_along_path(blend_planner: BlendPlanner, q_now: np.ndarray, s_prev: float) -> float:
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


@dataclass
class SingleRolloutConfig:
    sim_time: float = 8.0
    mpc_dt: float = 0.04
    mpc_horizon: int = 8
    mpc_ref_s_dot: float = 0.18
    mpc_max_iter: int = 20
    mpc_ftol: float = 5e-4
    mpc_max_joint_vel: float = 1.2
    orientation_min_scale: float = 0.2
    orientation_ramp_power: float = 2.0
    use_cpp_rrt: bool = True
    cpp_rrt_seed: Optional[int] = None
    cpp_rrt_max_attempts: int = 10
    scene_xml: Path = IMPROVED_RRT_ROOT / "assets" / "ufactory_xarm6" / "xarm6_nohand.xml"
    rrt_start: Tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    rrt_goal: Tuple[float, float, float, float, float, float] = (0.0, -0.4, -1.4, 0.0, 0.9, 0.0)
    rrt_area: Tuple[Tuple[float, float], ...] = (
        (-6.28319, 6.28319),
        (-2.059, 2.0944),
        (-3.927, 0.19198),
        (-6.28319, 6.28319),
        (-1.69297, 3.14159),
        (-6.28319, 6.28319),
    )


class SingleRobotRolloutEvaluator:
    """Single-arm rollout evaluator used by RL for one-step episodic tuning."""

    def __init__(self, config: Optional[SingleRolloutConfig] = None, target_pose: Optional[TargetPose] = None):
        self.cfg = config if config is not None else SingleRolloutConfig()
        self.target_pose = target_pose
        self.robot = XArm6Robot()
        self._blend = None
        self._q_goal = None

    def _terminal_orientation_error(self, q: np.ndarray) -> float:
        if self.target_pose is None:
            return 0.0
        self.robot.set_joint(np.asarray(q, dtype=np.float64).reshape(6).tolist())
        R_cur = np.asarray(self.robot.get_cartesian().R, dtype=np.float64).reshape(3, 3)
        return so3_angle_error(self.target_pose.rotation_matrix, R_cur)

    def _ensure_plan(self) -> None:
        if self._blend is not None and self._q_goal is not None:
            return
        rrt_map = RRTMap(area=list(self.cfg.rrt_area), obstacles=[])
        rrt_parameter = RobotRRTParameter(
            start=list(self.cfg.rrt_start),
            goal=list(self.cfg.rrt_goal),
            robot=self.robot,
            expand_dis=np.pi / 12,
            max_iter=500,
            radius=5.0,
        )
        planner = _plan_with_rrt(
            rrt_map,
            rrt_parameter,
            use_cpp_rrt=bool(self.cfg.use_cpp_rrt),
            cpp_rrt_seed=self.cfg.cpp_rrt_seed,
            cpp_rrt_max_attempts=int(self.cfg.cpp_rrt_max_attempts),
        )
        if planner is None or not planner.success:
            raise RuntimeError("Single-arm RRT planning failed; cannot run rollout evaluator")
        self._blend = _build_blend_planner(planner)
        self._q_goal = np.asarray(self._blend.interpolate(1.0), dtype=np.float64).reshape(6)

    def evaluate(self, tuned_params: Dict[str, float]) -> Dict[str, float]:
        self._ensure_plan()
        horizon = int(round(float(tuned_params.get("horizon", self.cfg.mpc_horizon))))
        horizon = int(np.clip(horizon, 3, 24))
        ref_s_dot = float(tuned_params.get("ref_s_dot", self.cfg.mpc_ref_s_dot))
        ref_s_dot = float(np.clip(ref_s_dot, 0.02, 0.4))
        w_track = float(tuned_params.get("w_track", 8.0e2))
        w_dctrl = float(tuned_params.get("w_dctrl", 8.0e-2))
        w_ori_base = float(tuned_params.get("w_orientation_terminal", 0.0))

        model = mujoco.MjModel.from_xml_path(str(self.cfg.scene_xml))
        data = mujoco.MjData(model)
        if model.nkey > 0:
            mujoco.mj_resetDataKeyframe(model, data, 0)
        model.opt.timestep = 0.002
        if model.nu != model.nv:
            raise RuntimeError(f"Expected velocity actuators (nu==nv). got nu={model.nu}, nv={model.nv}")

        q_start = np.asarray(self._blend.interpolate(0.0), dtype=np.float64).reshape(model.nq)
        data.qpos[: model.nq] = q_start
        data.qvel[: model.nv] = 0.0
        data.ctrl[: model.nu] = 0.0
        mujoco.mj_forward(model, data)

        q_min = np.asarray(model.jnt_range[: model.nv, 0], dtype=np.float64)
        q_max = np.asarray(model.jnt_range[: model.nv, 1], dtype=np.float64)
        v_limit = np.full(model.nv, float(self.cfg.mpc_max_joint_vel), dtype=np.float64)
        controller = JointTrackingNmpc(
            horizon=horizon,
            dt=self.cfg.mpc_dt,
            q_min=q_min,
            q_max=q_max,
            v_limit=v_limit,
            ftol=self.cfg.mpc_ftol,
            max_iter=self.cfg.mpc_max_iter,
            weights=NmpcWeights(
                w_track=w_track,
                w_terminal=2.0e3,
                w_ctrl=1.0e-2,
                w_dctrl=w_dctrl,
                w_dctrl_prev=1.6e-1,
                w_joint_limit=1.0e5,
                w_obstacle=0.0,
                w_orientation_terminal=w_ori_base,
                obstacle_clearance=0.0,
            ),
            terminal_orientation_error_fn=self._terminal_orientation_error,
        )

        s_now = 0.0
        v_cmd = np.zeros(model.nv, dtype=np.float64)
        v_cmd_prev = np.zeros(model.nv, dtype=np.float64)
        step_count = 0
        solve_count = 0
        solve_time_sum = 0.0
        orientation_weight_last = float(w_ori_base)
        mpc_update_steps = max(1, int(round(self.cfg.mpc_dt / model.opt.timestep)))

        min_scale = float(np.clip(self.cfg.orientation_min_scale, 0.0, 1.0))
        ramp_power = float(max(1.0, self.cfg.orientation_ramp_power))

        while data.time < float(self.cfg.sim_time):
            q_now = np.asarray(data.qpos[: model.nq], dtype=np.float64)
            if step_count % mpc_update_steps == 0:
                s_now = _find_progress_along_path(self._blend, q_now, s_now)
                s_refs = np.clip(
                    s_now + ref_s_dot * self.cfg.mpc_dt * np.arange(1, horizon + 1, dtype=np.float64),
                    0.0,
                    1.0,
                )
                q_refs = np.asarray(
                    [np.asarray(self._blend.interpolate(float(s)), dtype=np.float64).reshape(model.nq) for s in s_refs],
                    dtype=np.float64,
                )
                s_terminal = float(s_refs[-1]) if s_refs.size > 0 else float(s_now)
                ori_scale = min_scale + (1.0 - min_scale) * (s_terminal**ramp_power)
                orientation_weight_last = float(w_ori_base * ori_scale)
                controller.weights.w_orientation_terminal = orientation_weight_last

                result = controller.solve(q_now, q_refs, u_prev=v_cmd_prev)
                v_cmd = np.clip(result["u0"], -v_limit, v_limit)
                v_cmd_prev = v_cmd.copy()
                solve_count += 1
                solve_time_sum += float(result["solve_time"])

            data.ctrl[: model.nu] = v_cmd
            mujoco.mj_step(model, data)

            q_live = np.asarray(data.qpos[: model.nq], dtype=np.float64)
            q_err = float(np.linalg.norm(q_live - self._q_goal))
            ori_err = float(self._terminal_orientation_error(q_live))
            if s_now >= 0.999 and q_err <= 0.03 and ori_err <= 0.12:
                break
            step_count += 1

        q_final = np.asarray(data.qpos[: model.nq], dtype=np.float64)
        q_goal_err = float(np.linalg.norm(q_final - self._q_goal))
        final_ori_err = float(self._terminal_orientation_error(q_final))
        mean_solve = (solve_time_sum / solve_count) if solve_count > 0 else 0.0
        return {
            "steps": float(step_count),
            "solves": float(solve_count),
            "mean_solve_s": float(mean_solve),
            "final_q_goal_err": float(q_goal_err),
            "final_orientation_error_rad": float(final_ori_err),
            "final_progress": float(np.clip(s_now, 0.0, 1.0)),
            "orientation_weight_last": float(orientation_weight_last),
        }
