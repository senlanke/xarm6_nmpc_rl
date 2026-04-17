"""Reward design utilities for NMPC+RL tuning.

This module keeps reward formulas independent from gym so the same
definition is shared by PPO env and random-search baselines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class SingleRewardWeights:
    """Weights and thresholds for single-arm tuning reward."""

    q_goal_err: float = 30.0
    solve_time_penalty: float = 12.0
    progress_bonus: float = 30.0
    orientation_penalty_far: float = 6.0
    orientation_penalty_near: float = 40.0
    orientation_bonus_near: float = 25.0
    orientation_bonus_threshold_rad: float = 0.10
    near_goal_q_band: float = 0.20
    near_goal_power: float = 2.0
    success_bonus: float = 80.0
    success_q_thresh: float = 0.04
    success_ori_thresh: float = 0.16


def _near_goal_factor_from_qerr(q_err: float, band: float, power: float) -> float:
    if band <= 1e-12:
        return 1.0
    ratio = float(np.clip(1.0 - (q_err / band), 0.0, 1.0))
    return float(ratio**max(1.0, power))


def compute_single_arm_reward(
    metrics: Dict[str, float],
    weights: SingleRewardWeights,
) -> Tuple[float, Dict[str, float]]:
    """Compute single-arm rollout reward and detailed components.

    Design intent:
    - Position, solve-time: global shaping
    - Orientation: progressively stricter as q-goal error becomes small
    - Progress and success: sparse+shaped positive incentives
    """

    rw = weights
    q_err = float(metrics.get("final_q_goal_err", 1.0))
    ori_err = float(metrics.get("final_orientation_error_rad", 1.0))
    solve_t = float(metrics.get("mean_solve_s", 1.0))
    progress = float(metrics.get("final_progress", 0.0))

    near_factor = _near_goal_factor_from_qerr(
        q_err,
        band=float(rw.near_goal_q_band),
        power=float(rw.near_goal_power),
    )
    ori_weight_eff = float(
        rw.orientation_penalty_far
        + (rw.orientation_penalty_near - rw.orientation_penalty_far) * near_factor
    )
    ori_thresh = float(max(1e-6, rw.orientation_bonus_threshold_rad))
    ori_good_margin = float(np.clip((ori_thresh - ori_err) / ori_thresh, 0.0, 1.0))

    components = {
        "near_goal_factor": float(near_factor),
        "orientation_penalty_weight_eff": float(ori_weight_eff),
        "penalty_q_goal_err": float(rw.q_goal_err * q_err),
        # Match xarm6_mpc cost style: squared error for sharp large-error suppression.
        "penalty_orientation_err": float(ori_weight_eff * (ori_err**2)),
        "penalty_solve_time": float(rw.solve_time_penalty * solve_t),
        "bonus_progress": float(rw.progress_bonus * progress),
        # Reward good orientation mainly when already close to goal.
        "bonus_orientation_near": float(rw.orientation_bonus_near * near_factor * ori_good_margin),
        "bonus_success": 0.0,
    }

    reward = -(
        components["penalty_q_goal_err"]
        + components["penalty_orientation_err"]
        + components["penalty_solve_time"]
    ) + components["bonus_progress"] + components["bonus_orientation_near"]

    if q_err <= float(rw.success_q_thresh) and ori_err <= float(rw.success_ori_thresh):
        components["bonus_success"] = float(rw.success_bonus)
        reward += components["bonus_success"]

    components["reward_total"] = float(reward)
    return float(reward), components
