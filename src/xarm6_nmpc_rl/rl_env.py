"""RL environment for tuning NMPC parameters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, TYPE_CHECKING

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .param_space import NmpcRlActionMapper, default_parameter_specs

if TYPE_CHECKING:
    from .dual_rollout_evaluator import DualRobotRolloutEvaluator


@dataclass
class RewardWeights:
    q_goal_err: float = 25.0
    orientation_err: float = 10.0
    collision_penalty: float = 400.0
    clearance_penalty: float = 120.0
    solve_time_penalty: float = 15.0


class NmpcParameterTuningEnv(gym.Env):
    """One-step episodic environment: one action => one rollout."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        evaluator: "DualRobotRolloutEvaluator",
        mapper: Optional[NmpcRlActionMapper] = None,
        reward_weights: Optional[RewardWeights] = None,
        desired_clearance_m: float = 0.06,
    ):
        super().__init__()
        self.evaluator = evaluator
        self.mapper = mapper if mapper is not None else NmpcRlActionMapper(default_parameter_specs())
        self.reward_weights = reward_weights if reward_weights is not None else RewardWeights()
        self.desired_clearance_m = float(desired_clearance_m)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.mapper.dim,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(8,), dtype=np.float32)
        self._last_obs = np.zeros(8, dtype=np.float32)
        self._last_metrics: Dict[str, float] = {}

    def _make_observation(self, metrics: Dict[str, float]) -> np.ndarray:
        return np.asarray(
            [
                metrics.get("final_q_goal_err_right", 0.0),
                metrics.get("final_orientation_error_rad", 0.0),
                metrics.get("min_capsule_distance_m", 0.0),
                metrics.get("mean_solve_right_s", 0.0),
                metrics.get("collision_steps", 0.0),
                metrics.get("steps", 0.0),
                metrics.get("solves_right", 0.0),
                metrics.get("final_q_goal_err_left", 0.0),
            ],
            dtype=np.float32,
        )

    def _compute_reward(self, metrics: Dict[str, float]):
        rw = self.reward_weights
        q_err = float(metrics.get("final_q_goal_err_right", 1.0))
        ori_err = float(metrics.get("final_orientation_error_rad", 1.0))
        min_clear = float(metrics.get("min_capsule_distance_m", 0.0))
        mean_solve = float(metrics.get("mean_solve_right_s", 1.0))
        collisions = float(metrics.get("collision_steps", 0.0))
        clearance_deficit = max(0.0, self.desired_clearance_m - min_clear)
        components = {
            "penalty_q_goal_err": float(rw.q_goal_err * q_err),
            "penalty_orientation_err": float(rw.orientation_err * ori_err),
            "penalty_clearance_deficit": float(rw.clearance_penalty * clearance_deficit),
            "penalty_solve_time": float(rw.solve_time_penalty * mean_solve),
            "penalty_collision": float(rw.collision_penalty * collisions),
            "bonus_success": 0.0,
        }
        reward = -(
            components["penalty_q_goal_err"]
            + components["penalty_orientation_err"]
            + components["penalty_clearance_deficit"]
            + components["penalty_solve_time"]
            + components["penalty_collision"]
        )
        if collisions <= 0.0 and q_err <= 0.04 and ori_err <= 0.20:
            components["bonus_success"] = 80.0
            reward += components["bonus_success"]
        components["reward_total"] = float(reward)
        return float(reward), components

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self._last_obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        self._last_metrics = {}
        return self._last_obs.copy(), {}

    def step(self, action):
        params = self.mapper.action_to_params(np.asarray(action, dtype=np.float64).reshape(-1))
        metrics = self.evaluator.evaluate(params)
        reward, reward_components = self._compute_reward(metrics)
        self._last_obs = self._make_observation(metrics)
        self._last_metrics = dict(metrics)
        info = {"params": params, "metrics": metrics, "reward_components": reward_components}
        terminated = True
        truncated = False
        return self._last_obs.copy(), float(reward), terminated, truncated, info
