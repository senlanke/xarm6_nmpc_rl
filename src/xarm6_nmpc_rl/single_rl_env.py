"""RL environment for single-arm NMPC parameter tuning."""

from __future__ import annotations

from typing import Dict, Optional, TYPE_CHECKING

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .param_space import NmpcRlActionMapper, single_arm_parameter_specs
from .reward_design import SingleRewardWeights, compute_single_arm_reward

if TYPE_CHECKING:
    from .single_rollout_evaluator import SingleRobotRolloutEvaluator


class SingleArmNmpcTuningEnv(gym.Env):
    """One-step episodic environment: one action => one single-arm rollout."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        evaluator: "SingleRobotRolloutEvaluator",
        mapper: Optional[NmpcRlActionMapper] = None,
        reward_weights: Optional[SingleRewardWeights] = None,
    ):
        super().__init__()
        self.evaluator = evaluator
        self.mapper = mapper if mapper is not None else NmpcRlActionMapper(single_arm_parameter_specs())
        self.reward_weights = reward_weights if reward_weights is not None else SingleRewardWeights()
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.mapper.dim,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32)
        self._last_obs = np.zeros(6, dtype=np.float32)
        self._last_metrics: Dict[str, float] = {}

    def _make_observation(self, metrics: Dict[str, float]) -> np.ndarray:
        return np.asarray(
            [
                metrics.get("final_q_goal_err", 0.0),
                metrics.get("final_orientation_error_rad", 0.0),
                metrics.get("mean_solve_s", 0.0),
                metrics.get("steps", 0.0),
                metrics.get("solves", 0.0),
                metrics.get("final_progress", 0.0),
            ],
            dtype=np.float32,
        )

    def _compute_reward(self, metrics: Dict[str, float]):
        return compute_single_arm_reward(metrics, self.reward_weights)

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
