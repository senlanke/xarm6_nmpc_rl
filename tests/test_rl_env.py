import numpy as np
import pytest

pytest.importorskip("gymnasium")

from xarm6_nmpc_rl.param_space import NmpcRlActionMapper, default_parameter_specs
from xarm6_nmpc_rl.rl_env import NmpcParameterTuningEnv


class _FakeEvaluator:
    def evaluate(self, tuned_params):
        _ = tuned_params
        return {
            "final_q_goal_err_right": 0.03,
            "final_orientation_error_rad": 0.1,
            "min_capsule_distance_m": 0.08,
            "mean_solve_right_s": 0.02,
            "collision_steps": 0.0,
            "steps": 100.0,
            "solves_right": 20.0,
            "final_q_goal_err_left": 0.02,
        }


def test_env_one_step_episode():
    env = NmpcParameterTuningEnv(
        evaluator=_FakeEvaluator(),
        mapper=NmpcRlActionMapper(default_parameter_specs()),
    )
    obs, info = env.reset()
    assert obs.shape == (8,)
    assert isinstance(info, dict)
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    next_obs, reward, terminated, truncated, step_info = env.step(action)
    assert next_obs.shape == (8,)
    assert np.isfinite(reward)
    assert terminated is True
    assert truncated is False
    assert "params" in step_info
    assert "metrics" in step_info
    assert "reward_components" in step_info
