import numpy as np
import pytest

pytest.importorskip("gymnasium")

from xarm6_nmpc_rl.param_space import NmpcRlActionMapper, single_arm_parameter_specs
from xarm6_nmpc_rl.single_rl_env import SingleArmNmpcTuningEnv


class _FakeSingleEvaluator:
    def evaluate(self, tuned_params):
        _ = tuned_params
        return {
            "final_q_goal_err": 0.03,
            "final_orientation_error_rad": 0.1,
            "mean_solve_s": 0.02,
            "steps": 120.0,
            "solves": 25.0,
            "final_progress": 0.9,
            "orientation_weight_last": 300.0,
        }


def test_single_env_one_step_episode():
    env = SingleArmNmpcTuningEnv(
        evaluator=_FakeSingleEvaluator(),
        mapper=NmpcRlActionMapper(single_arm_parameter_specs()),
    )
    obs, info = env.reset()
    assert obs.shape == (6,)
    assert isinstance(info, dict)
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    next_obs, reward, terminated, truncated, step_info = env.step(action)
    assert next_obs.shape == (6,)
    assert np.isfinite(reward)
    assert terminated is True
    assert truncated is False
    assert "params" in step_info
    assert "metrics" in step_info
    assert "reward_components" in step_info
