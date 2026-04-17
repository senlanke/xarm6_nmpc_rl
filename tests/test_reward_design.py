from xarm6_nmpc_rl.reward_design import SingleRewardWeights, compute_single_arm_reward


def test_orientation_penalty_stricter_near_goal():
    w = SingleRewardWeights()
    metrics_far = {
        "final_q_goal_err": 0.25,
        "final_orientation_error_rad": 0.20,
        "mean_solve_s": 0.02,
        "final_progress": 0.5,
    }
    metrics_near = {
        "final_q_goal_err": 0.02,
        "final_orientation_error_rad": 0.20,
        "mean_solve_s": 0.02,
        "final_progress": 0.9,
    }
    _, c_far = compute_single_arm_reward(metrics_far, w)
    _, c_near = compute_single_arm_reward(metrics_near, w)
    assert c_near["orientation_penalty_weight_eff"] > c_far["orientation_penalty_weight_eff"]
    assert c_near["penalty_orientation_err"] > c_far["penalty_orientation_err"]


def test_orientation_bonus_only_when_good_and_near():
    w = SingleRewardWeights()
    metrics_good_near = {
        "final_q_goal_err": 0.02,
        "final_orientation_error_rad": 0.04,
        "mean_solve_s": 0.02,
        "final_progress": 0.95,
    }
    metrics_bad_near = {
        "final_q_goal_err": 0.02,
        "final_orientation_error_rad": 0.35,
        "mean_solve_s": 0.02,
        "final_progress": 0.95,
    }
    _, c_good = compute_single_arm_reward(metrics_good_near, w)
    _, c_bad = compute_single_arm_reward(metrics_bad_near, w)
    assert c_good["bonus_orientation_near"] > 0.0
    assert c_bad["bonus_orientation_near"] == 0.0
