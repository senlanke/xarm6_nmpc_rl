#!/usr/bin/env python3
"""Simple dependency-light baseline tuner (no gym/sb3 required)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import time

import numpy as np
from tensorboard.compat.proto import event_pb2, summary_pb2
from tensorboard.summary.writer.event_file_writer import EventFileWriter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from xarm6_nmpc_rl.dual_rollout_evaluator import DualRobotRolloutEvaluator, RolloutConfig  # noqa: E402
from xarm6_nmpc_rl.param_space import NmpcRlActionMapper, default_parameter_specs  # noqa: E402
from xarm6_nmpc_rl.pose_utils import load_target_pose_config  # noqa: E402


def _score(metrics: dict, desired_clearance_m: float = 0.06):
    q_err = float(metrics.get("final_q_goal_err_right", 1.0))
    ori_err = float(metrics.get("final_orientation_error_rad", 1.0))
    min_clear = float(metrics.get("min_capsule_distance_m", 0.0))
    mean_solve = float(metrics.get("mean_solve_right_s", 1.0))
    collisions = float(metrics.get("collision_steps", 0.0))
    clearance_deficit = max(0.0, desired_clearance_m - min_clear)
    penalties = {
        "penalty_q_goal_err": 25.0 * q_err,
        "penalty_orientation_err": 10.0 * ori_err,
        "penalty_clearance_deficit": 120.0 * clearance_deficit,
        "penalty_solve_time": 15.0 * mean_solve,
        "penalty_collision": 400.0 * collisions,
    }
    score = -sum(float(v) for v in penalties.values())
    return float(score), penalties


def _tb_add_scalar(writer: EventFileWriter, tag: str, value: float, step: int):
    summary = summary_pb2.Summary(
        value=[summary_pb2.Summary.Value(tag=str(tag), simple_value=float(value))]
    )
    ev = event_pb2.Event(wall_time=time.time(), step=int(step), summary=summary)
    writer.add_event(ev)
    writer.flush()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-time", type=float, default=3.0)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--target-pose-config",
        type=str,
        default=str(PROJECT_ROOT / "config" / "target_pose_from_xarm6_reach.yaml"),
    )
    parser.add_argument(
        "--tb-logdir",
        type=str,
        default=str(PROJECT_ROOT / "logs" / "tensorboard" / "random_search"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(int(args.seed))
    mapper = NmpcRlActionMapper(default_parameter_specs())
    target_pose = load_target_pose_config(args.target_pose_config)
    evaluator = DualRobotRolloutEvaluator(
        config=RolloutConfig(sim_time=float(args.sim_time)),
        target_pose=target_pose,
    )
    run_stamp = time.strftime("%Y%m%d_%H%M%S")
    tb_dir = Path(args.tb_logdir) / f"run_{run_stamp}"
    tb_dir.mkdir(parents=True, exist_ok=True)
    writer = EventFileWriter(str(tb_dir))
    csv_path = tb_dir / "trials.csv"
    csv_file = csv_path.open("w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(
        [
            "trial",
            "score",
            "q_err_right",
            "orientation_err",
            "min_capsule_distance_m",
            "mean_solve_right_s",
            "collision_steps",
            "penalty_q_goal_err",
            "penalty_orientation_err",
            "penalty_clearance_deficit",
            "penalty_solve_time",
            "penalty_collision",
        ]
    )
    print(f"[tensorboard] logdir: {tb_dir}", flush=True)

    best_score = -float("inf")
    best = None
    for i in range(int(args.trials)):
        action = rng.uniform(-1.0, 1.0, size=(mapper.dim,))
        params = mapper.action_to_params(action)
        metrics = evaluator.evaluate(params)
        score, penalties = _score(metrics)
        print(
            f"[trial {i + 1:03d}] score={score:.4f}, "
            f"qerr={metrics['final_q_goal_err_right']:.4f}, "
            f"dmin={metrics['min_capsule_distance_m']:.4f}, "
            f"solve={metrics['mean_solve_right_s']:.4f}, "
            f"pen_q={penalties['penalty_q_goal_err']:.3f}, "
            f"pen_ori={penalties['penalty_orientation_err']:.3f}, "
            f"pen_clear={penalties['penalty_clearance_deficit']:.3f}, "
            f"pen_solve={penalties['penalty_solve_time']:.3f}, "
            f"pen_col={penalties['penalty_collision']:.3f}",
            flush=True,
        )
        step = i + 1
        _tb_add_scalar(writer, "trial/score", float(score), step)
        _tb_add_scalar(writer, "metrics/final_q_goal_err_right", float(metrics["final_q_goal_err_right"]), step)
        _tb_add_scalar(writer, "metrics/final_orientation_error_rad", float(metrics["final_orientation_error_rad"]), step)
        _tb_add_scalar(writer, "metrics/min_capsule_distance_m", float(metrics["min_capsule_distance_m"]), step)
        _tb_add_scalar(writer, "metrics/mean_solve_right_s", float(metrics["mean_solve_right_s"]), step)
        _tb_add_scalar(writer, "metrics/collision_steps", float(metrics["collision_steps"]), step)
        _tb_add_scalar(writer, "reward/penalty_q_goal_err", float(penalties["penalty_q_goal_err"]), step)
        _tb_add_scalar(writer, "reward/penalty_orientation_err", float(penalties["penalty_orientation_err"]), step)
        _tb_add_scalar(writer, "reward/penalty_clearance_deficit", float(penalties["penalty_clearance_deficit"]), step)
        _tb_add_scalar(writer, "reward/penalty_solve_time", float(penalties["penalty_solve_time"]), step)
        _tb_add_scalar(writer, "reward/penalty_collision", float(penalties["penalty_collision"]), step)
        csv_writer.writerow(
            [
                step,
                float(score),
                float(metrics["final_q_goal_err_right"]),
                float(metrics["final_orientation_error_rad"]),
                float(metrics["min_capsule_distance_m"]),
                float(metrics["mean_solve_right_s"]),
                float(metrics["collision_steps"]),
                float(penalties["penalty_q_goal_err"]),
                float(penalties["penalty_orientation_err"]),
                float(penalties["penalty_clearance_deficit"]),
                float(penalties["penalty_solve_time"]),
                float(penalties["penalty_collision"]),
            ]
        )
        csv_file.flush()
        if score > best_score:
            best_score = score
            best = (params, metrics)

    _tb_add_scalar(writer, "best/score", float(best_score), 0)
    _tb_add_scalar(writer, "best/final_q_goal_err_right", float(best[1]["final_q_goal_err_right"]), 0)
    _tb_add_scalar(writer, "best/min_capsule_distance_m", float(best[1]["min_capsule_distance_m"]), 0)
    writer.close()
    csv_file.close()

    print("\n[best]")
    print(f"score={best_score:.4f}")
    print("params:")
    for k in sorted(best[0].keys()):
        print(f"  {k}: {best[0][k]}")
    print("metrics:")
    for k in sorted(best[1].keys()):
        print(f"  {k}: {best[1][k]}")
    print(f"[tensorboard] done. logdir={tb_dir}")
    print(f"[csv] done. file={csv_path}")


if __name__ == "__main__":
    main()
