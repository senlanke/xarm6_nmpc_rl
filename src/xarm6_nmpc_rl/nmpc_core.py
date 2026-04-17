"""Joint-space velocity NMPC core, adapted from improved_rrt_robot test script."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional
import time

import numpy as np
from scipy.optimize import minimize
from .native_accel import load_native_module


@dataclass
class NmpcWeights:
    """Cost weights for joint-tracking NMPC."""

    w_track: float = 8.0e2
    w_terminal: float = 2.0e3
    w_ctrl: float = 1.0e-2
    w_dctrl: float = 8.0e-2
    w_dctrl_prev: float = 1.6e-1
    w_joint_limit: float = 1.0e5
    w_obstacle: float = 2.0e4
    w_orientation_terminal: float = 0.0
    obstacle_clearance: float = 0.06


class JointTrackingNmpc:
    """Velocity NMPC with optional obstacle and orientation penalties."""

    def __init__(
        self,
        horizon: int,
        dt: float,
        q_min: np.ndarray,
        q_max: np.ndarray,
        v_limit: np.ndarray,
        ftol: float,
        max_iter: int,
        weights: Optional[NmpcWeights] = None,
        obstacle_distance_fn: Optional[Callable[[np.ndarray, int], float]] = None,
        terminal_orientation_error_fn: Optional[Callable[[np.ndarray], float]] = None,
    ):
        self.horizon = int(horizon)
        self.dt = float(dt)
        self.q_min = np.asarray(q_min, dtype=np.float64)
        self.q_max = np.asarray(q_max, dtype=np.float64)
        self.v_limit = np.asarray(v_limit, dtype=np.float64)
        self.nv = int(self.v_limit.shape[0])
        self.ftol = float(ftol)
        self.max_iter = int(max_iter)
        self.weights = weights if weights is not None else NmpcWeights()
        self.obstacle_distance_fn = obstacle_distance_fn
        self.terminal_orientation_error_fn = terminal_orientation_error_fn
        self._native = load_native_module()
        if self._native is None or not hasattr(self._native, "joint_tracking_cost"):
            raise RuntimeError(
                "xarm6_nmpc_rl_cpp_core.joint_tracking_cost is required. "
                "Build xarm6_nmpc_rl native module before running NMPC."
            )
        self.us_warm = np.zeros((self.horizon, self.nv), dtype=np.float64)
        self.bounds = [
            (-float(self.v_limit[j]), float(self.v_limit[j]))
            for _ in range(self.horizon)
            for j in range(self.nv)
        ]

    def _joint_limit_penalty(self, q: np.ndarray) -> float:
        low_violation = np.maximum(self.q_min - q, 0.0)
        high_violation = np.maximum(q - self.q_max, 0.0)
        v = low_violation + high_violation
        return float(v @ v)

    def _cost(
        self,
        flat_u: np.ndarray,
        q0: np.ndarray,
        q_refs: np.ndarray,
        u_prev: Optional[np.ndarray],
    ) -> float:
        w = self.weights
        if u_prev is None:
            u_prev_vec = np.zeros(self.nv, dtype=np.float64)
            has_u_prev = False
        else:
            u_prev_vec = np.asarray(u_prev, dtype=np.float64).reshape(self.nv)
            has_u_prev = True
        return float(
            self._native.joint_tracking_cost(
                np.asarray(flat_u, dtype=np.float64).reshape(-1),
                np.asarray(q0, dtype=np.float64).reshape(self.nv),
                np.asarray(q_refs, dtype=np.float64).reshape(self.horizon, self.nv),
                u_prev_vec,
                bool(has_u_prev),
                float(self.dt),
                self.q_min,
                self.q_max,
                float(w.w_track),
                float(w.w_terminal),
                float(w.w_ctrl),
                float(w.w_dctrl),
                float(w.w_dctrl_prev),
                float(w.w_joint_limit),
                float(w.w_obstacle),
                float(w.obstacle_clearance),
                float(w.w_orientation_terminal),
                self.obstacle_distance_fn if self.obstacle_distance_fn is not None else None,
                self.terminal_orientation_error_fn if self.terminal_orientation_error_fn is not None else None,
            )
        )

    def solve(self, q0: np.ndarray, q_refs: np.ndarray, u_prev: Optional[np.ndarray] = None) -> Dict[str, float]:
        if u_prev is None:
            u_prev = np.zeros(self.nv, dtype=np.float64)
        u_prev = np.asarray(u_prev, dtype=np.float64).reshape(self.nv)
        x0 = self.us_warm.reshape(-1)
        t0 = time.time()
        res = minimize(
            self._cost,
            x0,
            args=(q0, q_refs, u_prev),
            method="L-BFGS-B",
            bounds=self.bounds,
            options={"maxiter": self.max_iter, "ftol": self.ftol},
        )
        solve_time = time.time() - t0
        us = np.asarray(res.x, dtype=np.float64).reshape(self.horizon, self.nv)
        self.us_warm[:-1] = us[1:]
        self.us_warm[-1] = us[-1]
        return {
            "u0": us[0].copy(),
            "solve_time": float(solve_time),
            "solved": bool(res.success),
            "iterations": int(getattr(res, "nit", -1)),
            "cost": float(res.fun),
        }
