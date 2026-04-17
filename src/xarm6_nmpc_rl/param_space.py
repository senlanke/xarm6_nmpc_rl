"""RL action space to NMPC tunable parameter mapping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List
import math

import numpy as np
from .native_accel import load_native_module


@dataclass(frozen=True)
class ParameterSpec:
    """Description of one tunable parameter."""

    name: str
    low: float
    high: float
    log_scale: bool = False
    integer: bool = False

    def __post_init__(self) -> None:
        if self.high <= self.low:
            raise ValueError(f"Invalid bounds for {self.name}: [{self.low}, {self.high}]")
        if self.log_scale and (self.low <= 0.0 or self.high <= 0.0):
            raise ValueError(f"log_scale requires positive bounds for {self.name}")


def default_parameter_specs() -> List[ParameterSpec]:
    """Default 7D action space for NMPC+RL tuning."""
    return [
        ParameterSpec("w_obstacle", 1e3, 1e6, log_scale=True),
        ParameterSpec("obstacle_clearance", 0.03, 0.20),
        ParameterSpec("w_track", 1e1, 1e4, log_scale=True),
        ParameterSpec("w_dctrl", 1e-3, 1.0, log_scale=True),
        ParameterSpec("ref_s_dot", 0.04, 0.30),
        ParameterSpec("horizon", 4.0, 16.0, integer=True),
        ParameterSpec("w_orientation_terminal", 1e-2, 1e5, log_scale=True),
    ]


def single_arm_parameter_specs() -> List[ParameterSpec]:
    """Default 5D action space for single-arm tracking+terminal-orientation tuning."""
    return [
        ParameterSpec("w_track", 1e1, 1e4, log_scale=True),
        ParameterSpec("w_dctrl", 1e-3, 1.0, log_scale=True),
        ParameterSpec("ref_s_dot", 0.04, 0.30),
        ParameterSpec("horizon", 4.0, 16.0, integer=True),
        ParameterSpec("w_orientation_terminal", 1e-2, 1e5, log_scale=True),
    ]


class NmpcRlActionMapper:
    """Map normalized RL actions in [-1, 1] to real NMPC parameters."""

    def __init__(self, specs: Iterable[ParameterSpec]):
        self.specs: List[ParameterSpec] = list(specs)
        if not self.specs:
            raise ValueError("At least one ParameterSpec is required")
        self._native = load_native_module()
        self._map_mode = self._detect_mode(self.specs)
        if self._map_mode == "default":
            req_fn = "map_action_to_default_params"
        elif self._map_mode == "single_arm":
            req_fn = "map_action_to_single_arm_params"
        else:
            raise RuntimeError(
                "Only default_parameter_specs() and single_arm_parameter_specs() are supported in no-fallback mode."
            )
        if self._native is None or not hasattr(self._native, req_fn):
            raise RuntimeError(
                f"xarm6_nmpc_rl_cpp_core.{req_fn} is required. "
                "Build xarm6_nmpc_rl native module first."
            )
        self._map_fn_name = req_fn

    @staticmethod
    def _same_specs(specs: List[ParameterSpec], ref_specs: List[ParameterSpec]) -> bool:
        if len(specs) != len(ref_specs):
            return False
        for s, d in zip(specs, ref_specs):
            if (
                s.name != d.name
                or float(s.low) != float(d.low)
                or float(s.high) != float(d.high)
                or bool(s.log_scale) != bool(d.log_scale)
                or bool(s.integer) != bool(d.integer)
            ):
                return False
        return True

    @classmethod
    def _detect_mode(cls, specs: List[ParameterSpec]) -> str:
        if cls._same_specs(specs, default_parameter_specs()):
            return "default"
        if cls._same_specs(specs, single_arm_parameter_specs()):
            return "single_arm"
        return "unsupported"

    @property
    def dim(self) -> int:
        return len(self.specs)

    @staticmethod
    def _to_ratio(a: float) -> float:
        return 0.5 * (float(np.clip(a, -1.0, 1.0)) + 1.0)

    @staticmethod
    def _ratio_to_action(r: float) -> float:
        return float(np.clip(2.0 * r - 1.0, -1.0, 1.0))

    def action_to_params(self, action: np.ndarray) -> Dict[str, float]:
        arr = np.asarray(action, dtype=np.float64).reshape(-1)
        if arr.shape[0] != self.dim:
            raise ValueError(f"Expected action dim {self.dim}, got {arr.shape[0]}")
        mapped = getattr(self._native, self._map_fn_name)(arr)
        return {str(k): float(v) for k, v in mapped.items()}

    def params_to_action(self, params: Dict[str, float]) -> np.ndarray:
        out = np.zeros(self.dim, dtype=np.float32)
        for i, spec in enumerate(self.specs):
            if spec.name not in params:
                raise KeyError(f"Missing parameter: {spec.name}")
            val = float(np.clip(params[spec.name], spec.low, spec.high))
            if spec.log_scale:
                lo = math.log(spec.low)
                hi = math.log(spec.high)
                ratio = (math.log(val) - lo) / (hi - lo)
            else:
                ratio = (val - spec.low) / (spec.high - spec.low)
            out[i] = self._ratio_to_action(ratio)
        return out
