"""Load optional native C++ acceleration module for xarm6_nmpc_rl."""

from __future__ import annotations

from glob import glob
from importlib import machinery, util
from pathlib import Path
import sys
from types import ModuleType
from typing import Optional

_NATIVE: Optional[ModuleType] = None
_LOAD_TRIED = False


def load_native_module() -> Optional[ModuleType]:
    global _NATIVE, _LOAD_TRIED
    if _LOAD_TRIED:
        return _NATIVE
    _LOAD_TRIED = True

    try:
        from . import xarm6_nmpc_rl_cpp_core as native_module

        _NATIVE = native_module
        return _NATIVE
    except ImportError:
        pass

    pkg_dir = Path(__file__).resolve().parent
    candidates = []
    candidates.extend(glob(str(pkg_dir / "native" / "build*" / "xarm6_nmpc_rl_cpp_core*")))
    candidates.extend(glob(str(pkg_dir / "native" / "build*" / "Release" / "xarm6_nmpc_rl_cpp_core*")))
    candidates.extend(glob(str(pkg_dir / "native" / "build*" / "Debug" / "xarm6_nmpc_rl_cpp_core*")))
    suffixes = tuple(machinery.EXTENSION_SUFFIXES)
    ranked_candidates = []
    for candidate in sorted(candidates):
        name = Path(candidate).name
        cache_tag = getattr(sys.implementation, "cache_tag", "")
        if "cpython-" in name and cache_tag and cache_tag not in name:
            continue
        for idx, suffix in enumerate(suffixes):
            if name.endswith(suffix):
                ranked_candidates.append((idx, candidate))
                break

    for _, candidate in sorted(ranked_candidates, key=lambda item: item[0]):
        module_path = Path(candidate)
        spec = util.spec_from_file_location("xarm6_nmpc_rl_cpp_core", module_path)
        if spec is None or spec.loader is None:
            continue
        try:
            module = util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _NATIVE = module
            return _NATIVE
        except Exception:
            continue

    return None

