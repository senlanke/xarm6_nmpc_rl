import numpy as np

from xarm6_nmpc_rl.param_space import (
    NmpcRlActionMapper,
    default_parameter_specs,
    single_arm_parameter_specs,
)


def test_action_to_params_bounds():
    mapper = NmpcRlActionMapper(default_parameter_specs())
    params_lo = mapper.action_to_params(-np.ones(mapper.dim, dtype=np.float64))
    params_hi = mapper.action_to_params(np.ones(mapper.dim, dtype=np.float64))
    specs = {s.name: s for s in default_parameter_specs()}
    eps = 1e-9
    for k, v in params_lo.items():
        assert (specs[k].low - eps) <= v <= (specs[k].high + eps)
    for k, v in params_hi.items():
        assert (specs[k].low - eps) <= v <= (specs[k].high + eps)
    assert float(params_hi["horizon"]).is_integer()


def test_roundtrip_is_finite():
    mapper = NmpcRlActionMapper(default_parameter_specs())
    action = np.array([0.0, -0.5, 0.2, 0.3, -0.1, 0.4, 0.1], dtype=np.float64)
    params = mapper.action_to_params(action)
    reconstructed = mapper.params_to_action(params)
    assert np.all(np.isfinite(reconstructed))
    assert reconstructed.shape == action.shape


def test_single_arm_mapper_bounds():
    mapper = NmpcRlActionMapper(single_arm_parameter_specs())
    params_mid = mapper.action_to_params(np.zeros(mapper.dim, dtype=np.float64))
    specs = {s.name: s for s in single_arm_parameter_specs()}
    for k, v in params_mid.items():
        assert specs[k].low <= v <= specs[k].high
    assert float(params_mid["horizon"]).is_integer()
