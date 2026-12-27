import copy

import helpers
import numpy as np
import pytest

from evodcinv import Curve


@pytest.mark.parametrize(
    "xref, increasing_velocity", [(8.90561595, False), (9.13114157, True)]
)
def test_invert(xref, increasing_velocity):
    model = copy.deepcopy(helpers.model)
    model.configure(
        optimizer="cpso",
        misfit="rmse",
        density="nafe-drake",
        optimizer_args={
            "popsize": 5,
            "maxiter": 5,
            "seed": 0,
        },
        increasing_velocity=increasing_velocity,
    )
    res = model.invert(helpers.curves)
    assert np.allclose(res.model.sum(), xref)

    # Check threshold
    rest = res.threshold(10.0)

    assert np.allclose(res.x, rest.x)
    assert np.allclose(res.model, rest.model)
    assert np.allclose(res.misfit, rest.misfit)


def test_infinite_penalty():
    model = copy.deepcopy(helpers.model)
    model.configure(extra_terms=[lambda x: np.inf])
    x = np.array([0.02, 0.2, 1.0, 0.3, 0.3])
    assert model._misfit_function(x, helpers.curves) == np.inf


def test_missing_higher_mode():
    # A uniform half-space has no first higher Rayleigh mode.
    model = copy.deepcopy(helpers.model)
    model.configure()
    x = np.array([0.02, 1.0, 1.0, 0.25, 0.25])
    curve = Curve(np.array([1.0, 2.0]), [0.9, 0.9], mode=1)
    assert model._misfit_function(x, [curve]) == np.inf


def test_dispersion_error(monkeypatch):
    import evodcinv._model as solver

    def fail(*args):
        raise solver.DispersionError("No fundamental mode")

    monkeypatch.setattr(solver, "surf96", fail)
    model = copy.deepcopy(helpers.model)
    model.configure()
    x = np.array([0.02, 0.2, 1.0, 0.3, 0.3])
    assert model._misfit_function(x, helpers.curves) == np.inf


def test_joint_modes_use_independent_period_grids():
    from disba import PhaseDispersion

    model = copy.deepcopy(helpers.model)
    model.configure(density=lambda vp: 2.0)
    x = np.array([0.03, 0.2, 1.0, 0.3, 0.3])
    forward = PhaseDispersion(*model.transform(x).T, dc=0.001)
    periods = np.array([0.05, 0.06, 0.07])
    fundamental = forward(periods, mode=0)
    higher = forward(periods[:2], mode=1)
    assert len(higher.period) == 2
    curves = [
        Curve(fundamental.period, fundamental.velocity + 0.01, mode=0),
        Curve(higher.period, higher.velocity + 0.03, mode=1),
    ]

    # Equal weights give the mean of the two per-mode RMSEs.
    assert model._misfit_function(x, curves) == pytest.approx(0.02)
