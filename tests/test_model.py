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
