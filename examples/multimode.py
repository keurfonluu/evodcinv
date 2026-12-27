"""Fit the fundamental and first higher Rayleigh modes on their own period grids."""

import numpy as np
from disba import PhaseDispersion

from evodcinv import Curve, EarthModel, Layer


# Thickness (km), Vp (km/s), Vs (km/s), density (g/cm^3).
# The last row is a half-space.
REFERENCE = np.array(
    [
        [0.0075, 0.50, 0.20, 1.70],
        [0.0250, 1.35, 0.21, 1.90],
        [0.0000, 2.00, 1.00, 2.50],
    ]
)


def density(vp):
    """Use a known Vp-density relation for this synthetic recovery test."""
    return np.interp(vp, REFERENCE[:, 1], REFERENCE[:, 3])


def main():
    """Invert both modes and report the fit to each one separately."""
    periods = 1.0 / np.linspace(20.0, 1.0, 50)
    forward = PhaseDispersion(*REFERENCE.T, dc=0.001)
    curves = []
    for mode in (0, 1):
        # A higher mode may exist over only part of the requested range.
        obs = forward(periods, mode=mode, wave="rayleigh")
        if not len(obs.period):
            raise RuntimeError(f"No observations for mode {mode}")
        curves.append(Curve(obs.period, obs.velocity, mode, "rayleigh", "phase"))

    # Keep thickness and Poisson's ratio fixed to isolate Vs recovery.
    # These are synthetic constraints, not recommended bounds for field data.
    model = EarthModel()
    bounds = [(0.15, 0.25), (0.16, 0.28), (0.8, 1.2)]
    for (h, vp, vs, _), vs_bounds in zip(REFERENCE, bounds):
        ratio = (vp / vs) ** 2
        poisson = (ratio - 2.0) / (2.0 * (ratio - 1.0))
        model.add(Layer(float(h), vs_bounds, float(poisson)))

    model.configure(
        optimizer="de",
        density=density,
        misfit="rmse",
        dc=0.001,
        optimizer_args={"popsize": 20, "maxiter": 60, "seed": 0, "workers": 1},
    )
    result = model.invert(curves)
    if not np.isfinite(result.misfit):
        raise RuntimeError("No model fits the requested mode coverage")

    print("Best Vs (km/s):", result.model[:, 2])
    predict = PhaseDispersion(*result.model.T, dc=0.001)
    for curve in curves:
        pred = predict(curve.period, mode=curve.mode, wave=curve.wave)
        if not np.array_equal(pred.period, curve.period):
            raise RuntimeError(f"Incomplete prediction for mode {curve.mode}")
        rmse = np.sqrt(np.mean((pred.velocity - curve.data) ** 2))
        print(f"Mode {curve.mode}: {len(pred.period)} points, RMSE = {rmse:.6g} km/s")


if __name__ == "__main__":
    main()
