"""The out-of-sample falsifiers of the viscoelastic case.

Three tests, each of which can reject the fractional reading of a material
without any freedom to absorb the discrepancy:

1. **Kramers-Kronig / Booij-Thoone.**  Fit the exponent on ``|G*|`` alone, then
   predict the measured phase angle.  A springpot predicts a constant
   ``delta = alpha pi / 2``; the local Booij-Thoone relation predicts
   ``delta(w) = (pi/2) d log|G*| / d log w`` for any passive linear material.
   The phase channel is never fitted, so the prediction costs zero parameters.
2. **Interconversion to creep.**  Fit the oscillatory data, predict ``J(t)`` of
   a creep test performed under a different protocol.  Linear viscoelasticity
   fixes the map (see :mod:`mkoif.viscoelastic.interconversion`).
3. **Time-temperature superposition.**  Isotherms of a thermorheologically
   simple material must collapse.  The van Gurp-Palmen form of the test
   (``delta`` against ``|G*|``) needs no shift factors at all, so it cannot be
   rescued by refitting them.

A fourth, directional test is available whenever two ageing states of the same
binder exist: oxidation must move ``alpha`` down, and a protocol that also
predicts *signs* is harder to satisfy by accident.

Every test returns a :class:`FalsifierResult` whose ``passed`` flag is the
decision at the declared level, and whose ``detail`` carries the numbers the
manuscript quotes.  A test that cannot run (no overlap, no creep data) returns
``passed=None`` rather than a silent pass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import chi2, norm

from .data import CreepCurve, IsothermSet, MasterCurve, master_curve_from_model
from .fitting import fit_magnitude_power_law, fit_springpot, two_s2p1d_theta
from .models import Springpot

DEFAULT_LEVEL = 0.01


@dataclass(frozen=True)
class FalsifierResult:
    """Outcome of one falsification attempt."""

    name: str
    passed: bool | None
    statistic: float
    p_value: float
    level: float
    headline: str
    detail: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {
            "name": self.name,
            "passed": self.passed,
            "statistic": float(self.statistic),
            "p_value": float(self.p_value),
            "level": float(self.level),
            "headline": self.headline,
            **self.detail,
        }


def phase_uncertainty_deg(curve: MasterCurve) -> np.ndarray:
    """Propagated sd of the measured phase angle, in degrees.

    With independent multiplicative errors of relative size ``s`` on ``G'`` and
    ``G''``, ``d delta = 0.5 sin(2 delta) (eps'' - eps')``, hence
    ``sd(delta) = 0.5 sin(2 delta) sqrt(2) s`` in radians.
    """
    delta = np.radians(curve.delta_deg)
    return np.degrees(0.5 * np.abs(np.sin(2.0 * delta)) * math.sqrt(2.0) * curve.rel_sigma)


def local_log_slope(curve: MasterCurve, window_decades: float = 0.5) -> np.ndarray:
    """``d log|G*| / d log w`` by a local weighted linear fit at every point."""
    x = np.log10(curve.omega)
    y = np.log(curve.magnitude)
    slopes = np.empty(x.size)
    for index, centre in enumerate(x):
        mask = np.abs(x - centre) <= window_decades
        if np.count_nonzero(mask) < 3:
            order = np.argsort(np.abs(x - centre))[:3]
            mask = np.zeros_like(x, dtype=bool)
            mask[order] = True
        design = np.vstack([np.log(curve.omega[mask]), np.ones(np.count_nonzero(mask))]).T
        coefficients, *_ = np.linalg.lstsq(design, y[mask], rcond=None)
        slopes[index] = coefficients[0]
    return slopes


def phase_prediction_test(
    curve: MasterCurve,
    predicted_delta_deg: np.ndarray,
    name: str,
    headline: str,
    n_borrowed_parameters: int,
    level: float = DEFAULT_LEVEL,
    detail: dict | None = None,
) -> FalsifierResult:
    """Score a phase-angle prediction that used no phase data to produce it."""
    sigma = np.maximum(phase_uncertainty_deg(curve), 1e-6)
    residual = curve.delta_deg - np.asarray(predicted_delta_deg, dtype=float)
    statistic = float(np.sum((residual / sigma) ** 2))
    dof = max(curve.size - n_borrowed_parameters, 1)
    p_value = float(chi2.sf(statistic, dof))
    return FalsifierResult(
        name=name,
        passed=bool(p_value >= level),
        statistic=statistic / dof,
        p_value=p_value,
        level=level,
        headline=f"{headline} to {np.sqrt(np.mean(residual**2)):.2f} deg RMS",
        detail={
            "delta_rms_deviation_deg": float(np.sqrt(np.mean(residual**2))),
            "delta_max_deviation_deg": float(np.max(np.abs(residual))),
            "median_phase_sigma_deg": float(np.median(sigma)),
            "chi_square": statistic,
            "dof": int(dof),
            "n_parameters_borrowed_from_magnitude": int(n_borrowed_parameters),
            "n_free_parameters_in_phase_channel": 0,
            **(detail or {}),
        },
    )


def kramers_kronig_test(
    curve: MasterCurve,
    level: float = DEFAULT_LEVEL,
    window_decades: float = 0.5,
) -> FalsifierResult:
    """Falsifier 1: predict the phase angle from the magnitude alone (springpot)."""
    magnitude_fit = fit_magnitude_power_law(curve)
    booij_thoone = 90.0 * local_log_slope(curve, window_decades)
    residual_bt = curve.delta_deg - booij_thoone
    return phase_prediction_test(
        curve,
        np.full(curve.size, 90.0 * magnitude_fit.alpha),
        name="kramers_kronig_booij_thoone",
        headline=f"springpot alpha from |G*| = {magnitude_fit.alpha:.4f} predicts delta",
        n_borrowed_parameters=1,
        level=level,
        detail={
            "operator": "springpot",
            "alpha_from_magnitude": float(magnitude_fit.alpha),
            "sd_alpha_from_magnitude": float(magnitude_fit.sd_alpha),
            "alpha_from_mean_phase": float(np.mean(curve.delta_deg) / 90.0),
            "alpha_discrepancy": float(
                magnitude_fit.alpha - np.mean(curve.delta_deg) / 90.0
            ),
            "delta_rms_deviation_booij_thoone_deg": float(np.sqrt(np.mean(residual_bt**2))),
            "delta_max_deviation_booij_thoone_deg": float(np.max(np.abs(residual_bt))),
            "booij_thoone_window_decades": float(window_decades),
        },
    )


def magnitude_fit_ensemble(
    curve: MasterCurve,
    n_bootstrap: int = 200,
    rng: np.random.Generator | None = None,
    n_starts: int = 4,
    ensemble_channel: str = "magnitude",
) -> list:
    """Parametric bootstrap of the 2S2P1D fit to ``|G*|`` alone.

    Predicting the phase from a *single* magnitude-only optimum is illegitimate
    when that optimum is known to sit in a valley: the case study measures a
    90 % range of several decades in ``tau`` for exactly this fit.  A point
    prediction from an unidentified point is not a prediction of the operator,
    it is a prediction of one arbitrary member of the compatible set.

    This returns the compatible set: the fit is repeated on replicates drawn
    around its own best fit, and each replicate is refitted from scratch with
    multiple starts.  Warm-starting every replicate from the same optimum would
    be far cheaper and would defeat the purpose -- the optimiser would stay in
    the basin it was handed and the ensemble would report the curvature at one
    point instead of the extent of the valley.

    The replicates are refitted to ``|G*|`` alone, for the same reason.  Refitting
    them to both channels was the first version, and it fails in the way
    warm-starting does: the phase channel determines precisely the direction the
    magnitude channel leaves free, so replicates fitted to it collapse onto the
    base rather than exploring the valley.  The resulting band is far too narrow,
    and on data generated by the operator under test the falsifier then rejects
    it in about seven cases out of ten at a nominal level of one in a hundred.
    ``ensemble_channel`` keeps the broken construction reachable, because that
    false-rejection rate is measured in :mod:`mkoif.viscoelastic.calibration`
    and reported rather than quietly fixed.
    """
    from .fitting import fit_two_s2p1d
    from .operators import TWO_S2P1D, fit_operator

    generator = rng if rng is not None else np.random.default_rng(0)
    base = fit_two_s2p1d(curve, magnitude_only=True, n_starts=6, rng=generator)
    reference = master_curve_from_model(
        base.model, curve.omega, rel_sigma=float(np.median(curve.rel_sigma))
    )
    models = [base.model]
    for _ in range(n_bootstrap):
        replicate = reference.with_noise(generator)
        try:
            if ensemble_channel == "magnitude":
                models.append(
                    fit_two_s2p1d(
                        replicate, magnitude_only=True, n_starts=n_starts, rng=generator
                    ).model
                )
            else:
                models.append(
                    fit_operator(replicate, TWO_S2P1D, n_starts=n_starts, rng=generator).model
                )
        except (ValueError, RuntimeError):  # pragma: no cover - defensive
            continue
    return models


def predictive_band_test(
    curve: MasterCurve,
    models: list,
    observed: np.ndarray,
    predict,
    name: str,
    headline: str,
    sigma: np.ndarray,
    level: float = DEFAULT_LEVEL,
    coverage: float = 0.95,
    detail: dict | None = None,
) -> FalsifierResult:
    """Score a prediction made by an *ensemble* rather than by a point estimate.

    Two statistics, because they answer different questions.  The coverage --
    what fraction of measured points fall inside the ensemble's central band --
    says whether the operator is compatible with the data given what the fitted
    channel left undetermined.  The chi-square against the ensemble mean, with
    the ensemble spread added to the measurement variance, says whether that
    compatibility survives as a quantitative test.  A band wide enough to cover
    everything is not a vindication, so both are reported.
    """
    predictions = np.array([predict(model) for model in models])
    # A band for an *observation* must carry the measurement noise as well as
    # the parameter spread; a band of model curves alone would be compared with
    # noisy data and would under-cover by construction.
    generator = np.random.default_rng(20260813)
    sampled = predictions + generator.normal(0.0, sigma, size=predictions.shape)
    lower = np.quantile(sampled, 0.5 - coverage / 2.0, axis=0)
    upper = np.quantile(sampled, 0.5 + coverage / 2.0, axis=0)
    inside = (observed >= lower) & (observed <= upper)
    spread = predictions.std(axis=0, ddof=1)
    centre = predictions.mean(axis=0)
    total = np.sqrt(sigma**2 + spread**2)
    statistic = float(np.sum(((observed - centre) / total) ** 2))
    dof = max(observed.size, 1)
    p_value = float(chi2.sf(statistic, dof))
    return FalsifierResult(
        name=name,
        passed=bool(p_value >= level),
        statistic=statistic / dof,
        p_value=p_value,
        level=level,
        headline=(
            f"{headline}: {100 * float(np.mean(inside)):.0f} % of points inside the "
            f"{100 * coverage:.0f} % predictive band"
        ),
        detail={
            "band_coverage": float(np.mean(inside)),
            "nominal_coverage": coverage,
            "n_ensemble": len(models),
            "median_band_half_width": float(np.median(0.5 * (upper - lower))),
            "median_measurement_sigma": float(np.median(sigma)),
            "band_to_noise_ratio": float(np.median(0.5 * (upper - lower)) / max(np.median(sigma), 1e-12)),
            "chi_square": statistic,
            "dof": int(dof),
            **(detail or {}),
        },
    )


def phase_band_test_correlated(
    curve: MasterCurve,
    correlation_decades: float,
    level: float = DEFAULT_LEVEL,
    n_bootstrap: int = 150,
    n_null: int = 150,
    coverage: float = 0.95,
    rng: np.random.Generator | None = None,
) -> FalsifierResult:
    """Falsifier 1 for 2S2P1D with correlated error, calibrated by simulation.

    The band test assumes errors independent between frequencies twice over: in
    the ensemble it draws, and in the reference distribution of its statistic.
    A real sweep has neither.  Correlated error inflates the false-rejection
    rate of a springpot fit several-fold, so a verdict that matters has to be
    re-taken under the error structure it will actually meet.

    Nothing here is assumed about the statistic's distribution.  The ensemble is
    generated with correlated error, the band carries correlated error, and the
    threshold is the ``1 - level`` quantile of the same statistic computed on
    replicates of the *fitted* operator -- the null in which the operator is
    true.  If the rejection survives that, it is not an artefact of the error
    model; if it does not, the earlier verdict was.
    """
    from .fitting import fit_two_s2p1d
    from .operators import TWO_S2P1D, fit_operator

    generator = rng if rng is not None else np.random.default_rng(0)
    sigma = np.maximum(phase_uncertainty_deg(curve), 1e-6)
    rel_sigma = float(np.median(curve.rel_sigma))

    def ensemble(reference: MasterCurve) -> np.ndarray:
        """Phase predictions of the models a magnitude-only fit leaves open."""
        base = fit_two_s2p1d(reference, magnitude_only=True, n_starts=6, rng=generator)
        anchor = master_curve_from_model(base.model, curve.omega, rel_sigma=rel_sigma)
        models = [base.model]
        for _ in range(n_bootstrap):
            replicate = anchor.with_correlated_noise(generator, correlation_decades)
            try:
                # Magnitude-only, for the reason recorded in
                # ``magnitude_fit_ensemble``: refitting the phase channel here
                # collapses the ensemble onto the base and the level goes with it.
                models.append(
                    fit_two_s2p1d(
                        replicate, magnitude_only=True, n_starts=4, rng=generator
                    ).model
                )
            except (ValueError, RuntimeError):  # pragma: no cover - defensive
                continue
        return np.array([model.phase_deg(curve.omega) for model in models])

    def statistic(observed: np.ndarray, predictions: np.ndarray) -> tuple[float, float]:
        centre = predictions.mean(axis=0)
        spread = predictions.std(axis=0, ddof=1)
        total = np.sqrt(sigma**2 + spread**2)
        chi_square = float(np.sum(((observed - centre) / total) ** 2))
        sampled = predictions + generator.normal(0.0, sigma, size=predictions.shape)
        lower = np.quantile(sampled, 0.5 - coverage / 2.0, axis=0)
        upper = np.quantile(sampled, 0.5 + coverage / 2.0, axis=0)
        return chi_square, float(np.mean((observed >= lower) & (observed <= upper)))

    predictions = ensemble(curve)
    observed_chi, observed_cover = statistic(curve.delta_deg, predictions)

    # Null: the fitted operator is true and the error is correlated.
    null_model = fit_operator(curve, TWO_S2P1D, n_starts=6, rng=generator).model
    null_curve = master_curve_from_model(null_model, curve.omega, rel_sigma=rel_sigma)
    null_chi, null_cover = [], []
    for _ in range(n_null):
        replicate = null_curve.with_correlated_noise(generator, correlation_decades)
        chi, cover = statistic(replicate.delta_deg, ensemble(replicate))
        null_chi.append(chi)
        null_cover.append(cover)
    threshold = float(np.quantile(null_chi, 1.0 - level))
    p_value = float(np.mean(np.array(null_chi) >= observed_chi))

    return FalsifierResult(
        name="kramers_kronig_2s2p1d_band_correlated",
        passed=bool(observed_chi <= threshold),
        statistic=observed_chi / max(curve.size, 1),
        p_value=p_value,
        level=level,
        headline=(
            f"phase band under error correlated over {correlation_decades:g} decades: "
            f"{100 * observed_cover:.0f} % coverage, chi-square {observed_chi:.1f} "
            f"against a simulated threshold of {threshold:.1f}"
        ),
        detail={
            "operator": "2s2p1d",
            "correlation_decades": float(correlation_decades),
            "band_coverage": observed_cover,
            "nominal_coverage": coverage,
            "null_median_coverage": float(np.median(null_cover)),
            "chi_square": observed_chi,
            "simulated_threshold": threshold,
            "null_median_chi_square": float(np.median(null_chi)),
            "n_ensemble": int(predictions.shape[0]),
            "n_null": len(null_chi),
            "calibration": "threshold simulated under the fitted operator with the same error structure",
        },
    )


def kramers_kronig_band_test_2s2p1d(
    curve: MasterCurve,
    level: float = DEFAULT_LEVEL,
    n_bootstrap: int = 400,
    rng: np.random.Generator | None = None,
    ensemble_channel: str = "magnitude",
) -> FalsifierResult:
    """Falsifier 1 for 2S2P1D, with the magnitude-fit uncertainty propagated."""
    models = magnitude_fit_ensemble(
        curve, n_bootstrap=n_bootstrap, rng=rng, ensemble_channel=ensemble_channel
    )
    return predictive_band_test(
        curve,
        models,
        curve.delta_deg,
        lambda model: model.phase_deg(curve.omega),
        name="kramers_kronig_2s2p1d_band",
        headline="2S2P1D fitted to |G*| only, uncertainty propagated",
        sigma=np.maximum(phase_uncertainty_deg(curve), 1e-6),
        level=level,
        detail={"operator": "2s2p1d", "channel": "phase"},
    )


def creep_band_test_2s2p1d(
    curve: MasterCurve,
    creep: CreepCurve,
    level: float = DEFAULT_LEVEL,
    n_bootstrap: int = 200,
    rng: np.random.Generator | None = None,
) -> FalsifierResult:
    """Falsifier 2 for 2S2P1D, with the oscillatory-fit uncertainty propagated."""
    from .operators import TWO_S2P1D, fit_operator
    from .spectra import dense_prony

    generator = rng if rng is not None else np.random.default_rng(1)
    base = fit_operator(curve, TWO_S2P1D, n_starts=6, rng=generator)
    reference = master_curve_from_model(
        base.model, curve.omega, rel_sigma=float(np.median(curve.rel_sigma))
    )
    models = [base.model]
    for _ in range(n_bootstrap):
        try:
            models.append(
                fit_operator(reference.with_noise(generator), TWO_S2P1D, theta0=base.theta).model
            )
        except (ValueError, RuntimeError):  # pragma: no cover - defensive
            continue

    def predict(model) -> np.ndarray:
        prony, _ = dense_prony(
            model, curve.omega[0], curve.omega[-1], modes_per_decade=6.0, pad_decades=5.0
        )
        return np.log(prony.creep(creep.t))

    return predictive_band_test(
        curve,
        models,
        np.log(creep.compliance),
        predict,
        name="creep_interconversion_2s2p1d_band",
        headline="2S2P1D fitted to the sweep, uncertainty propagated",
        sigma=np.maximum(creep.rel_sigma, 1e-6),
        level=level,
        detail={"operator": "2s2p1d", "channel": "log creep compliance"},
    )


def kramers_kronig_test_2s2p1d(
    curve: MasterCurve, level: float = DEFAULT_LEVEL, rng: np.random.Generator | None = None
) -> FalsifierResult:
    """Falsifier 1 for the full 2S2P1D operator: same test, richer operator.

    Run beside :func:`kramers_kronig_test`, this separates two different claims
    that are easy to conflate: *the material is fractional* and *the material is
    a single springpot*.  A binder can pass the first and fail the second, and
    the case study reports exactly that.
    """
    from .fitting import fit_two_s2p1d

    fit = fit_two_s2p1d(curve, magnitude_only=True, rng=rng)
    return phase_prediction_test(
        curve,
        fit.model.phase_deg(curve.omega),
        name="kramers_kronig_2s2p1d",
        headline=(
            f"2S2P1D fitted to |G*| only (k={fit.model.k:.3f}, h={fit.model.h:.3f}) predicts delta"
        ),
        n_borrowed_parameters=6,
        level=level,
        detail={"operator": "2s2p1d", **fit.summary()},
    )


def creep_interconversion_test(
    curve: MasterCurve,
    creep: CreepCurve,
    level: float = DEFAULT_LEVEL,
    operator: str = "springpot",
    rng: np.random.Generator | None = None,
) -> FalsifierResult:
    """Falsifier 2: fit the oscillatory sweep, predict the creep test.

    ``operator`` selects what is fitted to the sweep -- ``"springpot"`` (two
    parameters), ``"2s2p1d"`` (six) or ``"spectrum"`` (the non-negative discrete
    spectrum).  All three predict ``J(t)`` with nothing left free, so the
    comparison between them is a comparison of operators, not of flexibility in
    the creep channel.
    """
    from .fitting import fit_two_s2p1d
    from .spectra import default_tau_grid, dense_prony, fit_spectrum

    extra: dict = {}
    if operator == "springpot":
        fit = fit_springpot(curve)
        prediction = fit.model.creep(creep.t)
        extra = {"alpha_from_oscillatory": float(fit.alpha), "n_parameters": 2}
    elif operator == "2s2p1d":
        fit = fit_two_s2p1d(curve, rng=rng)
        prony, representation_error = dense_prony(
            fit.model, curve.omega[0], curve.omega[-1], modes_per_decade=6.0, pad_decades=5.0
        )
        prediction = prony.creep(creep.t)
        extra = {
            **fit.summary(),
            "n_parameters": 6,
            "prony_representation_error": float(representation_error),
        }
    elif operator == "spectrum":
        spectrum = fit_spectrum(curve, default_tau_grid(curve), constrained=True)
        prediction = spectrum.prony.creep(creep.t)
        extra = {**spectrum.summary(), "n_parameters": spectrum.n_active_modes}
    else:
        raise ValueError(f"unknown operator {operator!r}")

    log_residual = np.log(prediction / creep.compliance)
    sigma = np.maximum(creep.rel_sigma, 1e-6)
    statistic = float(np.sum((log_residual / sigma) ** 2))
    dof = max(creep.t.size, 1)  # the creep channel contributes no fitted parameter
    p_value = float(chi2.sf(statistic, dof))
    rms = float(np.sqrt(np.mean(np.expm1(log_residual) ** 2)))
    return FalsifierResult(
        name=f"creep_interconversion_{operator}",
        passed=bool(p_value >= level),
        statistic=statistic / dof,
        p_value=p_value,
        level=level,
        headline=(
            f"{operator} fit of the sweep predicts J(t) to {100 * rms:.1f} % RMS over "
            f"{np.log10(creep.t[-1] / creep.t[0]):.1f} decades"
        ),
        detail={
            "operator": operator,
            "n_creep_points": int(creep.t.size),
            "creep_time_decades": float(np.log10(creep.t[-1] / creep.t[0])),
            "rms_relative_deviation": rms,
            "max_relative_deviation": float(np.max(np.abs(np.expm1(log_residual)))),
            "chi_square": statistic,
            "dof": int(dof),
            "n_free_parameters_in_creep_channel": 0,
            **extra,
        },
    )


# -- time-temperature superposition ----------------------------------------
def _overlap_mismatch(
    x_ref: np.ndarray,
    y_ref: np.ndarray,
    x_other: np.ndarray,
    y_other: np.ndarray,
    shift: float,
    min_overlap_fraction: float = 0.4,
    n_nodes: int = 25,
) -> float:
    """Mean squared ``log|G*|`` mismatch of two isotherms at a trial shift.

    The overlap is required to cover at least ``min_overlap_fraction`` of the
    narrower isotherm.  Without that floor the objective is minimised by sliding
    the curves apart until they barely touch, which is how an unconstrained
    shift search silently invents decades of master curve.
    """
    shifted = x_other + shift
    lo = max(x_ref.min(), shifted.min())
    hi = min(x_ref.max(), shifted.max())
    span = min(x_ref.max() - x_ref.min(), shifted.max() - shifted.min())
    if hi - lo < max(min_overlap_fraction * span, 1e-9):
        return float("inf")
    nodes = np.linspace(lo, hi, n_nodes)
    return float(np.mean((np.interp(nodes, x_ref, y_ref) - np.interp(nodes, shifted, y_other)) ** 2))


@dataclass(frozen=True)
class ShiftEstimate:
    """Estimated horizontal shift factors and the isotherms they belong to."""

    temperatures_c: np.ndarray
    log_a_t: np.ndarray
    reference_temperature_c: float
    reference_index: int
    curves: tuple[MasterCurve, ...]

    def summary(self) -> dict:
        return {
            "temperatures_c": [float(value) for value in self.temperatures_c],
            "log_a_t": [float(value) for value in self.log_a_t],
            "reference_temperature_c": float(self.reference_temperature_c),
            "reference_index": int(self.reference_index),
        }


def estimate_shift_factors(
    isotherms: IsothermSet, reference_temperature_c: float | None = None
) -> ShiftEstimate:
    """Horizontal shift factors by pairwise overlap of ``log|G*|``.

    A coarse grid search followed by a golden-section refinement; sequential
    from the reference isotherm outwards, which is what an operator does by
    hand and keeps the estimate independent of any material model.
    """
    temperatures = np.asarray(isotherms.temperatures_c, dtype=float)
    order = np.argsort(temperatures)
    temperatures = temperatures[order]
    curves = [isotherms.curves[index] for index in order]
    logs = [np.log10(curve.omega) for curve in curves]
    magnitudes = [np.log10(curve.magnitude) for curve in curves]

    if reference_temperature_c is None:
        reference_index = int(len(curves) // 2)
    else:
        reference_index = int(np.argmin(np.abs(temperatures - reference_temperature_c)))

    shifts = np.zeros(len(curves))

    def refine(index: int, anchor: int) -> float:
        base = shifts[anchor]
        coarse = np.linspace(base - 8.0, base + 8.0, 1601)
        values = [
            _overlap_mismatch(
                logs[anchor] + shifts[anchor], magnitudes[anchor], logs[index], magnitudes[index], s
            )
            for s in coarse
        ]
        if not np.isfinite(min(values)):
            return base
        best = float(coarse[int(np.argmin(values))])
        lo, hi = best - 0.01, best + 0.01
        for _ in range(60):
            mid_lo = lo + 0.382 * (hi - lo)
            mid_hi = lo + 0.618 * (hi - lo)
            f_lo = _overlap_mismatch(
                logs[anchor] + shifts[anchor], magnitudes[anchor], logs[index], magnitudes[index], mid_lo
            )
            f_hi = _overlap_mismatch(
                logs[anchor] + shifts[anchor], magnitudes[anchor], logs[index], magnitudes[index], mid_hi
            )
            if f_lo < f_hi:
                hi = mid_hi
            else:
                lo = mid_lo
        return 0.5 * (lo + hi)

    for index in range(reference_index + 1, len(curves)):
        shifts[index] = refine(index, index - 1)
    for index in range(reference_index - 1, -1, -1):
        shifts[index] = refine(index, index + 1)

    return ShiftEstimate(
        temperatures_c=temperatures,
        log_a_t=shifts,
        reference_temperature_c=float(temperatures[reference_index]),
        reference_index=reference_index,
        curves=tuple(curves),
    )


def van_gurp_palmen_test(
    isotherms: IsothermSet,
    level: float = DEFAULT_LEVEL,
    n_nodes: int = 20,
    min_overlap_decades: float = 0.25,
) -> FalsifierResult:
    """Falsifier 3: shift-free collapse of ``delta`` against ``|G*|``.

    Thermorheological simplicity implies every isotherm traces the same curve in
    the ``(log|G*|, delta)`` plane, with no adjustable shift.  Any systematic
    separation between isotherms is a rejection that no refitting can undo.
    """
    curves = list(isotherms.curves)
    pairs = 0
    z_scores: list[np.ndarray] = []
    differences: list[np.ndarray] = []
    separations: list[float] = []
    for first in range(len(curves) - 1):
        for second in range(first + 1, len(curves)):
            a, b = curves[first], curves[second]
            xa, xb = np.log10(a.magnitude), np.log10(b.magnitude)
            lo, hi = max(xa.min(), xb.min()), min(xa.max(), xb.max())
            if hi - lo < min_overlap_decades:
                continue
            nodes = np.linspace(lo, hi, n_nodes)
            delta_a = np.interp(nodes, xa, a.delta_deg)
            delta_b = np.interp(nodes, xb, b.delta_deg)
            sigma_a = np.interp(nodes, xa, phase_uncertainty_deg(a))
            sigma_b = np.interp(nodes, xb, phase_uncertainty_deg(b))
            sigma = np.maximum(np.hypot(sigma_a, sigma_b), 1e-6)
            z_scores.append((delta_a - delta_b) / sigma)
            differences.append(delta_a - delta_b)
            separations.append(float(np.max(np.abs(delta_a - delta_b))))
            pairs += 1
    if not z_scores:
        return FalsifierResult(
            name="time_temperature_superposition_vgp",
            passed=None,
            statistic=float("nan"),
            p_value=float("nan"),
            level=level,
            headline="no isotherm pair overlaps enough in |G*| to run the test",
            detail={"n_pairs": 0},
        )
    stacked = np.concatenate(z_scores)
    statistic = float(stacked @ stacked)
    dof = int(stacked.size)
    p_value = float(chi2.sf(statistic, dof))
    return FalsifierResult(
        name="time_temperature_superposition_vgp",
        passed=bool(p_value >= level),
        statistic=statistic / dof,
        p_value=p_value,
        level=level,
        headline=(
            f"van Gurp-Palmen collapse over {pairs} isotherm pairs: "
            f"max separation {max(separations):.2f} deg"
        ),
        detail={
            "n_pairs": pairs,
            "n_pairs_available": int(len(curves) * (len(curves) - 1) // 2),
            "min_overlap_decades": float(min_overlap_decades),
            "n_comparisons": dof,
            "max_delta_separation_deg": float(max(separations)),
            "rms_delta_separation_deg": float(np.sqrt(np.mean(np.concatenate(differences) ** 2))),
            "chi_square": statistic,
            "dof": dof,
            "n_free_parameters": 0,
        },
    )


def tts_shift_consistency(
    isotherms: IsothermSet, reference_temperature_c: float | None = None
) -> dict:
    """Shift factors, their WLF fit and the residual scatter of the master curve.

    Reported alongside the van Gurp-Palmen test: shift factors that are smooth
    in temperature and reproduce a single master curve are the constructive half
    of falsifier 3, and the WLF residuals say how much of the collapse is real.
    """
    from scipy.optimize import least_squares

    estimate = estimate_shift_factors(isotherms, reference_temperature_c)
    temperatures = np.asarray(estimate.temperatures_c, dtype=float)
    shifts = np.asarray(estimate.log_a_t, dtype=float)
    reference = estimate.reference_temperature_c

    def residuals(theta: np.ndarray) -> np.ndarray:
        c1, c2 = theta
        difference = temperatures - reference
        return shifts + c1 * difference / (c2 + difference)

    solution = least_squares(residuals, x0=np.array([19.0, 92.0]), bounds=([0.1, 1.0], [200.0, 1000.0]))
    wlf_residuals = residuals(solution.x)

    curves = estimate.curves
    merged_x = np.concatenate([np.log10(c.omega) + s for c, s in zip(curves, shifts)])
    merged_y = np.concatenate([np.log10(c.magnitude) for c in curves])
    order = np.argsort(merged_x)
    merged_x, merged_y = merged_x[order], merged_y[order]
    # Residual of the merged points against a local linear regression: a genuine
    # master curve leaves only measurement noise behind.
    smoothed = np.empty_like(merged_y)
    for index, centre in enumerate(merged_x):
        mask = np.abs(merged_x - centre) <= 0.25
        if np.count_nonzero(mask) < 3:
            mask = np.zeros_like(merged_x, dtype=bool)
            mask[np.argsort(np.abs(merged_x - centre))[:3]] = True
        design = np.vstack([merged_x[mask] - centre, np.ones(np.count_nonzero(mask))]).T
        coefficients, *_ = np.linalg.lstsq(design, merged_y[mask], rcond=None)
        smoothed[index] = coefficients[1]
    scatter = float(np.sqrt(np.mean((merged_y - smoothed) ** 2)))
    noise_floor = float(np.median(np.concatenate([c.rel_sigma for c in curves])) / math.log(10))
    return {
        **estimate.summary(),
        "wlf_c1": float(solution.x[0]),
        "wlf_c2": float(solution.x[1]),
        "wlf_residual_rms_decades": float(np.sqrt(np.mean(wlf_residuals**2))),
        "wlf_residual_max_decades": float(np.max(np.abs(wlf_residuals))),
        "master_curve_span_decades": float(merged_x[-1] - merged_x[0]),
        "master_curve_scatter_decades": scatter,
        "expected_noise_decades": noise_floor,
        "scatter_to_noise_ratio": scatter / noise_floor if noise_floor > 0 else float("nan"),
    }


def ageing_direction_test(
    fresh: MasterCurve, aged: MasterCurve, level: float = 0.05
) -> FalsifierResult:
    """Directional falsifier: oxidative ageing must lower ``alpha``.

    Unlike the other three, this test can fail by being *right in magnitude and
    wrong in sign*, which is the cheapest way for a mechanism claim to be wrong.
    It is one-sided against ``H0: delta alpha >= 0``; ``passed`` therefore means
    "the predicted direction was confirmed at the declared level", which is the
    same thing the other tests mean by it -- the claim survived -- even though
    the inequality on the p-value points the other way.
    """
    fit_fresh = fit_springpot(fresh)
    fit_aged = fit_springpot(aged)
    difference = fit_aged.alpha - fit_fresh.alpha
    spread = math.hypot(fit_fresh.sd_alpha, fit_aged.sd_alpha)
    z = difference / spread if spread > 0 else float("nan")
    # One-sided against H0: the exponent does not decrease.
    p_value = float(norm.cdf(z))
    return FalsifierResult(
        name="ageing_direction",
        passed=bool(difference < 0.0 and p_value < level),
        statistic=float(z),
        p_value=p_value,
        level=level,
        headline=(
            f"alpha {fit_fresh.alpha:.4f} -> {fit_aged.alpha:.4f} on ageing "
            f"(predicted direction: down)"
        ),
        detail={
            "alpha_fresh": float(fit_fresh.alpha),
            "sd_alpha_fresh": float(fit_fresh.sd_alpha),
            "alpha_aged": float(fit_aged.alpha),
            "sd_alpha_aged": float(fit_aged.sd_alpha),
            "difference": float(difference),
            "z": float(z),
            "predicted_sign": "negative",
            "observed_sign": "negative" if difference < 0 else "positive",
            "direction_as_predicted": bool(difference < 0),
        },
    )


__all__ = [
    "FalsifierResult",
    "ShiftEstimate",
    "phase_prediction_test",
    "predictive_band_test",
    "magnitude_fit_ensemble",
    "kramers_kronig_test",
    "kramers_kronig_test_2s2p1d",
    "kramers_kronig_band_test_2s2p1d",
    "creep_band_test_2s2p1d",
    "creep_interconversion_test",
    "van_gurp_palmen_test",
    "tts_shift_consistency",
    "ageing_direction_test",
    "estimate_shift_factors",
    "phase_uncertainty_deg",
    "local_log_slope",
    "DEFAULT_LEVEL",
]
