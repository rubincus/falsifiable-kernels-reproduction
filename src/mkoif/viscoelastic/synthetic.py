"""Reproducible synthetic materials, protocols and instrument artefacts.

These are *instruments*, not measurements.  Every object here is generated from
a declared model with a declared seed, and the generated CSV files carry a
``source: synthetic`` header so that no downstream table can quietly present
them as laboratory data.

The reference binder's *shape* is a published fit to a real penetration-grade
70/100 bitumen (see :data:`REFERENCE_BINDER`); its modulus and time scales, and
every other material here, are constructed.  Nothing in this module is a
measurement of any bitumen, and a simulated response built on someone else's
fitted parameters is still a simulation.

Drop real DSR master curves into ``data/`` and the same pipeline runs on them
unchanged -- that substitution is the point of the module boundary.
"""

from __future__ import annotations

import numpy as np

from .data import CreepCurve, IsothermSet, MasterCurve, master_curve_from_model
from .models import ParallelSum, PronySeries, Springpot, TwoS2P1D
from .spectra import dense_prony

# -- reference materials ----------------------------------------------------
#: Pure power-law binder: the springpot the case study is written around.
#: |G*| = 1 MPa at 10 rad/s with alpha = 0.6.
REFERENCE_SPRINGPOT = Springpot(V=1.0e6 / 10.0**0.6, alpha=0.6)

#: 2S2P1D binder: two parabolic (springpot) elements plus a dashpot.  It is a
#: power law only *locally*, which makes it the honest confounder for a
#: single-exponent reading.
#:
#: The four dimensionless parameters are a **published fit to a real bitumen**:
#: penetration-grade 70/100, Table 5 of Iwanski et al., *Materials* 14 (2021)
#: 2803, doi:10.3390/ma14112803 (open access, CC BY 4.0), fitted to DSR data at
#: 13/25/40/60 C over 0.1-10 Hz.  Using a published shape rather than invented
#: "typical" values costs nothing and makes the reference material citable.
#:
#: The two *scales* -- the glassy modulus and the characteristic time -- are set
#: to round values here instead of taken from the same table, for two reasons.
#: The table's modulus and time entries are not internally consistent with its
#: own zero-shear viscosity under the convention used in this package, and
#: nothing in this package depends on them: every quantity the case study
#: reports is invariant under changes of both, which
#: ``tests/test_synthetic_reference.py`` checks explicitly.  Only the shape
#: parameters carry information here, and only those are borrowed.
#:
#: The values below were read from the article's Table 5 through an automated
#: extraction; check them against the published PDF before the manuscript is
#: submitted.
REFERENCE_BINDER = TwoS2P1D(
    g_glassy=1.0e9,  # declared scale, not from the source
    k=0.28,
    h=0.56,
    delta=2.01,
    tau=1.0e-3,  # declared scale, not from the source
    beta=12.6,
    g_equilibrium=0.0,
)

#: Oxidised/aged binder: slower and more elastic.  Both parabolic exponents drop
#: and the characteristic time grows, which is the direction the ageing
#: falsifier predicts.  Unlike :data:`REFERENCE_BINDER` this is a *constructed*
#: ageing state, not a published fit: what is under test is the predicted
#: direction of the change, so the magnitude is ours to choose.
AGED_BINDER = TwoS2P1D(
    g_glassy=1.0e9,
    k=0.25,
    h=0.51,
    delta=2.01,
    tau=1.0e-1,
    beta=12.6,
    g_equilibrium=0.0,
)

#: Polymer-modified binder: base binder plus a slow elastic network branch (a
#: single Maxwell mode, corner at 1/20 rad/s).  The branch is negligible where
#: the base is stiff and dominates where it is soft -- the high-temperature
#: elastic plateau a modified binder is bought for.  Given its own activation
#: energy it makes the material thermorheologically complex by construction, so
#: it is the material on which falsifier 3 is *supposed* to fire.
MODIFIED_NETWORK_BRANCH = PronySeries(g=np.array([3.0e5]), tau=np.array([20.0]))
MODIFIED_BINDER = ParallelSum((REFERENCE_BINDER, MODIFIED_NETWORK_BRANCH))

#: Temperature ladder for the superposition test.  It reaches into the range
#: where the base binder is soft, which is the only place a network branch is
#: visible -- and therefore the only place the test has power.
TTS_TEMPERATURES_C = (25.0, 35.0, 45.0, 55.0, 65.0)

WLF_C1 = 19.0  # standard-form WLF constants; illustrative binder values
WLF_C2 = 92.0  # degrees C
REFERENCE_TEMPERATURE_C = 25.0


def wlf_log_shift(
    temperature_c: float,
    reference_c: float = REFERENCE_TEMPERATURE_C,
    c1: float = WLF_C1,
    c2: float = WLF_C2,
) -> float:
    """``log10 a_T = -C1 (T - T_ref) / (C2 + T - T_ref)``."""
    difference = temperature_c - reference_c
    return -c1 * difference / (c2 + difference)


def arrhenius_log_shift(
    temperature_c: float,
    reference_c: float = REFERENCE_TEMPERATURE_C,
    activation_kj_mol: float = 180.0,
) -> float:
    """Arrhenius shift, used for the *second* branch of the modified binder."""
    gas_constant = 8.314e-3  # kJ / (mol K)
    t_kelvin = temperature_c + 273.15
    t_ref_kelvin = reference_c + 273.15
    return (activation_kj_mol / (2.302585 * gas_constant)) * (1.0 / t_kelvin - 1.0 / t_ref_kelvin)


# -- protocols --------------------------------------------------------------
def oscillatory_measurement(
    model,
    omega: np.ndarray,
    rel_sigma: float = 0.02,
    rng: np.random.Generator | None = None,
    label: str = "synthetic",
    notes: str = "",
    reference_temperature_c: float | None = REFERENCE_TEMPERATURE_C,
) -> MasterCurve:
    """A DSR frequency sweep: exact model values plus multiplicative noise."""
    curve = master_curve_from_model(
        model,
        omega,
        rel_sigma=rel_sigma,
        label=label,
        source="synthetic",
        notes=notes,
        reference_temperature_c=reference_temperature_c,
    )
    return curve if rng is None else curve.with_noise(rng)


def creep_measurement(
    model,
    t: np.ndarray,
    omega_band: tuple[float, float],
    rel_sigma: float = 0.03,
    rng: np.random.Generator | None = None,
    label: str = "synthetic-creep",
) -> tuple[CreepCurve, float]:
    """A creep test on the same material, generated independently of any fit.

    Models without a closed-form ``J(t)`` are given a validated dense Prony
    representation first; the returned float is that representation's worst
    relative error on ``|G*|`` inside ``omega_band``, which the caller records.
    """
    t = np.asarray(t, dtype=float)
    if isinstance(model, Springpot):
        exact = model.creep(t)
        representation_error = 0.0
    else:
        prony, representation_error = dense_prony(
            model, omega_band[0], omega_band[1], modes_per_decade=6.0, pad_decades=5.0
        )
        exact = prony.creep(t)
    if rng is not None:
        factor = np.exp(rng.normal(0.0, rel_sigma, size=t.size) - 0.5 * rel_sigma**2)
        exact = exact * factor
    return (
        CreepCurve(
            t=t,
            compliance=exact,
            rel_sigma=np.full(t.size, rel_sigma),
            label=label,
            source="synthetic",
            temperature_c=REFERENCE_TEMPERATURE_C,
        ),
        float(representation_error),
    )


def isotherm_set(
    model,
    temperatures_c: tuple[float, ...],
    omega: np.ndarray,
    rel_sigma: float = 0.02,
    rng: np.random.Generator | None = None,
    label: str = "synthetic-isotherms",
    complex_branch: bool = False,
) -> IsothermSet:
    """Isotherms of one material, each measured over the same instrument window.

    With ``complex_branch=False`` every relaxation time carries the same WLF
    shift, so the isotherms are superposable by construction.  With
    ``complex_branch=True`` the network branch of the modified binder follows an
    Arrhenius law instead: the material is thermorheologically complex and the
    collapse must fail.
    """
    curves = []
    for temperature in temperatures_c:
        wlf = wlf_log_shift(temperature)
        if complex_branch:
            base, branch = model.branches
            shifted = ParallelSum(
                (base.shifted(wlf), branch.shifted(arrhenius_log_shift(temperature)))
            )
        else:
            shifted = model.shifted(wlf)
        curves.append(
            oscillatory_measurement(
                shifted,
                omega,
                rel_sigma=rel_sigma,
                rng=rng,
                label=f"{label}_T{temperature:+.1f}C",
                notes=f"isotherm at {temperature:.1f} C",
                reference_temperature_c=temperature,
            )
        )
    return IsothermSet(
        temperatures_c=tuple(float(t) for t in temperatures_c),
        curves=tuple(curves),
        label=label,
        source="synthetic",
    )


# -- instrument artefacts ---------------------------------------------------
def with_instrument_inertia(
    curve: MasterCurve,
    inertia: float | None = None,
    fraction_at_max: float | None = None,
) -> MasterCurve:
    """Add the ``-I w^2`` inertial contribution of a rotational rheometer.

    At high frequency the instrument's own angular inertia subtracts from the
    measured in-phase torque.  The contaminated curve is not the response of any
    passive material: fitting it without the non-negativity constraint returns a
    spectrum with negative weights, and that is a *detectable* A5 violation
    rather than a silent bias.

    Give either ``inertia`` in Pa s^2 (torque-normalised) or, more usefully for a
    sweep of severities, ``fraction_at_max``: the artefact then equals that
    fraction of ``|G*|`` at the highest measured frequency.
    """
    from dataclasses import replace

    if (inertia is None) == (fraction_at_max is None):
        raise ValueError("give exactly one of inertia, fraction_at_max")
    if fraction_at_max is not None:
        inertia = float(fraction_at_max * curve.magnitude[-1] / curve.omega[-1] ** 2)
    return replace(
        curve,
        g_prime=curve.g_prime - inertia * curve.omega**2,
        notes=(curve.notes + f" | instrument inertia {inertia:.3g} Pa s^2").strip(" |"),
    )


def with_digitisation_error(
    curve: MasterCurve, rng: np.random.Generator, rel_error: float = 0.03
) -> MasterCurve:
    """Extra error of the size incurred by digitising a published figure."""
    return curve.with_noise(rng, rel_sigma=rel_error)


__all__ = [
    "REFERENCE_SPRINGPOT",
    "REFERENCE_BINDER",
    "AGED_BINDER",
    "MODIFIED_BINDER",
    "MODIFIED_NETWORK_BRANCH",
    "REFERENCE_TEMPERATURE_C",
    "TTS_TEMPERATURES_C",
    "WLF_C1",
    "WLF_C2",
    "wlf_log_shift",
    "arrhenius_log_shift",
    "oscillatory_measurement",
    "creep_measurement",
    "isotherm_set",
    "with_instrument_inertia",
    "with_digitisation_error",
]
