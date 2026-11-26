"""Linear viscoelastic operators: springpot, fractional Maxwell, 2S2P1D, Prony.

Sign and Fourier conventions (declared once, used everywhere -- this is the A2
"declare the operator" requirement in practice):

* Complex modulus ``G*(w) = G'(w) + i G''(w)`` with the ``exp(+i w t)``
  convention, so a springpot is ``G*(w) = V (i w)^a``.
* Relaxation modulus ``G(t)`` is the stress response to a unit strain step;
  creep compliance ``J(t)`` the strain response to a unit stress step.  They are
  linked by the Volterra identity ``int_0^t G(t-s) J(s) ds = t`` (see
  :func:`mkoif.viscoelastic.interconversion.creep_from_relaxation`).
* Units are SI: ``w`` in rad/s, moduli in Pa, ``V`` in Pa s^a.  The a-dependent
  unit of ``V`` is exactly the A1 problem the pivot parametrisation
  ``(a, |G*|(w_ref))`` removes; see :mod:`mkoif.viscoelastic.fitting`.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

ArrayLike = np.ndarray | float


class LinearViscoelasticModel(ABC):
    """A linear viscoelastic operator, defined by its complex modulus."""

    @abstractmethod
    def gstar(self, omega: ArrayLike) -> np.ndarray:
        """Complex modulus at angular frequencies ``omega`` (rad/s)."""

    def storage(self, omega: ArrayLike) -> np.ndarray:
        return np.real(self.gstar(omega))

    def loss(self, omega: ArrayLike) -> np.ndarray:
        return np.imag(self.gstar(omega))

    def magnitude(self, omega: ArrayLike) -> np.ndarray:
        return np.abs(self.gstar(omega))

    def phase_deg(self, omega: ArrayLike) -> np.ndarray:
        """Phase angle delta in degrees."""
        g = self.gstar(omega)
        return np.degrees(np.arctan2(np.imag(g), np.real(g)))

    def local_slope(self, omega: ArrayLike, rel_step: float = 1e-3) -> np.ndarray:
        """d log|G*| / d log w, evaluated by a centred difference in log w."""
        omega = np.asarray(omega, dtype=float)
        hi = self.magnitude(omega * (1.0 + rel_step))
        lo = self.magnitude(omega * (1.0 - rel_step))
        return (np.log(hi) - np.log(lo)) / (np.log1p(rel_step) - np.log1p(-rel_step))


@dataclass(frozen=True)
class Springpot(LinearViscoelasticModel):
    """Scott-Blair element: ``sigma = V d^a eps / d t^a``.

    ``G*(w) = V (i w)^a``; the phase angle is the constant ``a pi / 2`` and the
    relaxation spectrum is the power law ``rho(l) = V sin(pi a) l^(a-1) / pi``.
    """

    V: float
    alpha: float

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"springpot exponent must lie in (0,1), got {self.alpha}")
        if self.V <= 0.0:
            raise ValueError(f"quasi-modulus V must be positive, got {self.V}")

    def gstar(self, omega: ArrayLike) -> np.ndarray:
        omega = np.asarray(omega, dtype=float)
        return self.V * (1j * omega) ** self.alpha

    def relaxation(self, t: ArrayLike) -> np.ndarray:
        """``G(t) = V t^-a / Gamma(1-a)``."""
        t = np.asarray(t, dtype=float)
        return self.V * t ** (-self.alpha) / math.gamma(1.0 - self.alpha)

    def creep(self, t: ArrayLike) -> np.ndarray:
        """``J(t) = t^a / (V Gamma(1+a))``."""
        t = np.asarray(t, dtype=float)
        return t**self.alpha / (self.V * math.gamma(1.0 + self.alpha))

    def spectrum(self, lam: ArrayLike) -> np.ndarray:
        """Continuous relaxation-rate density in ``G(t) = int rho(l) e^(-l t) dl``."""
        lam = np.asarray(lam, dtype=float)
        return self.V * math.sin(math.pi * self.alpha) * lam ** (self.alpha - 1.0) / math.pi

    @property
    def delta_deg(self) -> float:
        """Frequency-independent phase angle, in degrees."""
        return 90.0 * self.alpha

    def magnitude_at(self, omega_ref: float) -> float:
        """Pivot amplitude ``|G*|(w_ref) = V w_ref^a``."""
        return self.V * omega_ref**self.alpha

    @classmethod
    def from_pivot(cls, alpha: float, log_magnitude_ref: float, omega_ref: float) -> "Springpot":
        """Build from the A1-safe coordinates ``(a, log|G*|(w_ref))``."""
        return cls(V=math.exp(log_magnitude_ref - alpha * math.log(omega_ref)), alpha=alpha)

    def shifted(self, log_a_t: float) -> "Springpot":
        """The same material at another temperature: ``G*_T(w) = G*_ref(w a_T)``."""
        return Springpot(V=self.V * (10.0**log_a_t) ** self.alpha, alpha=self.alpha)


@dataclass(frozen=True)
class FractionalMaxwell(LinearViscoelasticModel):
    """Two springpots in series: ``1/G* = 1/(V1 (iw)^a) + 1/(V2 (iw)^b)``.

    With ``b = 1`` the second element is a dashpot (fractional Maxwell liquid);
    with ``b -> 0`` it is a spring.  The model crosses over between two power
    laws, which is the minimal way a single-``a`` reading can fail.
    """

    V1: float
    alpha: float
    V2: float
    beta: float

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha <= 1.0 or not 0.0 <= self.beta <= 1.0:
            raise ValueError("fractional Maxwell exponents must lie in [0,1]")
        if self.alpha <= self.beta:
            raise ValueError("convention: alpha > beta (element 1 is the stiffer power law)")

    def gstar(self, omega: ArrayLike) -> np.ndarray:
        omega = np.asarray(omega, dtype=float)
        s = 1j * omega
        g1 = self.V1 * s**self.alpha
        g2 = self.V2 * s**self.beta
        return g1 * g2 / (g1 + g2)


@dataclass(frozen=True)
class TwoS2P1D(LinearViscoelasticModel):
    """The 2S2P1D binder/mixture model (two springs, two parabolic elements, one dashpot).

    ``G*(w) = G_e + (G_g - G_e) / (1 + d (i w tau)^-k + (i w tau)^-h + (i w tau beta)^-1)``

    The two "parabolic elements" are springpots with exponents ``k < h``, so the
    standard pavement model is already a fractional operator -- the bridge the
    case study makes explicit.  ``G_e = 0`` gives the binder limit (Newtonian
    liquid at low frequency with viscosity ``G_g beta tau``).
    """

    g_glassy: float
    k: float
    h: float
    delta: float
    tau: float
    beta: float
    g_equilibrium: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 < self.k < self.h < 1.0:
            raise ValueError("2S2P1D requires 0 < k < h < 1")
        if min(self.delta, self.tau, self.beta, self.g_glassy) <= 0.0:
            raise ValueError("delta, tau, beta and the glassy modulus must be positive")
        if self.g_equilibrium >= self.g_glassy or self.g_equilibrium < 0.0:
            raise ValueError("0 <= g_equilibrium < g_glassy")

    def gstar(self, omega: ArrayLike) -> np.ndarray:
        omega = np.asarray(omega, dtype=float)
        x = 1j * omega * self.tau
        denominator = (
            1.0
            + self.delta * x ** (-self.k)
            + x ** (-self.h)
            + (self.beta * x) ** (-1.0)
        )
        return self.g_equilibrium + (self.g_glassy - self.g_equilibrium) / denominator

    @property
    def newtonian_viscosity(self) -> float:
        """Zero-shear viscosity implied by the dashpot, Pa s."""
        return (self.g_glassy - self.g_equilibrium) * self.beta * self.tau

    def shifted(self, log_a_t: float) -> "TwoS2P1D":
        """The same material at another temperature: only ``tau`` moves (TTS)."""
        return TwoS2P1D(
            g_glassy=self.g_glassy,
            k=self.k,
            h=self.h,
            delta=self.delta,
            tau=self.tau * 10.0**log_a_t,
            beta=self.beta,
            g_equilibrium=self.g_equilibrium,
        )


@dataclass(frozen=True)
class PronySeries(LinearViscoelasticModel):
    """Discrete Maxwell (Prony) spectrum with non-negative weights.

    ``G(t) = g_e + sum_i g_i exp(-t / tau_i)``, i.e. the A5-admissible class:
    non-negative weights make ``G`` completely monotone, hence a legitimate
    relaxation modulus for a passive material.
    """

    g: np.ndarray
    tau: np.ndarray
    g_equilibrium: float = 0.0

    def __post_init__(self) -> None:
        g = np.atleast_1d(np.asarray(self.g, dtype=float))
        tau = np.atleast_1d(np.asarray(self.tau, dtype=float))
        if g.shape != tau.shape:
            raise ValueError(f"weights and times differ in shape: {g.shape} vs {tau.shape}")
        if np.any(tau <= 0.0):
            raise ValueError("relaxation times must be positive")
        object.__setattr__(self, "g", g)
        object.__setattr__(self, "tau", tau)

    @property
    def n_modes(self) -> int:
        return int(self.g.size)

    @property
    def is_admissible(self) -> bool:
        """A5: all weights non-negative (equivalently, ``G`` completely monotone)."""
        return bool(np.all(self.g >= 0.0) and self.g_equilibrium >= 0.0)

    @property
    def negative_weight_fraction(self) -> float:
        """Share of the total spectral weight carried by negative modes."""
        total = float(np.sum(np.abs(self.g)))
        if total == 0.0:
            return 0.0
        return float(np.sum(np.abs(self.g[self.g < 0.0])) / total)

    def gstar(self, omega: ArrayLike) -> np.ndarray:
        omega = np.asarray(omega, dtype=float)
        x = 1j * omega[..., None] * self.tau
        return self.g_equilibrium + np.sum(self.g * x / (1.0 + x), axis=-1)

    def relaxation(self, t: ArrayLike) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return self.g_equilibrium + np.sum(self.g * np.exp(-t[..., None] / self.tau), axis=-1)

    def relaxation_derivative(self, t: ArrayLike) -> np.ndarray:
        """``dG/dt``, analytic -- keeps the interconversion solver derivative-free."""
        t = np.asarray(t, dtype=float)
        return -np.sum((self.g / self.tau) * np.exp(-t[..., None] / self.tau), axis=-1)

    def shifted(self, log_a_t: float) -> "PronySeries":
        """The same material at another temperature: every ``tau`` scales alike."""
        return PronySeries(
            g=self.g.copy(),
            tau=self.tau * 10.0**log_a_t,
            g_equilibrium=self.g_equilibrium,
        )

    def creep(self, t: ArrayLike, per_decade: int = 40) -> np.ndarray:
        """Creep compliance obtained by exact interconversion of ``G(t)``."""
        from .interconversion import creep_from_prony

        return creep_from_prony(
            self.g,
            self.tau,
            np.asarray(t, dtype=float),
            g_equilibrium=self.g_equilibrium,
            per_decade=per_decade,
        )


@dataclass(frozen=True)
class HuetSayegh(LinearViscoelasticModel):
    """2S2P1D without the dashpot: the same two parabolic elements, no flow.

    ``G*(w) = G_e + (G_g - G_e) / (1 + d (i w tau)^-k + (i w tau)^-h)``

    The difference from :class:`TwoS2P1D` is confined to the low-frequency end.
    Without an equilibrium modulus both moduli vanish as the frequency does, so
    the distinction is not solid-versus-liquid but the *rate*: 2S2P1D reaches
    the Newtonian slope of 1 and therefore a finite zero-shear viscosity
    ``eta_0 = G_g beta tau``, while this model falls as ``omega^h`` and its
    zero-shear viscosity diverges.  A finite ``eta_0`` is a specified binder
    property, so the choice between the two is a claim about the material, not
    about curve shape -- and over a narrow window it is invisible.  How many
    decades it takes to see is the sort of question the protocol should answer,
    and the models being nested (``beta -> infinity``) makes the comparison
    clean.
    """

    g_glassy: float
    k: float
    h: float
    delta: float
    tau: float
    g_equilibrium: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 < self.k < self.h < 1.0:
            raise ValueError("Huet-Sayegh requires 0 < k < h < 1")
        if min(self.delta, self.tau, self.g_glassy) <= 0.0:
            raise ValueError("delta, tau and the glassy modulus must be positive")
        if self.g_equilibrium >= self.g_glassy or self.g_equilibrium < 0.0:
            raise ValueError("0 <= g_equilibrium < g_glassy")

    def gstar(self, omega: ArrayLike) -> np.ndarray:
        omega = np.asarray(omega, dtype=float)
        x = 1j * omega * self.tau
        denominator = 1.0 + self.delta * x ** (-self.k) + x ** (-self.h)
        return self.g_equilibrium + (self.g_glassy - self.g_equilibrium) / denominator

    def shifted(self, log_a_t: float) -> "HuetSayegh":
        return HuetSayegh(
            g_glassy=self.g_glassy,
            k=self.k,
            h=self.h,
            delta=self.delta,
            tau=self.tau * 10.0**log_a_t,
            g_equilibrium=self.g_equilibrium,
        )


@dataclass(frozen=True)
class HavriliakNegami(LinearViscoelasticModel):
    """``G*(w) = G_g - (G_g - G_e) / [1 + (i w tau)^a]^b``, with ``0 < a, ab <= 1``.

    The relaxation function of this response is a Prabhakar (three-parameter
    Mittag-Leffler) function, so it is a fractional operator that is *derived*
    rather than posited -- which is why the review singles it out.  Its two
    shape parameters make it the most economical member of the catalogue, and
    the interesting question is not whether it fits but whether a measured band
    can separate it from the four-parameter model the pavement field uses.
    """

    g_glassy: float
    alpha: float
    beta: float
    tau: float
    g_equilibrium: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError("Havriliak-Negami requires 0 < alpha <= 1")
        if not 0.0 < self.beta <= 1.0 or self.alpha * self.beta > 1.0:
            raise ValueError("Havriliak-Negami requires 0 < beta <= 1 and alpha*beta <= 1")
        if min(self.tau, self.g_glassy) <= 0.0:
            raise ValueError("tau and the glassy modulus must be positive")
        if self.g_equilibrium >= self.g_glassy or self.g_equilibrium < 0.0:
            raise ValueError("0 <= g_equilibrium < g_glassy")

    def gstar(self, omega: ArrayLike) -> np.ndarray:
        omega = np.asarray(omega, dtype=float)
        x = 1j * omega * self.tau
        return self.g_glassy - (self.g_glassy - self.g_equilibrium) / (1.0 + x**self.alpha) ** self.beta

    def shifted(self, log_a_t: float) -> "HavriliakNegami":
        return HavriliakNegami(
            g_glassy=self.g_glassy,
            alpha=self.alpha,
            beta=self.beta,
            tau=self.tau * 10.0**log_a_t,
            g_equilibrium=self.g_equilibrium,
        )


@dataclass(frozen=True)
class ParallelSum(LinearViscoelasticModel):
    """Branches in parallel: ``G* = sum_j G*_j``.

    Used to build a polymer-modified binder as a base 2S2P1D plus a slow
    network branch.  When the two branches shift differently with temperature
    the material is thermorheologically complex, and time-temperature
    superposition -- falsifier 3 -- is supposed to detect exactly that.
    """

    branches: tuple[LinearViscoelasticModel, ...]

    def gstar(self, omega: ArrayLike) -> np.ndarray:
        omega = np.asarray(omega, dtype=float)
        total = np.zeros(omega.shape, dtype=complex)
        for branch in self.branches:
            total = total + branch.gstar(omega)
        return total

    def shifted(self, log_a_t: float) -> "ParallelSum":
        return ParallelSum(tuple(branch.shifted(log_a_t) for branch in self.branches))


def design_matrix(omega: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Rows ``[G'; G'']`` of unit Maxwell modes; columns are the relaxation times.

    ``A @ g`` stacks the storage modulus above the loss modulus, so a
    non-negative least-squares solve on ``A`` is a non-negative spectrum fit.
    """
    omega = np.asarray(omega, dtype=float)
    tau = np.asarray(tau, dtype=float)
    wt = omega[:, None] * tau[None, :]
    wt2 = wt * wt
    storage = wt2 / (1.0 + wt2)
    loss = wt / (1.0 + wt2)
    return np.vstack([storage, loss])


__all__ = [
    "LinearViscoelasticModel",
    "Springpot",
    "FractionalMaxwell",
    "TwoS2P1D",
    "HuetSayegh",
    "HavriliakNegami",
    "PronySeries",
    "ParallelSum",
    "design_matrix",
]
