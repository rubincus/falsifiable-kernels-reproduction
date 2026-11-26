"""Master curves, creep curves and isotherm sets: containers and CSV I/O.

The pipeline reads a *master curve* -- the object a DSR laboratory actually
produces after time-temperature superposition -- and never anything less
explicit.  Column names are checked, units are declared in the file header, and
every derived quantity (bandwidth, points per decade, phase angle) is computed
here so that a study cannot silently disagree with the data it reports.

Accepted CSV columns (case-insensitive, extra columns preserved as metadata):

* frequency: ``omega_rad_s`` or ``freq_hz``
* moduli:    ``g_prime_pa`` and ``g_double_prime_pa``; or ``g_star_pa`` and
             ``delta_deg``
* optional:  ``temperature_c``, ``rel_sigma`` (per-point relative uncertainty)

See ``docs/DATA_FORMATS.md`` for the full specification and a worked example.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

DEFAULT_REL_SIGMA = 0.02  # 2 %: typical DSR repeatability on |G*|

_FREQ_KEYS = ("omega_rad_s", "omega", "freq_hz", "frequency_hz", "f_hz")
_ALIASES = {
    "g'": "g_prime_pa",
    "gprime": "g_prime_pa",
    "g_prime": "g_prime_pa",
    "storage_pa": "g_prime_pa",
    'g"': "g_double_prime_pa",
    "gdoubleprime": "g_double_prime_pa",
    "g_double_prime": "g_double_prime_pa",
    "loss_pa": "g_double_prime_pa",
    "g_star_pa": "g_star_pa",
    "gstar_pa": "g_star_pa",
    "abs_gstar_pa": "g_star_pa",
    "delta_deg": "delta_deg",
    "phase_deg": "delta_deg",
    "temperature_c": "temperature_c",
    "temp_c": "temperature_c",
    "rel_sigma": "rel_sigma",
}


@dataclass(frozen=True)
class MasterCurve:
    """Oscillatory shear data on a single (already superposed) frequency axis."""

    omega: np.ndarray
    g_prime: np.ndarray
    g_double_prime: np.ndarray
    rel_sigma: np.ndarray
    label: str = "unnamed"
    source: str = "unspecified"
    reference_temperature_c: float | None = None
    notes: str = ""
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        omega = np.atleast_1d(np.asarray(self.omega, dtype=float))
        raw = {
            "omega": omega,
            "g_prime": np.atleast_1d(np.asarray(self.g_prime, dtype=float)),
            "g_double_prime": np.atleast_1d(np.asarray(self.g_double_prime, dtype=float)),
            "rel_sigma": np.broadcast_to(
                np.asarray(self.rel_sigma, dtype=float), omega.shape
            ).copy(),
        }
        if len({array.size for array in raw.values()}) != 1:
            sizes = {key: array.size for key, array in raw.items()}
            raise ValueError(f"master curve columns have inconsistent lengths: {sizes}")
        order = np.argsort(omega)
        arrays = {key: array[order] for key, array in raw.items()}
        if arrays["omega"].size < 3:
            raise ValueError("a master curve needs at least three frequencies")
        if np.any(arrays["omega"] <= 0.0):
            raise ValueError("angular frequencies must be positive")
        if np.any(arrays["rel_sigma"] <= 0.0):
            raise ValueError("relative uncertainties must be positive")
        for key, value in arrays.items():
            object.__setattr__(self, key, value)

    # -- derived quantities -------------------------------------------------
    @property
    def size(self) -> int:
        return int(self.omega.size)

    @property
    def magnitude(self) -> np.ndarray:
        return np.hypot(self.g_prime, self.g_double_prime)

    @property
    def delta_deg(self) -> np.ndarray:
        return np.degrees(np.arctan2(self.g_double_prime, self.g_prime))

    @property
    def sigma_g_prime(self) -> np.ndarray:
        return self.rel_sigma * np.abs(self.g_prime)

    @property
    def sigma_g_double_prime(self) -> np.ndarray:
        return self.rel_sigma * np.abs(self.g_double_prime)

    @property
    def bandwidth_decades(self) -> float:
        return float(np.log10(self.omega[-1] / self.omega[0]))

    @property
    def points_per_decade(self) -> float:
        span = self.bandwidth_decades
        return float(self.size / span) if span > 0 else float("inf")

    @property
    def omega_ref(self) -> float:
        """Geometric centre of the band: the A1-safe pivot frequency."""
        return float(math.sqrt(self.omega[0] * self.omega[-1]))

    # -- transformations ----------------------------------------------------
    def band(self, lo: float, hi: float) -> "MasterCurve":
        """Sub-curve with ``lo <= omega <= hi``."""
        mask = (self.omega >= lo) & (self.omega <= hi)
        if np.count_nonzero(mask) < 3:
            raise ValueError(f"band [{lo:g},{hi:g}] rad/s keeps fewer than three points")
        return replace(
            self,
            omega=self.omega[mask],
            g_prime=self.g_prime[mask],
            g_double_prime=self.g_double_prime[mask],
            rel_sigma=self.rel_sigma[mask],
            notes=(self.notes + f" | band {lo:.4g}-{hi:.4g} rad/s").strip(" |"),
        )

    def centred_band(self, decades: float) -> "MasterCurve":
        """Sub-curve of ``decades`` decades centred on :attr:`omega_ref`."""
        if decades <= 0.0:
            raise ValueError("bandwidth must be positive")
        if decades >= self.bandwidth_decades:
            return self
        centre = self.omega_ref
        half = 10.0 ** (decades / 2.0)
        return self.band(centre / half, centre * half)

    def with_noise(self, rng: np.random.Generator, rel_sigma: float | None = None) -> "MasterCurve":
        """Multiplicative log-normal measurement noise, as a DSR repeat would give."""
        scale = self.rel_sigma if rel_sigma is None else np.full(self.size, rel_sigma)
        factor_p = np.exp(rng.normal(0.0, scale) - 0.5 * scale**2)
        factor_pp = np.exp(rng.normal(0.0, scale) - 0.5 * scale**2)
        return replace(
            self,
            g_prime=self.g_prime * factor_p,
            g_double_prime=self.g_double_prime * factor_pp,
            rel_sigma=scale,
        )

    def with_correlated_noise(
        self,
        rng: np.random.Generator,
        correlation_decades: float,
        rel_sigma: float | None = None,
        shared_between_channels: float = 0.5,
    ) -> "MasterCurve":
        """Multiplicative noise correlated along the frequency axis.

        :meth:`with_noise` draws every point independently, which is what every
        calibration in this package assumes.  A real sweep does not behave that
        way: thermal drift, gap setting and the shift factors used to build a
        master curve all impose errors that vary smoothly with frequency.  This
        generates the pessimistic alternative -- an Ornstein-Uhlenbeck process in
        ``log10 omega`` with the given correlation length, plus a component
        shared between the storage and loss channels, since a geometry or
        temperature error moves both together.

        Total variance matches :meth:`with_noise` exactly, so the two differ only
        in the *structure* of the error and any change in a rejection rate is
        attributable to correlation alone.
        """
        if correlation_decades <= 0.0:
            return self.with_noise(rng, rel_sigma)
        scale = self.rel_sigma if rel_sigma is None else np.full(self.size, rel_sigma)
        decades = np.log10(self.omega)

        def series() -> np.ndarray:
            values = np.empty(self.size)
            values[0] = rng.normal()
            for index in range(1, self.size):
                phi = math.exp(-(decades[index] - decades[index - 1]) / correlation_decades)
                values[index] = phi * values[index - 1] + math.sqrt(1.0 - phi * phi) * rng.normal()
            return values

        common = series()
        weight = math.sqrt(max(min(shared_between_channels, 1.0), 0.0))
        residual = math.sqrt(1.0 - weight * weight)
        noise_p = weight * common + residual * series()
        noise_pp = weight * common + residual * series()
        return replace(
            self,
            g_prime=self.g_prime * np.exp(scale * noise_p - 0.5 * scale**2),
            g_double_prime=self.g_double_prime * np.exp(scale * noise_pp - 0.5 * scale**2),
            rel_sigma=scale,
        )

    # -- I/O ----------------------------------------------------------------
    def to_csv(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            handle.write(f"# label: {self.label}\n")
            handle.write(f"# source: {self.source}\n")
            if self.reference_temperature_c is not None:
                handle.write(f"# reference_temperature_c: {self.reference_temperature_c}\n")
            if self.notes:
                handle.write(f"# notes: {self.notes}\n")
            handle.write("# units: omega [rad/s], moduli [Pa], rel_sigma [-]\n")
            # LF explicitly: these files are committed, and a platform-dependent
            # line ending would make a regenerated dataset look modified.
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["omega_rad_s", "g_prime_pa", "g_double_prime_pa", "rel_sigma"])
            for row in zip(self.omega, self.g_prime, self.g_double_prime, self.rel_sigma):
                writer.writerow([f"{value:.8e}" for value in row])
        return path

    @classmethod
    def from_csv(cls, path: Path | str, label: str | None = None) -> "MasterCurve":
        path = Path(path)
        header, rows = _read_csv(path)
        columns = _columns(header, rows)
        omega = _frequency_column(columns)
        if "g_prime_pa" in columns and "g_double_prime_pa" in columns:
            g_prime = columns["g_prime_pa"]
            g_double_prime = columns["g_double_prime_pa"]
        elif "g_star_pa" in columns and "delta_deg" in columns:
            magnitude = columns["g_star_pa"]
            delta = np.radians(columns["delta_deg"])
            g_prime = magnitude * np.cos(delta)
            g_double_prime = magnitude * np.sin(delta)
        else:
            raise ValueError(
                f"{path.name}: need (g_prime_pa, g_double_prime_pa) or (g_star_pa, delta_deg); "
                f"found {sorted(columns)}"
            )
        rel_sigma = columns.get("rel_sigma", np.full(omega.size, DEFAULT_REL_SIGMA))
        meta = _parse_header(header)
        temperature = meta.pop("reference_temperature_c", None)
        return cls(
            omega=omega,
            g_prime=g_prime,
            g_double_prime=g_double_prime,
            rel_sigma=rel_sigma,
            label=label or meta.pop("label", path.stem),
            source=meta.pop("source", str(path)),
            reference_temperature_c=float(temperature) if temperature is not None else None,
            notes=meta.pop("notes", ""),
            metadata=meta,
        )

    def summary(self) -> dict:
        """The provenance block every study copies into its JSON output."""
        return {
            "label": self.label,
            "source": self.source,
            "n_points": self.size,
            "omega_min_rad_s": float(self.omega[0]),
            "omega_max_rad_s": float(self.omega[-1]),
            "bandwidth_decades": round(self.bandwidth_decades, 4),
            "points_per_decade": round(self.points_per_decade, 3),
            "reference_temperature_c": self.reference_temperature_c,
            "median_rel_sigma": round(float(np.median(self.rel_sigma)), 5),
            "delta_min_deg": round(float(self.delta_deg.min()), 3),
            "delta_max_deg": round(float(self.delta_deg.max()), 3),
            "notes": self.notes,
        }


@dataclass(frozen=True)
class CreepCurve:
    """Creep compliance ``J(t)`` from a separate, non-oscillatory test."""

    t: np.ndarray
    compliance: np.ndarray
    rel_sigma: np.ndarray
    label: str = "unnamed"
    source: str = "unspecified"
    temperature_c: float | None = None

    def __post_init__(self) -> None:
        t = np.asarray(self.t, dtype=float)
        order = np.argsort(t)
        object.__setattr__(self, "t", t[order])
        object.__setattr__(self, "compliance", np.asarray(self.compliance, dtype=float)[order])
        object.__setattr__(
            self,
            "rel_sigma",
            np.broadcast_to(np.asarray(self.rel_sigma, dtype=float), t.shape)[order].copy(),
        )
        if np.any(self.t <= 0.0):
            raise ValueError("creep times must be positive")

    def to_csv(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            handle.write(f"# label: {self.label}\n# source: {self.source}\n")
            handle.write("# units: t [s], compliance [1/Pa]\n")
            # LF explicitly: these files are committed, and a platform-dependent
            # line ending would make a regenerated dataset look modified.
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["t_s", "j_per_pa", "rel_sigma"])
            for row in zip(self.t, self.compliance, self.rel_sigma):
                writer.writerow([f"{value:.8e}" for value in row])
        return path

    @classmethod
    def from_csv(cls, path: Path | str, label: str | None = None) -> "CreepCurve":
        path = Path(path)
        header, rows = _read_csv(path)
        columns = _columns(header, rows, aliases={"t_s": "t_s", "time_s": "t_s", "j_per_pa": "j_per_pa", "compliance": "j_per_pa"})
        meta = _parse_header(header)
        return cls(
            t=columns["t_s"],
            compliance=columns["j_per_pa"],
            rel_sigma=columns.get("rel_sigma", np.full(columns["t_s"].size, DEFAULT_REL_SIGMA)),
            label=label or meta.get("label", path.stem),
            source=meta.get("source", str(path)),
        )

    def summary(self) -> dict:
        return {
            "label": self.label,
            "source": self.source,
            "n_points": int(self.t.size),
            "t_min_s": float(self.t[0]),
            "t_max_s": float(self.t[-1]),
            "decades": round(float(np.log10(self.t[-1] / self.t[0])), 3),
        }


@dataclass(frozen=True)
class IsothermSet:
    """Unshifted isotherms, the raw material of a time-temperature superposition."""

    temperatures_c: tuple[float, ...]
    curves: tuple[MasterCurve, ...]
    label: str = "unnamed"
    source: str = "unspecified"

    def __post_init__(self) -> None:
        if len(self.temperatures_c) != len(self.curves):
            raise ValueError("temperature list and curve list differ in length")
        if len(self.curves) < 2:
            raise ValueError("time-temperature superposition needs at least two isotherms")

    def to_directory(self, directory: Path | str) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for temperature, curve in zip(self.temperatures_c, self.curves):
            curve.to_csv(directory / f"{self.label}_T{temperature:+06.1f}C.csv")
        return directory

    @classmethod
    def from_directory(cls, directory: Path | str, label: str | None = None) -> "IsothermSet":
        directory = Path(directory)
        paths = sorted(directory.glob("*.csv"))
        if not paths:
            raise FileNotFoundError(f"no isotherm CSV files in {directory}")
        curves, temperatures = [], []
        for path in paths:
            curve = MasterCurve.from_csv(path)
            if curve.reference_temperature_c is None:
                raise ValueError(f"{path.name}: isotherm files must declare reference_temperature_c")
            curves.append(curve)
            temperatures.append(curve.reference_temperature_c)
        order = np.argsort(temperatures)
        return cls(
            temperatures_c=tuple(float(temperatures[i]) for i in order),
            curves=tuple(curves[i] for i in order),
            label=label or directory.name,
            source=str(directory),
        )


# -- CSV helpers ------------------------------------------------------------
def _read_csv(path: Path) -> tuple[list[str], list[list[str]]]:
    header: list[str] = []
    data: list[list[str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                header.append(stripped.lstrip("# ").rstrip())
                continue
            data.append(next(csv.reader([line])))
    if len(data) < 2:
        raise ValueError(f"{path.name}: no data rows found")
    return header, data


def _parse_header(header: list[str]) -> dict:
    meta = {}
    for line in header:
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip().lower().replace(" ", "_")] = value.strip()
    return meta


def _columns(
    header: list[str], rows: list[list[str]], aliases: dict[str, str] | None = None
) -> dict[str, np.ndarray]:
    lookup = dict(_ALIASES)
    if aliases:
        lookup.update(aliases)
    names = [name.strip().lower().replace(" ", "_") for name in rows[0]]
    names = [lookup.get(name, name) for name in names]
    values = np.array(
        [[float(cell) if cell.strip() else np.nan for cell in row] for row in rows[1:]],
        dtype=float,
    )
    if values.shape[1] != len(names):
        raise ValueError(f"header has {len(names)} columns, data rows have {values.shape[1]}")
    return {name: values[:, index] for index, name in enumerate(names)}


def _frequency_column(columns: dict[str, np.ndarray]) -> np.ndarray:
    for key in _FREQ_KEYS:
        if key in columns:
            values = columns[key]
            if key in ("freq_hz", "frequency_hz", "f_hz"):
                return 2.0 * math.pi * values
            return values
    raise ValueError(f"no frequency column; expected one of {_FREQ_KEYS}, found {sorted(columns)}")


def master_curve_from_model(
    model,
    omega: np.ndarray,
    rel_sigma: float = DEFAULT_REL_SIGMA,
    label: str = "model",
    source: str = "synthetic",
    notes: str = "",
    reference_temperature_c: float | None = None,
) -> MasterCurve:
    """Noise-free master curve sampled from a model (the truth, before noise)."""
    gstar = model.gstar(np.asarray(omega, dtype=float))
    return MasterCurve(
        omega=np.asarray(omega, dtype=float),
        g_prime=np.real(gstar),
        g_double_prime=np.imag(gstar),
        rel_sigma=np.full(np.size(omega), rel_sigma),
        label=label,
        source=source,
        notes=notes,
        reference_temperature_c=reference_temperature_c,
    )


def log_spaced_omega(decades: float, per_decade: int, omega_centre: float = 1.0) -> np.ndarray:
    """``per_decade`` points per decade over ``decades`` centred on ``omega_centre``."""
    half = 10.0 ** (decades / 2.0)
    count = max(int(round(decades * per_decade)) + 1, 3)
    return np.geomspace(omega_centre / half, omega_centre * half, count)


__all__ = [
    "MasterCurve",
    "CreepCurve",
    "IsothermSet",
    "master_curve_from_model",
    "log_spaced_omega",
    "DEFAULT_REL_SIGMA",
]
