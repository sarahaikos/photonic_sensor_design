"""Manufacturing samples, correlated process noise, and estimated yield.

Each variation has a marginal distribution. Dependence between them is a
Gaussian copula: correlated standard normals are mapped through the inverse
marginal CDFs. When every marginal is normal this is an ordinary
multivariate normal, including the perfectly correlated case.

A sample named ``offset`` or ``bias`` moves the boundary. On a coupler,
``width`` and ``gap`` are extra microns added after that sidewall move.
Invalid samples (a gap that closed, a polygon that inverted) fail the
yield count and are not sent to the solver.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.stats import norm, truncnorm

from geometry_bias import CouplerSection, apply_boundary_offset, detect_invalid


_OFFSET_NAMES = ("offset", "bias")
_COUPLER_NAMES = ("width", "gap")
_DISTRIBUTIONS = ("normal", "uniform", "lognormal", "truncnorm")


@dataclass(frozen=True)
class Variation:
    """One process variable.

    ``normal`` uses ``loc`` and ``scale`` as mean and standard deviation.
    ``uniform`` is flat on ``[low, high]``. ``lognormal`` draws
    ``exp(normal(loc, scale))``, so ``loc`` is the log-mean and the median
    is ``exp(loc)``. ``truncnorm`` is a normal restricted to ``[low, high]``.
    """

    name: str
    distribution: str
    loc: float = 0.0
    scale: float = 1.0
    low: float | None = None
    high: float | None = None


@dataclass(frozen=True)
class ProcessModel:
    variations: tuple[Variation, ...]
    correlation: np.ndarray | None = None
    seed: int | None = 0

    def __post_init__(self) -> None:
        variations = tuple(self.variations)
        if not variations:
            raise ValueError("at least one fabrication variation is required")
        names = [item.name for item in variations]
        if len(set(names)) != len(names):
            raise ValueError("variation names must be unique")
        for item in variations:
            _validate_variation(item)
        size = len(variations)
        if self.correlation is None:
            corr = np.eye(size)
        else:
            corr = np.array(self.correlation, dtype=float, copy=True)
        if corr.shape != (size, size):
            raise ValueError("correlation must be square and match the variations")
        if not np.allclose(corr, corr.T, atol=1e-8):
            raise ValueError("correlation must be symmetric")
        if not np.allclose(np.diag(corr), 1.0, atol=1e-6):
            raise ValueError("correlation diagonal must be 1")
        eigvals = np.linalg.eigvalsh(corr)
        if np.any(eigvals < -1e-8):
            raise ValueError("correlation must be positive semidefinite")
        object.__setattr__(self, "variations", variations)
        object.__setattr__(self, "correlation", corr)


@dataclass(frozen=True)
class SpecLimit:
    """A sample passes when ``minimum <= metric <= maximum``. Either bound may be omitted."""

    metric: str
    minimum: float | None = None
    maximum: float | None = None


@dataclass
class YieldReport:
    yield_fraction: float
    n: int
    n_pass: int
    n_invalid: int
    samples: np.ndarray
    names: tuple[str, ...]
    passed: np.ndarray


def _validate_variation(item: Variation) -> None:
    if item.distribution not in _DISTRIBUTIONS:
        raise ValueError(f"unsupported distribution {item.distribution!r}")
    if item.distribution == "uniform":
        if item.low is None or item.high is None or not item.high > item.low:
            raise ValueError("uniform requires low < high")
        return
    if not np.isfinite(item.scale) or item.scale <= 0.0:
        raise ValueError(f"{item.distribution} requires a positive scale")
    if item.distribution == "truncnorm":
        if item.low is None or item.high is None or not item.high > item.low:
            raise ValueError("truncnorm requires low < high")


def _inverse_cdf(item: Variation, uniforms: np.ndarray) -> np.ndarray:
    if item.distribution == "uniform":
        return item.low + (item.high - item.low) * uniforms
    if item.distribution == "lognormal":
        return np.exp(item.loc + item.scale * norm.ppf(uniforms))
    if item.distribution == "truncnorm":
        lower = (item.low - item.loc) / item.scale
        upper = (item.high - item.loc) / item.scale
        return truncnorm.ppf(uniforms, lower, upper, loc=item.loc, scale=item.scale)
    return item.loc + item.scale * norm.ppf(uniforms)


def _correlated_normals(correlation: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    eigvals, eigvecs = np.linalg.eigh(correlation)
    factor = eigvecs * np.sqrt(np.clip(eigvals, 0.0, None))
    return rng.standard_normal((n, correlation.shape[0])) @ factor.T


def manufacturing_samples(model: ProcessModel, n: int, *, rng: np.random.Generator | None = None) -> np.ndarray:
    """Draw an ``(n, k)`` sample matrix, columns in variation order.

    The same model seed reproduces the same draws. Pass ``rng`` to take
    over the generator and ignore the seed.
    """
    count = int(n)
    if count < 1:
        raise ValueError("n must be positive")
    generator = rng if rng is not None else np.random.default_rng(model.seed)
    latent = _correlated_normals(model.correlation, count, generator)
    if all(item.distribution == "normal" for item in model.variations):
        scales = np.array([item.scale for item in model.variations], dtype=float)
        locs = np.array([item.loc for item in model.variations], dtype=float)
        return locs + latent * scales
    uniforms = np.clip(norm.cdf(latent), 1e-12, 1.0 - 1e-12)
    columns = [_inverse_cdf(item, uniforms[:, index]) for index, item in enumerate(model.variations)]
    return np.column_stack(columns)


def estimated_yield(passed: np.ndarray) -> float:
    """Fraction of samples that passed. This is the estimated manufacturing yield."""
    flags = np.asarray(passed, dtype=bool)
    if flags.size == 0:
        raise ValueError("no samples")
    return float(np.mean(flags))


def apply_sample(geometry, values: dict[str, float]):
    """Map a sample dict onto a geometry.

    ``offset`` and ``bias`` are summed and applied as one boundary offset.
    ``width`` and ``gap`` are additional microns on a coupler, applied after
    the sidewall move (which has already changed width by ``+2 offset`` and
    gap by ``−2 offset``).
    """
    unknown = [name for name in values if name not in _OFFSET_NAMES and name not in _COUPLER_NAMES]
    if unknown:
        raise KeyError(f"no geometry map for {unknown}")
    if any(name in values for name in _COUPLER_NAMES) and not isinstance(geometry, CouplerSection):
        raise KeyError("width and gap variations apply to a coupler cross-section")
    offset = sum(float(values[name]) for name in _OFFSET_NAMES if name in values)
    biased = apply_boundary_offset(geometry, offset)
    if isinstance(biased, CouplerSection) and any(name in values for name in _COUPLER_NAMES):
        biased = replace(
            biased,
            width_um=biased.width_um + float(values.get("width", 0.0)),
            gap_um=biased.gap_um + float(values.get("gap", 0.0)),
        )
    return biased


def meets_specs(metrics: dict, specs) -> bool:
    for spec in specs:
        if spec.metric not in metrics:
            return False
        value = metrics[spec.metric]
        if value is None or not np.isfinite(value):
            return False
        if spec.minimum is not None and value < spec.minimum:
            return False
        if spec.maximum is not None and value > spec.maximum:
            return False
    return True


def run_monte_carlo(
    geometry,
    model: ProcessModel,
    n: int,
    simulate,
    specs=(),
    *,
    apply=None,
) -> YieldReport:
    """Sample the process, simulate the valid layouts, and estimate the yield.

    A sample passes when the biased geometry is valid and every spec holds.
    Yield is ``n_pass / n``. Invalid layouts count as failures.
    """
    if simulate is None:
        raise ValueError("simulate is required")
    samples = manufacturing_samples(model, n)
    names = tuple(item.name for item in model.variations)
    mapper = apply or apply_sample
    passed = np.zeros(len(samples), dtype=bool)
    n_invalid = 0
    limits = tuple(specs)
    for index, row in enumerate(samples):
        values = {name: float(value) for name, value in zip(names, row)}
        biased = mapper(geometry, values)
        check = detect_invalid(biased, reference=geometry)
        if check.invalid:
            n_invalid += 1
            continue
        metrics = simulate(biased)
        if not isinstance(metrics, dict):
            raise TypeError("simulate must return a dict of optical metrics")
        if meets_specs(metrics, limits):
            passed[index] = True
    n_pass = int(np.count_nonzero(passed))
    return YieldReport(
        yield_fraction=estimated_yield(passed),
        n=int(len(samples)),
        n_pass=n_pass,
        n_invalid=n_invalid,
        samples=samples,
        names=names,
        passed=passed,
    )
