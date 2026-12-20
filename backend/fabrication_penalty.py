"""Design-rule violations and a penalty an optimizer can step on.

The hard penalty is the design rule itself: how far each narrow bridge,
narrow gap, undersized enclosed void, and tight corner sits past the
foundry limit. A density also has a smooth stand-in. Width and spacing
use the circular opening and closing from the minimum-feature brushes.
Enclosed area uses a closing whose disk matches the minimum hole.
Curvature uses an interface bending energy whose gradient is an exact
vector-Jacobian product. That stand-in is what ``value`` and ``gradient``
refer to. ``hard_value`` stays the rule measurement either way.

A polygon or a coupler cross-section does not carry a gray field, so the
penalty there is the hard one. The coupler hinge is still differentiable
in width and gap away from the constraint boundary.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from feature_detection import FeatureReport, analyze_features
from geometry_bias import CouplerSection, DensityField, PolygonLoop
from mfs_brush import circular_offsets, feature_penalty


Geometry = DensityField | PolygonLoop | CouplerSection


@dataclass(frozen=True)
class DesignRules:
    """Foundry limits in the geometry's length unit. Radius is 1 / max |curvature|.

    A non-positive ``min_radius`` turns the curvature rule off. A non-positive
    ``min_enclosed_area`` turns the enclosed-void rule off.
    """

    min_linewidth: float
    min_spacing: float
    min_radius: float = 0.0
    min_enclosed_area: float = 0.0
    linewidth_weight: float = 1.0
    spacing_weight: float = 1.0
    curvature_weight: float = 1.0
    enclosed_area_weight: float = 1.0


@dataclass(frozen=True)
class Violation:
    kind: str
    amount: float
    x: float
    y: float


@dataclass(frozen=True)
class PenaltyResult:
    value: float
    hard_value: float
    violations: tuple[Violation, ...]
    gradient: np.ndarray | None
    differentiable: bool


def _shift(values: np.ndarray, row_shift: int, col_shift: int) -> np.ndarray:
    """Move ``values`` so index (i, j) reads the source (i + row_shift, j + col_shift).

    Samples that would come from outside the array are zero. The adjoint of
    this map is the shift by the opposite offset.
    """
    out = np.zeros_like(values)
    rows, cols = values.shape
    src_r0 = max(0, row_shift)
    src_r1 = min(rows, rows + row_shift)
    src_c0 = max(0, col_shift)
    src_c1 = min(cols, cols + col_shift)
    if src_r1 <= src_r0 or src_c1 <= src_c0:
        return out
    dest_r0 = src_r0 - row_shift
    dest_c0 = src_c0 - col_shift
    out[dest_r0 : dest_r0 + (src_r1 - src_r0), dest_c0 : dest_c0 + (src_c1 - src_c0)] = values[
        src_r0:src_r1, src_c0:src_c1
    ]
    return out


def _laplacian(values: np.ndarray) -> np.ndarray:
    return (
        _shift(values, 1, 0)
        + _shift(values, -1, 0)
        + _shift(values, 0, 1)
        + _shift(values, 0, -1)
        - 4.0 * values
    )


def _laplacian_vjp(upstream: np.ndarray) -> np.ndarray:
    return (
        _shift(upstream, -1, 0)
        + _shift(upstream, 1, 0)
        + _shift(upstream, 0, -1)
        + _shift(upstream, 0, 1)
        - 4.0 * upstream
    )


def _grad_x(values: np.ndarray) -> np.ndarray:
    return 0.5 * (_shift(values, 0, 1) - _shift(values, 0, -1))


def _grad_x_vjp(upstream: np.ndarray) -> np.ndarray:
    return 0.5 * (_shift(upstream, 0, -1) - _shift(upstream, 0, 1))


def _grad_y(values: np.ndarray) -> np.ndarray:
    return 0.5 * (_shift(values, 1, 0) - _shift(values, -1, 0))


def _grad_y_vjp(upstream: np.ndarray) -> np.ndarray:
    return 0.5 * (_shift(upstream, -1, 0) - _shift(upstream, 1, 0))


def _softplus(values: np.ndarray) -> np.ndarray:
    positive = values > 0.0
    out = np.empty_like(values)
    out[positive] = values[positive] + np.log1p(np.exp(-values[positive]))
    out[~positive] = np.log1p(np.exp(values[~positive]))
    return out


def _sigmoid(values: np.ndarray) -> np.ndarray:
    positive = values >= 0.0
    out = np.empty_like(values)
    out[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    out[~positive] = exp_values / (1.0 + exp_values)
    return out


def interface_curvature_penalty(
    rho: np.ndarray,
    dx: float,
    kappa_max: float,
) -> tuple[float, np.ndarray]:
    """Smooth hinge on interface bending above ``kappa_max``, and ∂/∂ρ.

    The bending proxy is the discrete Laplacian divided by the gradient
    magnitude, in 1/length. It is weighted by ``4 ρ (1 − ρ)``, which is
    zero on a finished binary mask and peaks on a gray sidewall. The
    gradient matches central differences of this function.
    """
    rho = np.asarray(rho, dtype=float)
    grad = np.zeros_like(rho)
    if kappa_max <= 0.0 or not np.isfinite(kappa_max):
        return 0.0, grad
    eps = 1e-8
    gx = _grad_x(rho)
    gy = _grad_y(rho)
    lap = _laplacian(rho)
    gmag = np.sqrt(gx * gx + gy * gy + eps)
    kappa = lap / (dx * gmag)
    magnitude = np.sqrt(kappa * kappa + eps)
    excess = magnitude - kappa_max
    hinge = _softplus(excess)
    weight = 4.0 * rho * (1.0 - rho)
    count = float(rho.size)
    value = float(np.sum(weight * hinge * hinge) / count)

    upstream_hinge = 2.0 * weight * hinge / count
    upstream_weight = hinge * hinge / count
    upstream_excess = upstream_hinge * _sigmoid(excess)
    upstream_kappa = upstream_excess * (kappa / magnitude)
    upstream_lap = upstream_kappa / (dx * gmag)
    upstream_gmag = upstream_kappa * (-lap) / (dx * gmag * gmag)
    upstream_gx = upstream_gmag * (gx / gmag)
    upstream_gy = upstream_gmag * (gy / gmag)
    grad = _laplacian_vjp(upstream_lap) + _grad_x_vjp(upstream_gx) + _grad_y_vjp(upstream_gy)
    grad = grad + upstream_weight * (4.0 - 8.0 * rho)
    return value, grad


def _brush_radius(length: float, dx: float, shape: tuple[int, int]) -> int:
    radius = int(round(0.5 * float(length) / float(dx)))
    radius = max(radius, 1)
    cap = max(1, min(shape) // 5)
    return min(radius, cap)


def _enclosed_radius(area: float, dx: float, shape: tuple[int, int]) -> int:
    """Disk radius whose area matches the minimum enclosed void."""
    radius_length = float(np.sqrt(max(float(area), 0.0) / np.pi))
    radius = int(round(radius_length / float(dx)))
    radius = max(radius, 1)
    cap = max(1, min(shape) // 5)
    return min(radius, cap)


def _smooth_density_penalty(
    rho: np.ndarray,
    dx: float,
    rules: DesignRules,
    mask: np.ndarray,
    beta: float,
) -> tuple[float, np.ndarray]:
    """Opening, closing, enclosed-hole filling, and interface bending. The gradient is ∂/∂ρ of the sum."""
    grad = np.zeros_like(rho, dtype=float)
    value = 0.0
    if rules.min_linewidth > 0.0 and rules.linewidth_weight != 0.0:
        radius = _brush_radius(rules.min_linewidth, dx, rho.shape)
        term, term_grad = feature_penalty(rho, circular_offsets(radius), beta, mask, "width")
        value += rules.linewidth_weight * term
        grad += rules.linewidth_weight * term_grad
    if rules.min_spacing > 0.0 and rules.spacing_weight != 0.0:
        radius = _brush_radius(rules.min_spacing, dx, rho.shape)
        term, term_grad = feature_penalty(rho, circular_offsets(radius), beta, mask, "gap")
        value += rules.spacing_weight * term
        grad += rules.spacing_weight * term_grad
    if rules.min_radius > 0.0 and rules.curvature_weight != 0.0:
        term, term_grad = interface_curvature_penalty(rho, dx, 1.0 / rules.min_radius)
        value += rules.curvature_weight * term
        grad += rules.curvature_weight * term_grad
    if rules.min_enclosed_area > 0.0 and rules.enclosed_area_weight != 0.0:
        radius = _enclosed_radius(rules.min_enclosed_area, dx, rho.shape)
        term, term_grad = feature_penalty(rho, circular_offsets(radius), beta, mask, "gap")
        value += rules.enclosed_area_weight * term
        grad += rules.enclosed_area_weight * term_grad
    return float(value), grad


def _hard_terms(report: FeatureReport, rules: DesignRules) -> tuple[float, tuple[Violation, ...]]:
    violations: list[Violation] = []
    total = 0.0
    if rules.min_linewidth > 0.0:
        for bridge in report.narrow_bridges:
            amount = rules.min_linewidth - bridge.size
            if amount <= 0.0:
                continue
            violations.append(Violation("linewidth", float(amount), bridge.x, bridge.y))
            scale = amount / rules.min_linewidth
            total += rules.linewidth_weight * scale * scale
    if rules.min_spacing > 0.0:
        for gap in report.narrow_gaps:
            amount = rules.min_spacing - gap.size
            if amount <= 0.0:
                continue
            violations.append(Violation("spacing", float(amount), gap.x, gap.y))
            scale = amount / rules.min_spacing
            total += rules.spacing_weight * scale * scale
    if rules.min_radius > 0.0 and report.kappas.size:
        kappa_max = 1.0 / rules.min_radius
        excess = np.maximum(np.abs(report.kappas) - kappa_max, 0.0)
        total += rules.curvature_weight * float(np.mean(excess * excess) / (kappa_max * kappa_max))
        worst = sorted(report.curvature_samples, key=lambda sample: abs(sample.kappa), reverse=True)
        for sample in worst:
            amount = abs(sample.kappa) - kappa_max
            if amount > 0.0:
                violations.append(Violation("curvature", float(amount), sample.x, sample.y))
    if rules.min_enclosed_area > 0.0:
        for hole in report.enclosed_voids:
            amount = rules.min_enclosed_area - hole.area
            if amount <= 0.0:
                continue
            violations.append(Violation("enclosed_area", float(amount), hole.x, hole.y))
            scale = amount / rules.min_enclosed_area
            total += rules.enclosed_area_weight * scale * scale
    return float(total), tuple(violations)


def _coupler_penalty(section: CouplerSection, rules: DesignRules) -> PenaltyResult:
    """Squared hinge on width and gap. Length does not enter the design rule.

    The gradient is ∂/∂(width, gap, length). It is zero on the legal side
    of each limit and equals the derivative of ``value`` on the illegal side.
    """
    report = analyze_features(
        section,
        min_linewidth=rules.min_linewidth,
        min_spacing=rules.min_spacing,
        min_enclosed_area=rules.min_enclosed_area,
    )
    hard, violations = _hard_terms(report, rules)
    grad = np.zeros(3, dtype=float)
    if rules.min_linewidth > 0.0 and section.width_um < rules.min_linewidth:
        amount = rules.min_linewidth - section.width_um
        grad[0] = rules.linewidth_weight * 2.0 * amount / (rules.min_linewidth**2)
        grad[0] *= -1.0
    if rules.min_spacing > 0.0 and section.gap_um < rules.min_spacing:
        amount = rules.min_spacing - section.gap_um
        grad[1] = -rules.spacing_weight * 2.0 * amount / (rules.min_spacing**2)
    return PenaltyResult(
        value=hard,
        hard_value=hard,
        violations=violations,
        gradient=grad,
        differentiable=True,
    )


def evaluate_violations(geometry: Geometry, rules: DesignRules) -> tuple[Violation, ...]:
    """Design-rule misses: narrow bridges, narrow gaps, small enclosed voids, and tight corners."""
    if isinstance(geometry, CouplerSection):
        return _coupler_penalty(geometry, rules).violations
    report = analyze_features(
        geometry,
        min_linewidth=rules.min_linewidth,
        min_spacing=rules.min_spacing,
        min_enclosed_area=rules.min_enclosed_area,
    )
    _hard, violations = _hard_terms(report, rules)
    return violations


def fabrication_penalty(
    geometry: Geometry,
    rules: DesignRules,
    *,
    mask: np.ndarray | None = None,
    beta: float = 8.0,
) -> PenaltyResult:
    """Rule penalty. Densities also return ∂(smooth penalty)/∂ρ.

    ``mask`` selects the pixels that count for the brush terms, the same way
    the topology loop scores only the free sidewall. The brush still reads
    the whole density.
    """
    if isinstance(geometry, CouplerSection):
        return _coupler_penalty(geometry, rules)
    if isinstance(geometry, PolygonLoop):
        report = analyze_features(
            geometry,
            min_linewidth=rules.min_linewidth,
            min_spacing=rules.min_spacing,
            min_enclosed_area=rules.min_enclosed_area,
        )
        hard, violations = _hard_terms(report, rules)
        return PenaltyResult(
            value=hard,
            hard_value=hard,
            violations=violations,
            gradient=None,
            differentiable=False,
        )
    if isinstance(geometry, DensityField):
        report = analyze_features(
            geometry,
            min_linewidth=rules.min_linewidth,
            min_spacing=rules.min_spacing,
            min_enclosed_area=rules.min_enclosed_area,
        )
        hard, violations = _hard_terms(report, rules)
        if mask is None:
            mask = np.ones(geometry.rho.shape, dtype=bool)
        else:
            mask = np.asarray(mask, dtype=bool)
            if mask.shape != geometry.rho.shape:
                raise ValueError("mask shape must match the density")
        smooth, grad = _smooth_density_penalty(geometry.rho, geometry.dx, rules, mask, beta)
        return PenaltyResult(
            value=float(smooth),
            hard_value=hard,
            violations=violations,
            gradient=grad,
            differentiable=True,
        )
    raise TypeError(f"unsupported geometry {type(geometry).__name__}")
