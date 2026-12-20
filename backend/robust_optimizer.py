"""Worst-case optical loss plus a fabrication penalty, then a geometry step.

The scalar being minimized is

    optical_weight * (worst optical loss over the bias list)
    + fabrication_weight * (worst design-rule penalty over the same list)

Each eroded, nominal, and dilated realization is scored for both the
optical loss and the foundry MFS penalty (linewidth, spacing, enclosed
area, and curvature). An invalid biased copy, such as a gap that closed,
is treated as worse than any finite optical loss. The step moves the
geometry against the gradient of that scalar. Densities use the smooth
penalty and the smooth boundary offset, so the gradient is the chain
rule through both. Coupler cross-sections and polygons use central
differences of the same scalar. The input geometry is not modified; the
best evaluated point is returned.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from bias_sweep import BiasScenario, apply_scenario, dilation_erosion_scenarios, scenario_signed_offset
from fabrication_penalty import DesignRules, PenaltyResult, fabrication_penalty
from feature_detection import vertex_curvatures
from geometry_bias import (
    CouplerSection,
    DensityField,
    Geometry,
    PolygonLoop,
    copy_geometry,
    detect_invalid,
    dilate_density_vjp,
    erode_density_vjp,
    offset_density_vjp,
    signed_area,
)

# A closed gap or an inverted polygon outranks any ordinary κ error.
_INVALID_LOSS = 1.0e6


@dataclass(frozen=True)
class RobustWeights:
    optical: float = 1.0
    fabrication: float = 1.0


@dataclass
class RobustEvaluation:
    objective: float
    worst_case: float
    fabrication: float
    optical_losses: tuple[float, ...]
    fabrication_penalties: tuple[float, ...]
    invalid_scenarios: int
    penalty: PenaltyResult


@dataclass
class OptimizeResult:
    geometry: Geometry
    history: list[dict]
    evaluation: RobustEvaluation


def combine_objectives(
    optical: float,
    fabrication: float,
    optical_weight: float = 1.0,
    fabrication_weight: float = 1.0,
) -> float:
    """Weighted sum of an optical loss and a fabrication penalty. Both are minimized."""
    return float(optical_weight) * float(optical) + float(fabrication_weight) * float(fabrication)


def worst_case_performance(values, *, lower_is_better: bool = True) -> float:
    """Worst finite performance in ``values``.

    A loss uses ``lower_is_better=True``: the worst case is the largest
    finite value. A metric you want to keep high, such as transmission,
    uses ``lower_is_better=False``: the worst case is the smallest.
    """
    finite = [float(value) for value in values if value is not None and np.isfinite(value)]
    if not finite:
        raise ValueError("no finite performances")
    return max(finite) if lower_is_better else min(finite)


def _weights_of(weights: RobustWeights | None) -> RobustWeights:
    return RobustWeights() if weights is None else weights


def _scenario_list(scenarios) -> list[BiasScenario]:
    items = list(scenarios)
    for item in items:
        if not isinstance(item, BiasScenario):
            raise TypeError("scenarios must be BiasScenario values; use make_scenarios")
    return items


def _configured_scenarios(scenarios, dilation_radii, erosion_radii) -> list[BiasScenario]:
    """Offset scenarios, plus any dilation and erosion radii the caller configured.

    A nominal corner already present in ``scenarios`` is not added again.
    """
    items = _scenario_list(scenarios)
    dilations = list(dilation_radii)
    erosions = list(erosion_radii)
    if dilations or erosions:
        has_nominal = any(
            item.operator == "nominal" or (item.operator == "offset" and item.offset == 0.0)
            for item in items
        )
        items.extend(
            dilation_erosion_scenarios(
                dilations,
                erosions,
                include_nominal=not has_nominal,
            )
        )
    if not items:
        raise ValueError("at least one bias scenario is required")
    return items


def _invalid_penalty(geometry: Geometry) -> PenaltyResult:
    if isinstance(geometry, DensityField):
        gradient = np.zeros_like(geometry.rho)
    elif isinstance(geometry, CouplerSection):
        gradient = np.zeros(3, dtype=float)
    else:
        gradient = None
    return PenaltyResult(
        value=_INVALID_LOSS,
        hard_value=_INVALID_LOSS,
        violations=(),
        gradient=gradient,
        differentiable=gradient is not None,
    )


def _realization_penalty(geometry: Geometry, biased: Geometry, rules: DesignRules, *, beta: float | None = None) -> PenaltyResult:
    check = detect_invalid(biased, reference=geometry)
    if check.invalid:
        return _invalid_penalty(biased if isinstance(biased, DensityField) else geometry)
    if beta is None:
        return fabrication_penalty(biased, rules)
    return fabrication_penalty(biased, rules, beta=beta)


def _worst_fabrication(
    geometry: Geometry,
    rules: DesignRules,
    scenarios: list[BiasScenario],
    *,
    soft: bool = False,
    beta: float = 8.0,
) -> tuple[float, tuple[float, ...], PenaltyResult]:
    """Design-rule penalty of every realization. The reported value is the worst."""
    values: list[float] = []
    worst_penalty = fabrication_penalty(geometry, rules, beta=beta) if soft else fabrication_penalty(geometry, rules)
    worst = -math.inf
    for scenario in scenarios:
        biased = apply_scenario(geometry, scenario, soft=soft, beta=beta)
        penalty = _realization_penalty(geometry, biased, rules, beta=beta if soft else None)
        score = float(penalty.value if soft else penalty.hard_value)
        values.append(score)
        if score >= worst:
            worst = score
            worst_penalty = penalty
    if not values:
        score = float(worst_penalty.value if soft else worst_penalty.hard_value)
        return score, (score,), worst_penalty
    return float(worst), tuple(values), worst_penalty


def _worst_optical(geometry: Geometry, optical_loss, scenarios: list[BiasScenario]) -> tuple[float, tuple[float, ...], int]:
    losses: list[float] = []
    invalid = 0
    for scenario in scenarios:
        biased = apply_scenario(geometry, scenario)
        check = detect_invalid(biased, reference=geometry)
        if check.invalid:
            invalid += 1
            losses.append(_INVALID_LOSS)
            continue
        value = float(optical_loss(biased))
        if not np.isfinite(value):
            invalid += 1
            losses.append(_INVALID_LOSS)
            continue
        losses.append(value)
    finite = [value for value in losses if value < _INVALID_LOSS]
    if invalid or not finite:
        worst = _INVALID_LOSS
    else:
        worst = max(finite)
    return worst, tuple(losses), invalid


def polygon_curvature_term(vertices: np.ndarray, rules: DesignRules) -> float:
    """Mean squared curvature excess of a polygon. Smooth in the vertex coordinates."""
    if rules.min_radius <= 0.0 or rules.curvature_weight == 0.0:
        return 0.0
    kappas, _samples = vertex_curvatures(vertices)
    if kappas.size == 0:
        return 0.0
    kappa_max = 1.0 / rules.min_radius
    excess = np.maximum(np.abs(kappas) - kappa_max, 0.0)
    return rules.curvature_weight * float(np.mean(excess * excess) / (kappa_max * kappa_max))


def evaluate_robust(
    geometry: Geometry,
    optical_loss,
    rules: DesignRules,
    scenarios,
    weights: RobustWeights | None = None,
) -> RobustEvaluation:
    """Worst optical loss and worst MFS penalty across the eroded, nominal, and dilated list."""
    chosen = _weights_of(weights)
    items = _scenario_list(scenarios)
    worst, losses, invalid = _worst_optical(geometry, optical_loss, items)
    fabrication, fab_values, penalty = _worst_fabrication(geometry, rules, items)
    worst_for_sum = worst if np.isfinite(worst) else _INVALID_LOSS
    objective = combine_objectives(worst_for_sum, fabrication, chosen.optical, chosen.fabrication)
    return RobustEvaluation(
        objective=objective,
        worst_case=float(worst),
        fabrication=float(fabrication),
        optical_losses=losses,
        fabrication_penalties=fab_values,
        invalid_scenarios=invalid,
        penalty=penalty,
    )


def _scenario_density_vjp(geometry: DensityField, scenario: BiasScenario, beta: float, upstream: np.ndarray) -> np.ndarray:
    """Chain ∂loss/∂(biased density) back through dilation, erosion, or a signed offset."""
    radius_px = float(scenario.radius) / geometry.dx
    if scenario.operator == "dilate":
        return dilate_density_vjp(geometry.rho, radius_px, beta, upstream)
    if scenario.operator == "erode":
        return erode_density_vjp(geometry.rho, radius_px, beta, upstream)
    signed_px = scenario_signed_offset(scenario) / geometry.dx
    return offset_density_vjp(geometry.rho, signed_px, beta, upstream)


def _density_objective(geometry: DensityField, optical_and_grad, rules, scenarios, weights, beta):
    losses = []
    grads = []
    for scenario in scenarios:
        biased = apply_scenario(geometry, scenario, soft=True, beta=beta)
        loss, upstream = optical_and_grad(biased)
        if upstream is None:
            raise ValueError("optical_and_grad must return (loss, dloss/drho) for a density")
        upstream = np.asarray(upstream, dtype=float)
        if upstream.shape != geometry.rho.shape:
            raise ValueError("optical gradient must match the density shape")
        chain = _scenario_density_vjp(geometry, scenario, beta, upstream)
        losses.append(float(loss))
        grads.append(chain)
    worst = max(losses)
    active = [grad for loss, grad in zip(losses, grads) if loss >= worst - 1e-8 * (1.0 + abs(worst))]
    optical_grad = np.mean(np.stack(active, axis=0), axis=0)
    fab_values = []
    fab_grads = []
    worst_penalty = fabrication_penalty(geometry, rules, beta=beta)
    for scenario in scenarios:
        biased = apply_scenario(geometry, scenario, soft=True, beta=beta)
        penalty = _realization_penalty(geometry, biased, rules, beta=beta)
        if penalty.gradient is None:
            raise ValueError("density fabrication penalty must return a gradient")
        chain = _scenario_density_vjp(geometry, scenario, beta, penalty.gradient)
        fab_values.append(float(penalty.value))
        fab_grads.append(chain)
        if penalty.value >= worst_penalty.value:
            worst_penalty = penalty
    fabrication = max(fab_values)
    fab_active = [
        grad for value, grad in zip(fab_values, fab_grads) if value >= fabrication - 1e-8 * (1.0 + abs(fabrication))
    ]
    fab_grad = np.mean(np.stack(fab_active, axis=0), axis=0)
    objective = combine_objectives(worst, fabrication, weights.optical, weights.fabrication)
    gradient = weights.optical * optical_grad + weights.fabrication * fab_grad
    reported = PenaltyResult(
        value=float(fabrication),
        hard_value=float(worst_penalty.hard_value),
        violations=worst_penalty.violations,
        gradient=fab_grad,
        differentiable=True,
    )
    return float(objective), gradient, float(worst), reported


def _parameter_objective(geometry, optical_loss, rules, scenarios, weights) -> float:
    """Scalar whose finite difference is the coupler or polygon step.

    Polygon linewidth is a raster count, piecewise constant in the vertex
    positions, so the polygon step uses the optical loss plus the analytic
    corner penalty. The hard linewidth number is still reported.
    """
    worst, _losses, _invalid = _worst_optical(geometry, optical_loss, scenarios)
    fabrication = 0.0
    for scenario in scenarios:
        biased = apply_scenario(geometry, scenario)
        check = detect_invalid(biased, reference=geometry)
        if check.invalid:
            fabrication = max(fabrication, _INVALID_LOSS)
            continue
        if isinstance(biased, PolygonLoop):
            term = polygon_curvature_term(biased.vertices, rules)
        else:
            term = fabrication_penalty(biased, rules).value
        fabrication = max(fabrication, float(term))
    return combine_objectives(worst, fabrication, weights.optical, weights.fabrication)


def _numeric_gradient(geometry, objective, step: float) -> np.ndarray:
    if isinstance(geometry, CouplerSection):
        grad = np.zeros(3, dtype=float)
        for index, attr in enumerate(("width_um", "gap_um", "length_um")):
            current = float(getattr(geometry, attr))
            higher = replace(geometry, **{attr: current + step})
            lower = replace(geometry, **{attr: current - step})
            span = (current + step) - (current - step)
            grad[index] = (objective(higher) - objective(lower)) / span
        return grad
    if isinstance(geometry, PolygonLoop):
        vertices = geometry.vertices
        grad = np.zeros_like(vertices)
        for index in np.ndindex(vertices.shape):
            higher = vertices.copy()
            lower = vertices.copy()
            higher[index] += step
            lower[index] -= step
            span = float(higher[index] - lower[index])
            grad[index] = (objective(PolygonLoop(higher)) - objective(PolygonLoop(lower))) / span
        return grad
    raise TypeError(f"no numeric gradient for {type(geometry).__name__}")


def update_geometry(geometry: Geometry, gradient: np.ndarray, step_size: float) -> Geometry:
    """Move against ``gradient`` by at most ``step_size`` in the largest component.

    Density stays in ``[0, 1]``. Coupler width, gap, and length stay positive.
    A polygon step that would invert or self-intersect is shortened until it
    does not, and the previous vertices are kept if every shorter step fails.
    """
    grad = np.asarray(gradient, dtype=float)
    if not np.isfinite(grad).all():
        return copy_geometry(geometry)
    peak = float(np.max(np.abs(grad)))
    if peak < 1e-15 or step_size == 0.0:
        return copy_geometry(geometry)
    delta = float(step_size) * grad / peak
    if isinstance(geometry, DensityField):
        if delta.shape != geometry.rho.shape:
            raise ValueError("density gradient must match the density shape")
        return DensityField(np.clip(geometry.rho - delta, 0.0, 1.0), geometry.dx, geometry.origin)
    if isinstance(geometry, CouplerSection):
        if delta.shape != (3,):
            raise ValueError("coupler gradient must have length 3 (width, gap, length)")
        return replace(
            geometry,
            width_um=float(np.clip(geometry.width_um - delta[0], 0.05, 3.0)),
            gap_um=float(np.clip(geometry.gap_um - delta[1], 0.02, 2.0)),
            length_um=float(np.clip(geometry.length_um - delta[2], 0.2, 50.0)),
        )
    if isinstance(geometry, PolygonLoop):
        if delta.shape != geometry.vertices.shape:
            raise ValueError("polygon gradient must match the vertices")
        for scale in (1.0, 0.5, 0.25, 0.1):
            moved = PolygonLoop(geometry.vertices - scale * delta)
            if not detect_invalid(moved).invalid:
                return moved
        return PolygonLoop(geometry.vertices)
    raise TypeError(f"unsupported geometry {type(geometry).__name__}")


def _record(step: int, objective: float, worst: float, fabrication: float, geometry: Geometry) -> dict:
    row = {
        "step": step,
        "objective": float(objective),
        "worst_case": float(worst),
        "fabrication": float(fabrication),
    }
    if isinstance(geometry, CouplerSection):
        row["width_um"] = float(geometry.width_um)
        row["gap_um"] = float(geometry.gap_um)
        row["length_um"] = float(geometry.length_um)
    elif isinstance(geometry, DensityField):
        row["fill"] = float(np.mean(geometry.rho))
    elif isinstance(geometry, PolygonLoop):
        row["area"] = float(signed_area(geometry.vertices))
    return row


def optimize_robust(
    geometry: Geometry,
    optical_loss,
    rules: DesignRules,
    scenarios,
    *,
    optical_and_grad=None,
    steps: int = 20,
    step_size: float = 0.05,
    weights: RobustWeights | None = None,
    beta: float = 8.0,
    fd_step: float = 1e-4,
    dilation_radii=(),
    erosion_radii=(),
) -> OptimizeResult:
    """Minimize the worst-case optical loss plus the fabrication penalty.

    ``optical_loss(geometry) -> float`` is the nominal electromagnetic
    objective, already written so that smaller is better. A density update
    also needs ``optical_and_grad(geometry) -> (loss, dloss/drho)`` because
    a pixel-wise finite difference would rerun the solver once per pixel.
    The returned geometry is the evaluated point with the lowest objective.

    ``dilation_radii`` and ``erosion_radii`` add morphological corners on top
    of ``scenarios``. Either radius list may be omitted. The two lists are
    independent, and the nominal geometry is scored once. Each scored
    realization contributes both its optical loss and its MFS penalty.
    """
    if steps < 1:
        raise ValueError("steps must be positive")
    chosen = _weights_of(weights)
    items = _configured_scenarios(scenarios, dilation_radii, erosion_radii)
    current = copy_geometry(geometry)
    best = current
    best_score = math.inf
    best_eval = None
    history: list[dict] = []

    def consider(step_index: int, point: Geometry, objective: float, worst: float, fabrication: float) -> None:
        nonlocal best, best_score, best_eval
        history.append(_record(step_index, objective, worst, fabrication, point))
        if objective < best_score:
            best = point
            best_score = objective
            best_eval = evaluate_robust(point, optical_loss, rules, items, chosen)

    if isinstance(geometry, DensityField):
        if optical_and_grad is None:
            raise ValueError("density optimization needs optical_and_grad(geometry) -> (loss, dloss/drho)")
        for step in range(int(steps)):
            objective, grad, worst, penalty = _density_objective(
                current, optical_and_grad, rules, items, chosen, beta
            )
            consider(step, current, objective, worst, penalty.hard_value)
            current = update_geometry(current, grad, step_size)
        objective, _grad, worst, penalty = _density_objective(
            current, optical_and_grad, rules, items, chosen, beta
        )
        consider(int(steps), current, objective, worst, penalty.hard_value)
    else:
        def objective_of(point: Geometry) -> float:
            return _parameter_objective(point, optical_loss, rules, items, chosen)

        for step in range(int(steps)):
            objective = objective_of(current)
            fabrication, _fab_values, penalty = _worst_fabrication(current, rules, items)
            worst, _losses, _invalid = _worst_optical(current, optical_loss, items)
            consider(step, current, objective, worst, fabrication)
            gradient = _numeric_gradient(current, objective_of, fd_step)
            current = update_geometry(current, gradient, step_size)
        objective = objective_of(current)
        fabrication, _fab_values, penalty = _worst_fabrication(current, rules, items)
        worst, _losses, _invalid = _worst_optical(current, optical_loss, items)
        consider(int(steps), current, objective, worst, fabrication)

    if best_eval is None:
        best_eval = evaluate_robust(best, optical_loss, rules, items, chosen)
    return OptimizeResult(geometry=best, history=history, evaluation=best_eval)
