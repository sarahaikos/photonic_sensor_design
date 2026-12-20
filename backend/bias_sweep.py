"""Bias scenarios and the optical numbers each one produces.

The default electromagnetic model for a coupler cross-section is the same
FDTD-fitted compact model the circuit solver uses: mode index plus
``κ = sin²(κ₀ L)``. Density layouts can be sent through the in-plane FDFD
split, or through any callable the caller supplies. Invalid biased copies
are recorded and are not simulated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from geometry_bias import (
    CouplerSection,
    DensityField,
    apply_boundary_offset,
    detect_invalid,
    dilate,
    erode,
)


@dataclass(frozen=True)
class BiasScenario:
    """One bias corner.

    ``operator`` is ``offset``, ``dilate``, ``erode``, or ``nominal``.
    Dilation and erosion use ``radius`` as a non-negative length. An offset
    uses the signed ``offset``. ``nominal`` leaves the geometry unchanged.
    """

    offset: float
    label: str
    operator: str = "offset"
    radius: float = 0.0


@dataclass(frozen=True)
class ScenarioResult:
    scenario: BiasScenario
    metrics: dict
    invalid: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class SweepResult:
    results: tuple[ScenarioResult, ...]

    def column(self, metric: str) -> list:
        """One entry per scenario. Missing metrics are ``None``."""
        out = []
        for result in self.results:
            if result.invalid:
                out.append(None)
            else:
                out.append(result.metrics.get(metric))
        return out

    def worst(self, metric: str, *, lower_is_better: bool = False) -> ScenarioResult | None:
        """Scenario with the worst finite value of ``metric``.

        Losses and errors use ``lower_is_better=False`` (the largest is worst).
        A transmission you want to keep high uses ``lower_is_better=True``.
        """
        valid = []
        for result in self.results:
            if result.invalid or metric not in result.metrics:
                continue
            value = result.metrics[metric]
            if value is None or not np.isfinite(value):
                continue
            valid.append(result)
        if not valid:
            return None
        pick = min if lower_is_better else max
        return pick(valid, key=lambda result: result.metrics[metric])


def scenario_signed_offset(scenario: BiasScenario) -> float:
    """Signed boundary move for this scenario. Dilation is positive, erosion is negative."""
    if scenario.operator == "nominal":
        return 0.0
    if scenario.operator == "dilate":
        return float(scenario.radius)
    if scenario.operator == "erode":
        return -float(scenario.radius)
    if scenario.operator == "offset":
        return float(scenario.offset)
    raise ValueError(f"unknown bias operator {scenario.operator!r}")


def apply_scenario(geometry, scenario: BiasScenario, *, soft: bool = False, beta: float = 8.0):
    """Apply one scenario's dilation, erosion, or signed offset. The input is not modified."""
    if not isinstance(scenario, BiasScenario):
        raise TypeError("scenario must be a BiasScenario")
    if scenario.operator == "nominal":
        return apply_boundary_offset(geometry, 0.0, soft=soft, beta=beta)
    if scenario.operator == "dilate":
        return dilate(geometry, scenario.radius, soft=soft, beta=beta)
    if scenario.operator == "erode":
        return erode(geometry, scenario.radius, soft=soft, beta=beta)
    if scenario.operator == "offset":
        return apply_boundary_offset(geometry, scenario.offset, soft=soft, beta=beta)
    raise ValueError(f"unknown bias operator {scenario.operator!r}")


def _radii(values, name: str) -> list[float]:
    radii = [float(value) for value in values]
    for radius in radii:
        if not np.isfinite(radius) or radius < 0.0:
            raise ValueError(f"{name} radii must be non-negative")
    return radii


def dilation_erosion_scenarios(
    dilation_radii=(),
    erosion_radii=(),
    *,
    include_nominal: bool = True,
) -> list[BiasScenario]:
    """Configurable dilation and erosion corners, in the geometry's length unit.

    Dilation radii and erosion radii are independent, so a sweep can grow the
    core by 20 nm and shrink it by 10 nm. The nominal corner is included by
    default and is neither dilated nor eroded.
    """
    dilations = _radii(dilation_radii, "dilation")
    erosions = _radii(erosion_radii, "erosion")
    if not include_nominal and not dilations and not erosions:
        raise ValueError("at least one dilation radius, erosion radius, or the nominal corner is required")
    scenarios: list[BiasScenario] = []
    if include_nominal:
        scenarios.append(BiasScenario(offset=0.0, label="nominal", operator="nominal", radius=0.0))
    for radius in dilations:
        scenarios.append(
            BiasScenario(
                offset=radius,
                label=f"dilate {radius:.4g} µm",
                operator="dilate",
                radius=radius,
            )
        )
    for radius in erosions:
        scenarios.append(
            BiasScenario(
                offset=-radius,
                label=f"erode {radius:.4g} µm",
                operator="erode",
                radius=radius,
            )
        )
    return scenarios


def make_scenarios(offsets, labels=None) -> list[BiasScenario]:
    """Build the bias list. Offsets are in the geometry's length unit.

    Labels default to ``offset +0.02 µm``. Pass one label per offset to
    name corners yourself (``nominal``, ``over-etch``, ``under-etch``).
    """
    values = [float(value) for value in offsets]
    if not values:
        raise ValueError("at least one bias offset is required")
    if labels is None:
        names = [f"offset {value:+.4g} µm" for value in values]
    else:
        names = [str(label) for label in labels]
        if len(names) != len(values):
            raise ValueError("labels must match offsets")
    return [BiasScenario(offset=value, label=name) for value, name in zip(values, names)]


def compact_coupler_metrics(section: CouplerSection) -> dict:
    """Power coupling and mode index from the FDTD-fitted strip and coupler models.

    This is not a fresh 3D FDTD run. It is the compact model fitted to those
    runs, evaluated on the biased width and gap.
    """
    from fdtd_soi import coupler_kappa0, mode_fdtd

    if section.polarization not in ("TE", "TM"):
        raise ValueError("polarization must be 'TE' or 'TM'")
    width_nm = float(section.width_um) * 1e3
    gap_nm = float(section.gap_um) * 1e3
    kappa0 = coupler_kappa0(
        gap_nm,
        width_nm,
        float(section.height_nm),
        float(section.wavelength_nm),
        section.polarization,
    )
    phase = kappa0 * float(section.length_um)
    kappa = math.sin(phase) ** 2
    mode = mode_fdtd(
        width_nm,
        float(section.height_nm),
        float(section.wavelength_nm),
        float(section.n_clad),
        section.polarization,
    )
    return {
        "kappa": float(kappa),
        "kappa0_per_um": float(kappa0),
        "n_eff": float(mode["n_eff"]),
        "n_g": float(mode["n_g"]),
        "loss_db_per_cm": float(mode["loss_db_per_cm"]),
        "width_um": float(section.width_um),
        "gap_um": float(section.gap_um),
        "length_um": float(section.length_um),
    }


def fdfd_coupler_simulator(
    xs,
    ys,
    dx_um: float,
    n_core: float,
    n_bg: float,
    wavelength_nm: float,
    w_um: float,
    gap_um: float,
    *,
    solve=None,
    polarization: str = "TM",
):
    """Return ``simulate(density)`` that runs the in-plane coupler FDFD split.

    ``solve`` defaults to the topology solver. Tests pass a stand-in with
    the same return shape ``(split, field, ok)``.
    """

    def simulate(geometry: DensityField) -> dict:
        if not isinstance(geometry, DensityField):
            raise TypeError("the FDFD coupler simulator expects a density")
        if solve is None:
            from topology import _fdfd_split

            split_fn = _fdfd_split
        else:
            split_fn = solve
        split, _field, ok = split_fn(
            geometry.rho,
            xs,
            ys,
            dx_um,
            n_core,
            n_bg,
            wavelength_nm,
            w_um,
            gap_um,
            polarization=polarization,
        )
        if not ok or split is None:
            return {"t_through": float("nan"), "t_drop": float("nan"), "ok": False}
        return {"t_through": float(split[0]), "t_drop": float(split[1]), "ok": True}

    return simulate


def run_bias_sweep(geometry, scenarios, simulate=None) -> SweepResult:
    """Offset the boundary once per scenario, then collect the optical metrics.

    A coupler with no ``simulate`` uses ``compact_coupler_metrics``. Every
    other geometry needs a callable ``simulate(geometry) -> dict``. Invalid
    variants are kept in the result and are not passed to the solver, so a
    closed gap does not get sent into the mode solver.
    """
    if simulate is None:
        if isinstance(geometry, CouplerSection):
            simulate = compact_coupler_metrics
        else:
            raise ValueError("simulate is required unless the geometry is a coupler cross-section")
    scenario_list = list(scenarios)
    if not scenario_list:
        raise ValueError("at least one bias scenario is required")
    results = []
    for scenario in scenario_list:
        if not isinstance(scenario, BiasScenario):
            raise TypeError("scenarios must be BiasScenario values; use make_scenarios")
        biased = apply_scenario(geometry, scenario)
        check = detect_invalid(biased, reference=geometry)
        if check.invalid:
            results.append(ScenarioResult(scenario, {}, True, check.reasons))
            continue
        metrics = simulate(biased)
        if not isinstance(metrics, dict):
            raise TypeError("simulate must return a dict of optical metrics")
        results.append(ScenarioResult(scenario, dict(metrics), False, ()))
    return SweepResult(tuple(results))


def run_morphology_sweep(
    geometry,
    dilation_radii=(),
    erosion_radii=(),
    simulate=None,
    *,
    include_nominal: bool = True,
) -> SweepResult:
    """Dilate and erode by each configured radius, then collect the optical metrics.

    Radii are in the geometry's length unit. The two lists are independent.
    """
    scenarios = dilation_erosion_scenarios(
        dilation_radii,
        erosion_radii,
        include_nominal=include_nominal,
    )
    return run_bias_sweep(geometry, scenarios, simulate)
