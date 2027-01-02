"""Dual-level inverse design on a component DAG.

Outer level: choose a circuit DAG (which components, which ports, which
parameters are locked). Inner level: Adam on the free device parameters.
The forward map is the same compact ring and coupler model as the circuit
endpoint — mode indices, κ(gap, length), Q, sensitivity, and uniform-ΔT
corners — without rasterized monitor fields.

Each inner step jointly scores the eroded, nominal, and dilated
realizations. Optical loss is the worst of those three. Foundry MFS
penalties — linewidth, spacing, enclosed area, and curvature — are
evaluated on the same three copies, and the worst penalty is added.

The ring inverse-design loop uses that same worst-case score. Ring
radius is free, the sensing figure of merit S·Q/λ enters the optical
loss, and a sidewall bias changes the guide width, the ring hole, and
the coupler gap together.

Gradients are forward differences. The compact models are ordinary Python,
not an autograd tape. Grid-level adjoints stay in the topology and ceviche
solvers.
"""

from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from bias_sweep import dilation_erosion_scenarios
from coupler import geometry_for_kappa
from fabrication_penalty import DesignRules, fabrication_penalty
from fdtd_soi import bend_loss_db_per_cm, coupler_kappa0, mode_fdtd
from geometry_bias import CouplerSection, detect_invalid
from inverse.graph import PhotonicGraph, sensor_graph
from inverse.parameters import ParameterSet, bind, system_specs
from monte_carlo import ProcessModel, Variation, estimated_yield, manufacturing_samples
from ring import analyze_ring, kappa_for_critical
from robust_optimizer import combine_objectives
from thermo import (
    CORNERS_K,
    dn_eff_dt,
    kappa0_at,
    kappa_from_kappa0,
    resonance_shift_nm,
)


def _load_adam():
    """Adam from ceviche, without importing the FDFD package init (needs scipy)."""
    path = Path(__file__).resolve().parents[1] / "ceviche" / "optimizers.py"
    spec = importlib.util.spec_from_file_location("_photonic_adam", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.adam_optimize


adam_optimize = _load_adam()

_FD_EPS = 1e-3
_SENSITIVITY_SCALE = 100.0  # nm/RIU
_THERMAL_LAMBDA_SCALE = 1.0  # nm
_THERMAL_KAPPA_SCALE = 0.05
_LOD_SCALE = 1e-4
_FOM_SCALE = 100.0  # 1/RIU, S divided by the linewidth λ/Q
_INVALID_LOSS = 1.0e6
# Foundry MFS and a typical lithography corner, in micrometers.
_MFS_UM = 0.15
_BIAS_UM = 0.02
_MIN_RADIUS_UM = 1.0
_FABRICATION_WEIGHT = 0.25
_YIELD_SAMPLES = 24
_YIELD_SEED = 0
_FAB_PASS = 1e-12
_CORNER_ORDER = ("eroded", "nominal", "dilated")


@dataclass(frozen=True)
class Stack:
    """Fixed cross-section and wavelength. These are not inner-loop variables."""

    width_nm: float = 450.0
    height_nm: float = 220.0
    wavelength_nm: float = 1550.0
    n_clad: float = 1.33
    polarization: str = "TE"

    def __post_init__(self) -> None:
        if self.polarization not in ("TE", "TM"):
            raise ValueError("polarization must be 'TE' or 'TM'")
        if min(self.width_nm, self.height_nm, self.wavelength_nm, self.n_clad) <= 0:
            raise ValueError("stack dimensions must be positive")


@dataclass(frozen=True)
class SystemObjective:
    """Outer-level figure of merit. Minimized. Sensitivity enters with a minus sign.

    Default is a κ target. Turn on Q, extinction, sensitivity, LOD, or the
    worst ambient |Δλ| / |Δκ| when those are the sensor spec.
    """

    sensitivity_weight: float = 0.0
    q_weight: float = 0.0
    q_target: float | None = None
    extinction_weight: float = 0.0
    extinction_target_db: float = 10.0
    thermal_lambda_weight: float = 0.0
    thermal_kappa_weight: float = 0.0
    lod_weight: float = 0.0
    fom_weight: float = 0.0
    kappa_weight: float = 1.0
    kappa_target: float | None = 0.1
    match_critical: bool = False


def default_design_rules() -> DesignRules:
    """Foundry MFS used by the coupler/sensor loop, in micrometers."""
    return DesignRules(
        min_linewidth=_MFS_UM,
        min_spacing=_MFS_UM,
        min_radius=_MIN_RADIUS_UM,
        min_enclosed_area=_MFS_UM * _MFS_UM,
    )


def realization_scenarios(
    dilation_radius: float = _BIAS_UM,
    erosion_radius: float = _BIAS_UM,
):
    """Eroded, nominal, and dilated corners. Radii are in micrometers."""
    return dilation_erosion_scenarios([float(dilation_radius)], [float(erosion_radius)])


def _signed_offset_um(scenario) -> float:
    if scenario.operator == "dilate":
        return float(scenario.radius)
    if scenario.operator == "erode":
        return -float(scenario.radius)
    if scenario.operator == "nominal":
        return 0.0
    return float(scenario.offset)


def realize_sensor(graph: PhotonicGraph, stack: Stack, offset_um: float) -> tuple[PhotonicGraph, Stack, bool]:
    """Copy the sensor with every sidewall moved by ``offset_um``.

    Positive grows the core: guides widen and coupler gaps close. The
    originals are not modified. A non-positive width or gap is invalid.
    """
    shift_nm = 2.0 * float(offset_um) * 1e3
    width_nm = float(stack.width_nm) + shift_nm
    realized = graph.copy()
    invalid = width_nm <= 0.0
    width_um = max(width_nm, 1e-6) * 1e-3
    for node in realized.nodes.values():
        if node.kind == "coupler":
            gap_nm = float(node.params["gap_nm"]) - shift_nm
            node.params["gap_nm"] = gap_nm
            if gap_nm <= 0.0:
                invalid = True
        elif node.kind == "ring":
            inner_um = float(node.params["radius_um"]) - 0.5 * width_um
            if inner_um <= 0.0:
                invalid = True
    biased_stack = replace(stack, width_nm=max(width_nm, 1e-6))
    return realized, biased_stack, invalid


def _hinge(amount: float, limit: float, weight: float) -> float:
    if limit <= 0.0 or amount <= 0.0:
        return 0.0
    scale = amount / limit
    return float(weight) * scale * scale


def sensor_fabrication(
    graph: PhotonicGraph,
    stack: Stack,
    rules: DesignRules,
) -> float:
    """MFS penalty of one realized sensor: linewidth, spacing, enclosed area, curvature."""
    width_um = float(stack.width_nm) * 1e-3
    total = _hinge(rules.min_linewidth - width_um, rules.min_linewidth, rules.linewidth_weight)
    for node in graph.nodes.values():
        if node.kind == "coupler":
            section = CouplerSection(
                width_um=width_um,
                gap_um=float(node.params["gap_nm"]) * 1e-3,
                length_um=float(node.params["length_um"]),
                height_nm=stack.height_nm,
                wavelength_nm=stack.wavelength_nm,
                n_clad=stack.n_clad,
                polarization=stack.polarization,
            )
            if detect_invalid(section).invalid:
                return _INVALID_LOSS
            total = max(total, float(fabrication_penalty(section, rules).value))
        elif node.kind == "ring":
            radius_um = float(node.params["radius_um"])
            if rules.min_radius > 0.0 and radius_um < rules.min_radius:
                kappa_max = 1.0 / rules.min_radius
                excess = (1.0 / max(radius_um, 1e-9)) - kappa_max
                total += rules.curvature_weight * (excess * excess) / (kappa_max * kappa_max)
            inner = radius_um - 0.5 * width_um
            area = math.pi * max(inner, 0.0) ** 2
            total += _hinge(rules.min_enclosed_area - area, rules.min_enclosed_area, rules.enclosed_area_weight)
            if inner <= 0.0:
                return _INVALID_LOSS
    return float(total)


def evaluate_realizations(
    graph: PhotonicGraph,
    stack: Stack,
    objective: SystemObjective,
    *,
    rules: DesignRules | None = None,
    dilation_radius: float = _BIAS_UM,
    erosion_radius: float = _BIAS_UM,
    fabrication_weight: float = _FABRICATION_WEIGHT,
) -> dict:
    """Optical loss and MFS penalty of the eroded, nominal, and dilated sensor."""
    rules = default_design_rules() if rules is None else rules
    rows = {}
    optical_losses = []
    fab_values = []
    for scenario in realization_scenarios(dilation_radius, erosion_radius):
        name = "nominal"
        if scenario.operator == "erode":
            name = "eroded"
        elif scenario.operator == "dilate":
            name = "dilated"
        realized, biased_stack, invalid = realize_sensor(graph, stack, _signed_offset_um(scenario))
        if invalid:
            metrics = {"error": "invalid realization"}
            optical = _INVALID_LOSS
            fabrication = _INVALID_LOSS
        else:
            metrics = forward(realized, biased_stack)
            optical = system_loss(metrics, objective)
            if not np.isfinite(optical):
                optical = _INVALID_LOSS
            fabrication = sensor_fabrication(realized, biased_stack, rules)
        ring_nodes = [node for node in realized.nodes.values() if node.kind == "ring"]
        radius_um = None if not ring_nodes else float(ring_nodes[0].params["radius_um"])
        inner_um = None if radius_um is None else radius_um - 0.5 * float(biased_stack.width_nm) * 1e-3
        rows[name] = {
            "optical": float(optical),
            "fabrication": float(fabrication),
            "invalid": bool(invalid or metrics.get("error")),
            "metrics": metrics,
            "width_nm": float(biased_stack.width_nm),
            "gap_nm": None
            if realized.bus_coupler_id() is None
            else float(realized.nodes[realized.bus_coupler_id()].params["gap_nm"]),
            "radius_um": radius_um,
            "inner_radius_um": inner_um,
        }
        optical_losses.append(float(optical))
        fab_values.append(float(fabrication))
    worst_optical = max(optical_losses) if optical_losses else _INVALID_LOSS
    worst_fab = max(fab_values) if fab_values else 0.0
    objective_value = combine_objectives(worst_optical, worst_fab, 1.0, fabrication_weight)
    return {
        "objective": objective_value,
        "worst_case": float(worst_optical),
        "fabrication": float(worst_fab),
        "realizations": rows,
        "nominal": rows.get("nominal", {}).get("metrics", {}),
    }


def _corner_passed(row: dict) -> bool:
    """A corner passes when the copy is valid, guided, and meets the foundry MFS."""
    if row.get("invalid"):
        return False
    fabrication = row.get("fabrication")
    if fabrication is None or not np.isfinite(fabrication) or float(fabrication) > _FAB_PASS:
        return False
    metrics = row.get("metrics") or {}
    return not metrics.get("error")


def sensor_layout(
    graph: PhotonicGraph,
    stack: Stack,
    joint: dict | None = None,
) -> dict:
    """Drawn sensor: nominal stack plus eroded / nominal / dilated copies."""
    coupler_id = graph.bus_coupler_id()
    coupler = None if coupler_id is None else graph.nodes[coupler_id]
    rings = [node for node in graph.nodes.values() if node.kind == "ring"]
    ring = rings[0] if rings else None
    length_um = None if coupler is None else float(coupler.params["length_um"])
    corners: dict[str, dict] = {}
    if joint is not None:
        for name in _CORNER_ORDER:
            row = joint["realizations"].get(name)
            if row is None:
                continue
            corners[name] = {
                "width_nm": float(row["width_nm"]),
                "gap_nm": None if row["gap_nm"] is None else float(row["gap_nm"]),
                "radius_um": None if row.get("radius_um") is None else float(row["radius_um"]),
                "inner_radius_um": None
                if row.get("inner_radius_um") is None
                else float(row["inner_radius_um"]),
                "length_um": length_um,
                "invalid": bool(row["invalid"]),
            }
    if "nominal" not in corners:
        width_nm = float(stack.width_nm)
        radius_um = None if ring is None else float(ring.params["radius_um"])
        corners["nominal"] = {
            "width_nm": width_nm,
            "gap_nm": None if coupler is None else float(coupler.params["gap_nm"]),
            "radius_um": radius_um,
            "inner_radius_um": None if radius_um is None else radius_um - 0.5 * width_nm * 1e-3,
            "length_um": length_um,
            "invalid": False,
        }
    return {
        "config": None if ring is None else str(ring.params.get("config", "all-pass")),
        "width_nm": float(stack.width_nm),
        "height_nm": float(stack.height_nm),
        "wavelength_nm": float(stack.wavelength_nm),
        "corners": corners,
    }


def estimate_sensor_yield(
    graph: PhotonicGraph,
    stack: Stack,
    *,
    rules: DesignRules | None = None,
    dilation_radius: float = _BIAS_UM,
    erosion_radius: float = _BIAS_UM,
    samples: int = _YIELD_SAMPLES,
    seed: int = _YIELD_SEED,
    joint: dict | None = None,
) -> dict:
    """Design-rule yield of the finished sensor under sidewall bias.

    The three lithography corners are scored first. Monte Carlo then draws
    normal sidewall offsets with a scale equal to the larger bias radius.
    A sample passes when the copy is valid, guided, and the MFS penalty is zero.
    Invalid layouts count as failures.
    """
    rules = default_design_rules() if rules is None else rules
    if joint is None:
        joint = evaluate_realizations(
            graph,
            stack,
            SystemObjective(),
            rules=rules,
            dilation_radius=dilation_radius,
            erosion_radius=erosion_radius,
        )
    corners = []
    for name in _CORNER_ORDER:
        row = joint["realizations"][name]
        corners.append(
            {
                "name": name,
                "passed": _corner_passed(row),
                "invalid": bool(row["invalid"]),
                "fabrication": float(row["fabrication"]),
                "width_nm": float(row["width_nm"]),
                "gap_nm": None if row["gap_nm"] is None else float(row["gap_nm"]),
                "radius_um": None if row.get("radius_um") is None else float(row["radius_um"]),
                "inner_radius_um": None
                if row.get("inner_radius_um") is None
                else float(row["inner_radius_um"]),
            }
        )
    corner_pass = sum(1 for corner in corners if corner["passed"])
    scale = max(float(dilation_radius), float(erosion_radius), 0.0)
    if scale <= 0.0:
        scale = _BIAS_UM
    count = max(1, int(samples))
    model = ProcessModel(
        variations=(Variation("offset", "normal", loc=0.0, scale=scale),),
        seed=int(seed),
    )
    draws = manufacturing_samples(model, count)
    flags = np.zeros(count, dtype=bool)
    n_invalid = 0
    for index, offset in enumerate(draws[:, 0]):
        realized, biased_stack, invalid = realize_sensor(graph, stack, float(offset))
        if invalid:
            n_invalid += 1
            continue
        metrics = forward(realized, biased_stack)
        if metrics.get("error"):
            continue
        fabrication = sensor_fabrication(realized, biased_stack, rules)
        flags[index] = bool(np.isfinite(fabrication) and float(fabrication) <= _FAB_PASS)
    n_pass = int(np.count_nonzero(flags))
    return {
        "yield_fraction": estimated_yield(flags),
        "n": count,
        "n_pass": n_pass,
        "n_invalid": n_invalid,
        "corner_pass": int(corner_pass),
        "corner_n": len(corners),
        "corners": corners,
        "offset_scale_um": float(scale),
        "dilation_radius_um": float(dilation_radius),
        "erosion_radius_um": float(erosion_radius),
    }


def forward(graph: PhotonicGraph, stack: Stack) -> dict:
    """Compact metrics for one DAG. ``error`` is set when the mode is cut off."""
    mode = mode_fdtd(
        stack.width_nm,
        stack.height_nm,
        stack.wavelength_nm,
        stack.n_clad,
        stack.polarization,
    )
    if mode["n_eff"] <= max(stack.n_clad, 1.444):
        return {"error": "No guided mode for this cross-section"}

    rings = [node for node in graph.nodes.values() if node.kind == "ring"]
    if len(rings) > 1:
        return {"error": "sensor DAG expects one ring"}
    ring = rings[0] if rings else None
    coupler_id = graph.bus_coupler_id()
    kappa = None
    kappa0 = None
    gap_nm = length_um = None
    if coupler_id is not None:
        params = graph.nodes[coupler_id].params
        gap_nm = float(params["gap_nm"])
        length_um = float(params["length_um"])
        kappa0 = coupler_kappa0(
            gap_nm,
            stack.width_nm,
            stack.height_nm,
            stack.wavelength_nm,
            stack.polarization,
        )
        kappa = min(0.999, max(1e-6, kappa_from_kappa0(kappa0, length_um)))

    metrics: dict = {
        "error": None,
        "kappa": kappa,
        "gap_nm": gap_nm,
        "coupler_length_um": length_um,
        "n_eff": float(mode["n_eff"]),
        "n_g": float(mode["n_g"]),
        "q": None,
        "sensitivity_nm_per_riu": None,
        "extinction_db": None,
        "lod_riu": None,
        "fom": None,
        "resonance_nm": None,
        "coupling_regime": None,
        "round_trip_amplitude": None,
        "kappa_critical": None,
        "worst_abs_dlambda_nm": None,
        "worst_abs_dkappa": None,
    }
    if ring is None or kappa is None:
        return metrics

    dndt = dn_eff_dt(mode["gamma_core"], mode["gamma_clad"], stack.n_clad)
    ring_result = analyze_ring(
        radius_um=float(ring.params["radius_um"]),
        wavelength_nm=stack.wavelength_nm,
        n_eff=float(mode["n_eff"]),
        n_g=float(mode["n_g"]),
        kappa=kappa,
        loss_db_per_cm=float(mode["loss_db_per_cm"]),
        dn_eff_dn=float(mode["dn_eff_dn"]),
        config=ring.params.get("config", "all-pass"),
        width_nm=stack.width_nm,
        polarization=stack.polarization,
    )
    thermal = _ambient_corners(
        stack,
        kappa0=kappa0,
        length_um=length_um,
        kappa_design=kappa,
        resonance_nm=float(ring_result["resonance_nm"]),
        n_g=float(mode["n_g"]),
        dndt=dndt,
    )
    metrics.update(
        {
            "q": float(ring_result["q"]),
            "q_intrinsic": float(ring_result["q_intrinsic"]),
            "q_coupling": float(ring_result["q_coupling"]),
            "sensitivity_nm_per_riu": float(ring_result["sensitivity_nm_per_riu"]),
            "extinction_db": float(ring_result["extinction_db"]),
            "lod_riu": None if ring_result["lod_riu"] is None else float(ring_result["lod_riu"]),
            "fom": _fom(
                float(ring_result["sensitivity_nm_per_riu"]),
                float(ring_result["resonance_nm"]),
                float(ring_result["q"]),
            ),
            "resonance_nm": float(ring_result["resonance_nm"]),
            "coupling_regime": ring_result["coupling_regime"],
            "round_trip_amplitude": float(ring_result["round_trip_amplitude"]),
            "kappa_critical": float(
                kappa_for_critical(
                    ring_result["round_trip_amplitude"],
                    ring.params.get("config", "all-pass"),
                )
            ),
            "t_through": float(ring_result["t_through"]),
            "t_drop": None if ring_result["t_drop"] is None else float(ring_result["t_drop"]),
            "worst_abs_dlambda_nm": thermal["worst_abs_dlambda_nm"],
            "worst_abs_dkappa": thermal["worst_abs_dkappa"],
            "bend_loss_db_per_cm": float(
                bend_loss_db_per_cm(
                    float(ring.params["radius_um"]), stack.width_nm, stack.polarization
                )
            ),
        }
    )
    return metrics


def system_loss(metrics: dict, objective: SystemObjective) -> float:
    """Scalar the inner loop minimizes. A failed mode is a large penalty."""
    if metrics.get("error"):
        return 1.0e6
    loss = 0.0
    kappa_target = objective.kappa_target
    if objective.match_critical and metrics.get("kappa_critical") is not None:
        kappa_target = float(metrics["kappa_critical"])
    if objective.kappa_weight and kappa_target is not None and metrics.get("kappa") is not None:
        scale = max(float(kappa_target), 1e-3)
        mismatch = (float(metrics["kappa"]) - float(kappa_target)) / scale
        loss += float(objective.kappa_weight) * mismatch * mismatch
    if objective.q_weight and objective.q_target and metrics.get("q"):
        mismatch = (float(metrics["q"]) - float(objective.q_target)) / float(objective.q_target)
        loss += float(objective.q_weight) * mismatch * mismatch
    if objective.sensitivity_weight and metrics.get("sensitivity_nm_per_riu") is not None:
        loss -= float(objective.sensitivity_weight) * (
            float(metrics["sensitivity_nm_per_riu"]) / _SENSITIVITY_SCALE
        )
    if objective.extinction_weight and metrics.get("extinction_db") is not None:
        shortfall = max(0.0, float(objective.extinction_target_db) - float(metrics["extinction_db"]))
        loss += float(objective.extinction_weight) * shortfall / max(objective.extinction_target_db, 1e-6)
    if objective.thermal_lambda_weight and metrics.get("worst_abs_dlambda_nm") is not None:
        loss += float(objective.thermal_lambda_weight) * (
            float(metrics["worst_abs_dlambda_nm"]) / _THERMAL_LAMBDA_SCALE
        )
    if objective.thermal_kappa_weight and metrics.get("worst_abs_dkappa") is not None:
        loss += float(objective.thermal_kappa_weight) * (
            float(metrics["worst_abs_dkappa"]) / _THERMAL_KAPPA_SCALE
        )
    if objective.lod_weight and metrics.get("lod_riu"):
        loss += float(objective.lod_weight) * float(metrics["lod_riu"]) / _LOD_SCALE
    if objective.fom_weight and metrics.get("fom"):
        loss -= float(objective.fom_weight) * (float(metrics["fom"]) / _FOM_SCALE)
    return float(loss)


def _fom(sensitivity: float, wavelength_nm: float, q: float | None) -> float | None:
    """S divided by the linewidth λ/Q. Same figure as the sensing benchmark."""
    if q is None or not np.isfinite(q) or q <= 0.0 or wavelength_nm <= 0.0:
        return None
    return float(sensitivity) * float(q) / float(wavelength_nm)


def inner_tune(
    graph: PhotonicGraph,
    stack: Stack | None = None,
    objective: SystemObjective | None = None,
    *,
    steps: int = 12,
    step_size: float = 0.03,
    free: set[tuple[str, str]] | None = None,
    freeze: set[tuple[str, str]] | None = None,
    fabrication_aware: bool = True,
    rules: DesignRules | None = None,
    dilation_radius: float = _BIAS_UM,
    erosion_radius: float = _BIAS_UM,
    fabrication_weight: float = _FABRICATION_WEIGHT,
) -> dict:
    """Inner level: Adam on free device parameters of one DAG.

    With ``fabrication_aware``, each trial jointly scores the eroded,
    nominal, and dilated sensor and the foundry MFS penalty of those copies.
    """
    stack = stack or Stack()
    objective = objective or SystemObjective()
    rules = default_design_rules() if rules is None else rules
    start = graph.copy()
    bound = bind(start, system_specs(objective), free=free, freeze=freeze)
    initial = bound.pack()
    score = dict(
        fabrication_aware=fabrication_aware,
        rules=rules,
        dilation_radius=dilation_radius,
        erosion_radius=erosion_radius,
        fabrication_weight=fabrication_weight,
    )
    initial_loss, _initial_metrics = _loss_at(start, bound, initial, stack, objective, **score)
    best_coords = np.array(initial, dtype=float, copy=True)
    best_loss = float(initial_loss)

    if initial.size == 0:
        tuned = start
        history = [initial_loss]
        final = initial
    else:
        def objective_and_grad(coords: np.ndarray):
            nonlocal best_coords, best_loss
            coords = np.asarray(coords, dtype=float)
            value = _loss_at(start, bound, coords, stack, objective, **score)[0]
            if np.isfinite(value) and float(value) < best_loss:
                best_loss = float(value)
                best_coords = np.array(coords, dtype=float, copy=True)
            grad = np.zeros_like(coords)
            for index in range(coords.size):
                hi = min(1.0, float(coords[index]) + _FD_EPS)
                lo = max(0.0, float(coords[index]) - _FD_EPS)
                if hi <= lo:
                    continue
                above = coords.copy()
                below = coords.copy()
                above[index] = hi
                below[index] = lo
                # One-sided at a bound, central in the interior.
                if hi > coords[index] and lo < coords[index]:
                    high = _loss_at(start, bound, above, stack, objective, **score)[0]
                    low = _loss_at(start, bound, below, stack, objective, **score)[0]
                    grad[index] = (high - low) / (hi - lo)
                elif hi > coords[index]:
                    high = _loss_at(start, bound, above, stack, objective, **score)[0]
                    grad[index] = (high - value) / (hi - float(coords[index]))
                else:
                    low = _loss_at(start, bound, below, stack, objective, **score)[0]
                    grad[index] = (value - low) / (float(coords[index]) - lo)
            return value, grad

        final, history = adam_optimize(
            objective_and_grad,
            initial,
            jac=True,
            step_size=step_size,
            Nsteps=int(steps),
            bounds=(0.0, 1.0),
            direction="min",
        )
        final_loss, _metrics = _loss_at(start, bound, final, stack, objective, **score)
        if np.isfinite(final_loss) and float(final_loss) < best_loss:
            best_loss = float(final_loss)
            best_coords = np.array(final, dtype=float, copy=True)
        tuned = bound.apply(start, best_coords)
        history = [float(item) for item in history]
        history.append(float(best_loss))

    tuned_bound = bound.sync(tuned)
    loss, metrics, joint = _loss_at(start, bound, tuned_bound.pack(), stack, objective, report=True, **score)
    result = {
        "loss": float(loss),
        "initial_loss": float(initial_loss),
        "history": [float(item) for item in history],
        "metrics": metrics,
        "parameters": _with_initial(bound, tuned_bound),
        "graph": tuned.to_dict(),
        "steps": int(steps) if initial.size else 0,
        "fabrication_aware": bool(fabrication_aware),
    }
    report_joint = joint
    if report_joint is None:
        report_joint = evaluate_realizations(
            tuned,
            stack,
            objective,
            rules=rules,
            dilation_radius=dilation_radius,
            erosion_radius=erosion_radius,
            fabrication_weight=fabrication_weight,
        )
    result["worst_case"] = report_joint["worst_case"]
    result["fabrication"] = report_joint["fabrication"]
    result["realizations"] = {
        name: {
            "optical": row["optical"],
            "fabrication": row["fabrication"],
            "invalid": row["invalid"],
            "gap_nm": row["gap_nm"],
            "width_nm": row["width_nm"],
            "kappa": None if row["metrics"].get("kappa") is None else float(row["metrics"]["kappa"]),
        }
        for name, row in report_joint["realizations"].items()
    }
    for name, row in result["realizations"].items():
        src = report_joint["realizations"][name]
        metrics_row = src["metrics"]
        row["radius_um"] = src.get("radius_um")
        row["inner_radius_um"] = src.get("inner_radius_um")
        row["q"] = None if metrics_row.get("q") is None else float(metrics_row["q"])
        row["sensitivity_nm_per_riu"] = (
            None
            if metrics_row.get("sensitivity_nm_per_riu") is None
            else float(metrics_row["sensitivity_nm_per_riu"])
        )
        row["fom"] = None if metrics_row.get("fom") is None else float(metrics_row["fom"])
        row["passed"] = _corner_passed(src)
    result["layout"] = sensor_layout(tuned, stack, report_joint)
    result["yield"] = estimate_sensor_yield(
        tuned,
        stack,
        rules=rules,
        dilation_radius=dilation_radius,
        erosion_radius=erosion_radius,
        joint=report_joint,
    )
    return result


def run_inverse(
    stack: Stack | None = None,
    config: str = "all-pass",
    *,
    graphs: list[PhotonicGraph] | None = None,
    objective: SystemObjective | None = None,
    steps: int = 12,
    step_size: float = 0.03,
    free: set[tuple[str, str]] | None = None,
    freeze: set[tuple[str, str]] | None = None,
    fabrication_aware: bool = True,
    rules: DesignRules | None = None,
    dilation_radius: float = _BIAS_UM,
    erosion_radius: float = _BIAS_UM,
    fabrication_weight: float = _FABRICATION_WEIGHT,
) -> dict:
    """Outer level over candidate DAGs, inner level inside each one.

    ``config`` is ``all-pass``, ``add-drop``, or ``both`` when ``graphs`` is
    omitted. The selected candidate is the one with the lowest inner loss.
    """
    stack = stack or Stack()
    objective = objective or SystemObjective()
    if graphs is None:
        if config == "both":
            graphs = [sensor_graph("all-pass"), sensor_graph("add-drop")]
        elif config in ("all-pass", "add-drop"):
            graphs = [sensor_graph(config)]
        else:
            raise ValueError("config must be 'all-pass', 'add-drop', or 'both'")

    candidates = [
        inner_tune(
            graph,
            stack,
            objective,
            steps=steps,
            step_size=step_size,
            free=free,
            freeze=freeze,
            fabrication_aware=fabrication_aware,
            rules=rules,
            dilation_radius=dilation_radius,
            erosion_radius=erosion_radius,
            fabrication_weight=fabrication_weight,
        )
        for graph in graphs
    ]
    best = min(range(len(candidates)), key=lambda index: candidates[index]["loss"])
    for index, candidate in enumerate(candidates):
        candidate["selected"] = index == best
    winner = candidates[best]
    return {
        "selected": winner["graph"]["name"],
        "levels": {
            "outer": "discrete DAG architecture",
            "inner": "continuous device parameters",
        },
        "loss": winner["loss"],
        "initial_loss": winner["initial_loss"],
        "metrics": winner["metrics"],
        "parameters": winner["parameters"],
        "graph": winner["graph"],
        "candidates": candidates,
        "fabrication_aware": winner.get("fabrication_aware", False),
        "worst_case": winner.get("worst_case"),
        "fabrication": winner.get("fabrication"),
        "realizations": winner.get("realizations"),
        "layout": winner.get("layout"),
        "yield": winner.get("yield"),
        "history": winner.get("history"),
    }


def ring_design_parameters(graph: PhotonicGraph) -> set[tuple[str, str]]:
    """Radius of every ring, plus the gap and length of every coupler."""
    free: set[tuple[str, str]] = set()
    for node in graph.nodes.values():
        if node.kind == "ring":
            free.add((node.id, "radius_um"))
        elif node.kind == "coupler":
            free.add((node.id, "gap_nm"))
            free.add((node.id, "length_um"))
    return free


def ring_objective(graph: PhotonicGraph, stack: Stack, objective: SystemObjective | None = None) -> SystemObjective:
    """Sensing objective for the ring loop: critical κ plus the figure of merit."""
    if objective is not None:
        return objective
    metrics = forward(graph, stack)
    target = metrics.get("kappa_critical")
    if target is None or not np.isfinite(target) or target <= 0.0:
        target = 0.1
    # FOM grows quickly if the ring is under-coupled, so the κ match and the
    # extinction floor have to stay expensive enough that the loop keeps a
    # usable resonance. Critical κ is taken from the current ring, not frozen
    # at the start radius.
    return SystemObjective(
        kappa_weight=2000.0,
        kappa_target=float(target),
        match_critical=True,
        fom_weight=1.0,
        extinction_weight=50.0,
        extinction_target_db=10.0,
    )


def seed_critical_couplers(graph: PhotonicGraph, stack: Stack) -> PhotonicGraph:
    """Place each free coupler on the current ring's critical κ.

    Gap is preferred when that κ is reachable at the present length.
    Otherwise the interaction length is set. Locked coupler parameters stay.
    """
    metrics = forward(graph, stack)
    target = metrics.get("kappa_critical")
    seeded = graph.copy()
    if target is None or not np.isfinite(target) or target <= 0.0:
        return seeded
    for node in seeded.nodes.values():
        if node.kind != "coupler":
            continue
        geo = geometry_for_kappa(
            float(target),
            float(node.params["gap_nm"]),
            float(node.params["length_um"]),
            stack.width_nm,
            stack.height_nm,
            stack.wavelength_nm,
            stack.polarization,
        )
        gap_locked = (node.id, "gap_nm") in seeded.locks
        length_locked = (node.id, "length_um") in seeded.locks
        if not gap_locked and geo.get("gap_nm") is not None:
            node.params["gap_nm"] = float(geo["gap_nm"])
        elif not length_locked:
            node.params["length_um"] = float(geo["length_um"])
    return seeded


def run_ring_inverse(
    stack: Stack | None = None,
    config: str = "all-pass",
    *,
    graphs: list[PhotonicGraph] | None = None,
    objective: SystemObjective | None = None,
    steps: int = 12,
    step_size: float = 0.01,
    free: set[tuple[str, str]] | None = None,
    freeze: set[tuple[str, str]] | None = None,
    fabrication_aware: bool = True,
    rules: DesignRules | None = None,
    dilation_radius: float = _BIAS_UM,
    erosion_radius: float = _BIAS_UM,
    fabrication_weight: float = _FABRICATION_WEIGHT,
) -> dict:
    """Inverse-design the ring radius and couplers against fabricated corners.

    Each trial scores eroded, nominal, and dilated copies. Optical loss is
    the worst figure of merit and critical-coupling error of those copies.
    Foundry MFS penalties on the same copies are added with
    ``fabrication_weight``.
    """
    stack = stack or Stack()
    if graphs is None:
        if config == "both":
            graphs = [sensor_graph("all-pass"), sensor_graph("add-drop")]
        elif config in ("all-pass", "add-drop"):
            graphs = [sensor_graph(config)]
        else:
            raise ValueError("config must be 'all-pass', 'add-drop', or 'both'")
    graphs = [seed_critical_couplers(graph, stack) for graph in graphs]
    probe = graphs[0]
    objective = ring_objective(probe, stack, objective)
    if free is None:
        free = set()
        for graph in graphs:
            free |= ring_design_parameters(graph)
    result = run_inverse(
        stack,
        config=config,
        graphs=graphs,
        objective=objective,
        steps=steps,
        step_size=step_size,
        free=free,
        freeze=freeze,
        fabrication_aware=fabrication_aware,
        rules=rules,
        dilation_radius=dilation_radius,
        erosion_radius=erosion_radius,
        fabrication_weight=fabrication_weight,
    )
    result["loop"] = "ring"
    result["objective"] = {
        "kappa_weight": float(objective.kappa_weight),
        "kappa_target": None if objective.kappa_target is None else float(objective.kappa_target),
        "match_critical": bool(objective.match_critical),
        "fom_weight": float(objective.fom_weight),
        "extinction_weight": float(objective.extinction_weight),
        "extinction_target_db": float(objective.extinction_target_db),
    }
    return result


def _loss_at(
    graph: PhotonicGraph,
    bound: ParameterSet,
    scaled: np.ndarray,
    stack: Stack,
    objective: SystemObjective,
    *,
    fabrication_aware: bool = True,
    rules: DesignRules | None = None,
    dilation_radius: float = _BIAS_UM,
    erosion_radius: float = _BIAS_UM,
    fabrication_weight: float = _FABRICATION_WEIGHT,
    report: bool = False,
):
    realized = bound.apply(graph, scaled)
    metrics = forward(realized, stack)
    if fabrication_aware:
        joint = evaluate_realizations(
            realized,
            stack,
            objective,
            rules=rules,
            dilation_radius=dilation_radius,
            erosion_radius=erosion_radius,
            fabrication_weight=fabrication_weight,
        )
        value = float(joint["objective"])
        if report:
            return value, metrics, joint
        return value, metrics
    value = system_loss(metrics, objective)
    if not np.isfinite(value):
        value = 1.0e6
    if report:
        return float(value), metrics, None
    return float(value), metrics


def _with_initial(initial: ParameterSet, tuned: ParameterSet) -> dict:
    device = []
    for before, after in zip(initial.device, tuned.device):
        row = after.to_dict()
        row["initial"] = float(before.value)
        device.append(row)
    return {
        "device": device,
        "system": [spec.to_dict() for spec in tuned.system],
        "free": [
            {"node_id": spec.node_id, "key": spec.key, "scaled": spec.to_scaled(spec.value)}
            for spec in tuned.free_device
        ],
    }


def _ambient_corners(
    stack: Stack,
    *,
    kappa0: float,
    length_um: float,
    kappa_design: float,
    resonance_nm: float,
    n_g: float,
    dndt: float,
) -> dict:
    """Uniform chip ΔT. Same compact dn/dT as the circuit thermal corners, no heater PDE."""
    worst_lambda = 0.0
    worst_kappa = 0.0
    for delta_t in CORNERS_K:
        kappa_t = kappa_from_kappa0(kappa0_at(kappa0, dndt, stack.n_clad, delta_t), length_um)
        shift = resonance_shift_nm(resonance_nm, n_g, dndt, delta_t)
        worst_lambda = max(worst_lambda, abs(shift))
        worst_kappa = max(worst_kappa, abs(kappa_t - kappa_design))
    return {
        "worst_abs_dlambda_nm": float(worst_lambda),
        "worst_abs_dkappa": float(worst_kappa),
    }
