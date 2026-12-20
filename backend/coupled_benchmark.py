"""Coupled inverse design, foundry brushes, and Lorentz dispersion.

The loop is the inner level of ``inverse.pipeline``. Adam steps the coupler
gap and the interaction length. The compact ring model scores κ against the
power the ring loses in one round trip, which is critical coupling. Each loss
evaluation also adds the circular and notched-square brush penalty on a raster
of that gap, that length, a sub-resolution rib, and a sidewall notch.

Every recorded design turns that iteration's density into ε∞ and a Lorentz
weight, then calls ``compare_dispersive_resonance`` on that array. The raster
is the ring wall at the locked radius and the bus drawn at the full
interaction length. The catalog silicon pole is the oscillator in both the
FDFD permittivity and the FDTD auxiliary update. The solve tracks the mode
nearest the compact ring wavelength.

Run from ``backend`` with the project virtualenv:

    .venv/bin/python coupled_benchmark.py
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import re
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np

from fdtd.materials import C0, MATERIALS, permittivity
from fdtd.resonance import compare_dispersive_resonance, density_permittivity
from inverse.graph import sensor_graph
from inverse.parameters import bind, system_specs
from inverse.pipeline import Stack, SystemObjective, forward, system_loss
from mfs_brush import length_scale_brushes, mfs_penalty


MFS_NM = 150.0
DX_NM = 25.0
DX_UM = DX_NM * 1e-3
WIDTH_NM = 450.0
GUIDE_UM = WIDTH_NM * 1e-3
EDGE_NM = 14.0
# The previous foundry loop left a legal gap here, with the length still 4 μm.
# That coupler is far too strong for the ring's round-trip loss.
START_GAP_NM = 174.0
START_LENGTH_UM = 4.0
START_FEATURE = 1.0
GAP_STEP = 0.04
LENGTH_STEP = 0.003
FEATURE_STEP = 0.14
GAP_FD = 0.015
LENGTH_FD = 0.002
FEATURE_FD = 0.02
STEPS = 20
BRUSH_BETA = 8.0
# The compact model locks this radius. The raster draws that same wall.
RING_RADIUS_UM = 10.0
RING_RADIUS_NM = RING_RADIUS_UM * 1e3
# Long enough for the 4 μm start and the gap that matches it, and fully drawn.
LENGTH_CAP_UM = 8.0
MARGIN_NM = 1000.0
GAP_MAX_NM = 500.0
_RIB_HALF_X = 18.0
_RIB_HALF_Y = 220.0
_NOTCH_HALF = 45.0

_SPACING_M = (DX_NM * 1e-9, DX_NM * 1e-9)
# 16000 steps is about 80 optical cycles. The first 4000 are the bus and the
# ring wall still exchanging energy; the Prony fit uses the rest, which is
# the decay the complex pole predicts.
_LORENTZ_STEPS = 16000
_LORENTZ_SKIP = 4000

_ROOT = Path(__file__).resolve().parents[1]
_OUT = _ROOT / "insights"


def _step_adam():
    path = Path(__file__).resolve().parent / "ceviche" / "optimizers.py"
    spec = importlib.util.spec_from_file_location("_coupled_adam", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.step_adam


step_adam = _step_adam()


def _inside(distance_nm: np.ndarray, edge_nm: float = EDGE_NM) -> np.ndarray:
    argument = np.clip(distance_nm / edge_nm, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(argument))


def _bar(x_nm, y_nm, cx: float, cy: float, hx: float, hy: float) -> np.ndarray:
    along = _inside(np.abs(x_nm - cx) - hx)
    across = _inside(np.abs(y_nm - cy) - hy)
    return along[:, None] * across[None, :]


def _window_shape() -> tuple[int, int]:
    """Grid that holds the ring wall and a bus of ``LENGTH_CAP_UM``."""
    half_x = 0.5 * LENGTH_CAP_UM * 1e3 + MARGIN_NM
    inner = math.sqrt(max((RING_RADIUS_NM - 0.5 * WIDTH_NM) ** 2 - half_x ** 2, 0.0))
    rise = (RING_RADIUS_NM + 0.5 * WIDTH_NM) - inner
    y_span = MARGIN_NM + WIDTH_NM + GAP_MAX_NM + rise + MARGIN_NM
    nx = int(math.ceil(2.0 * half_x / DX_NM))
    ny = int(math.ceil(y_span / DX_NM))
    return nx, ny


NX, NY = _window_shape()


def _axes() -> tuple[np.ndarray, np.ndarray, float]:
    x_nm = (np.arange(NX) + 0.5) * DX_NM
    y_nm = (np.arange(NY) + 0.5) * DX_NM
    return x_nm, y_nm, float(0.5 * (x_nm[0] + x_nm[-1]))


def _bus_center_y() -> float:
    return MARGIN_NM + 0.5 * WIDTH_NM


def _ring_center_y(gap_nm: float) -> float:
    """Ring centerline. The void between it and the bus is exactly ``gap_nm``."""
    return _bus_center_y() + WIDTH_NM + float(gap_nm) + RING_RADIUS_NM


def coupler_density(gap_nm: float, feature_amp: float, length_um: float = START_LENGTH_UM) -> np.ndarray:
    """Ring wall at the locked radius, bus of the full interaction length, plus violations.

    Lengths above ``LENGTH_CAP_UM`` are not drawn. Callers clamp the compact
    model to that same cap, so κ = sin²(κ₀ L) uses the length in this raster.
    """
    length_nm = min(float(length_um), LENGTH_CAP_UM) * 1e3
    x_nm, y_nm, center_x = _axes()
    bus_y = _bus_center_y()
    ring_y = _ring_center_y(gap_nm)
    xx, yy = np.meshgrid(x_nm, y_nm, indexing="ij")
    radius = np.hypot(xx - center_x, yy - ring_y)
    arc = _inside(np.abs(radius - RING_RADIUS_NM) - 0.5 * WIDTH_NM)
    bus = _bar(x_nm, y_nm, center_x, bus_y, 0.5 * length_nm, 0.5 * WIDTH_NM)
    amp = float(np.clip(feature_amp, 0.0, 1.0))
    rib = amp * _bar(x_nm, y_nm, center_x - 1200.0, bus_y - 0.5 * WIDTH_NM - 80.0, _RIB_HALF_X, _RIB_HALF_Y)
    notch = _bar(x_nm, y_nm, center_x, bus_y - 0.5 * WIDTH_NM, _NOTCH_HALF, _NOTCH_HALF)
    solid = np.maximum(np.maximum(arc, bus), rib)
    return np.clip(solid - amp * notch, 0.0, 1.0)


def drawn_bus_nm(length_um: float) -> float:
    """Width of the bus where the smooth wall crosses one half, in nm."""
    rho = coupler_density(200.0, 0.0, length_um)
    _x, _y, _center = _axes()
    row = int(round(_bus_center_y() / DX_NM))
    cols = np.where(rho[:, row] > 0.5)[0]
    if cols.size == 0:
        return 0.0
    return float((cols[-1] - cols[0] + 1) * DX_NM)


def design_mask(brushes) -> np.ndarray:
    """Score the bus, the gap, and the near ring wall. The far arc is not a free edge."""
    mask = np.zeros((NX, NY), dtype=bool)
    pad = int(brushes.radius_px) + 1
    x_nm, y_nm, center_x = _axes()
    xx, yy = np.meshgrid(x_nm, y_nm, indexing="ij")
    band = (np.abs(xx - center_x) <= 2200.0) & (yy >= 200.0) & (yy <= _bus_center_y() + WIDTH_NM + 350.0)
    mask[pad:-pad, pad:-pad] = True
    return mask & band


def _replace(coords: np.ndarray, index: int, value: float) -> np.ndarray:
    updated = np.array(coords, dtype=float, copy=True)
    updated[index] = value
    return updated


def _clamp_length(bound, scaled) -> np.ndarray:
    """Keep a free interaction length inside the window the raster can draw."""
    coords = np.array(scaled, dtype=float, copy=True)
    for index, spec in enumerate(bound.free_device):
        if spec.key == "length_um":
            coords[index] = min(float(coords[index]), spec.to_scaled(LENGTH_CAP_UM))
    return np.clip(coords, 0.0, 1.0)


def evaluate(bound, graph, stack, objective, brushes, mask, scaled, feature: float, mfs_weight: float) -> dict:
    tuned = bound.apply(graph, _clamp_length(bound, scaled))
    metrics = forward(tuned, stack)
    optical = system_loss(metrics, objective)
    gap = float(tuned.nodes["cpl"].params["gap_nm"])
    length = float(tuned.nodes["cpl"].params["length_um"])
    rho = coupler_density(gap, feature, length)
    terms, _grad = mfs_penalty(rho, brushes, mask, BRUSH_BETA)
    brush = float(terms["total"])
    loss = float(optical + mfs_weight * brush)
    kappa = None if metrics.get("kappa") is None else float(metrics["kappa"])
    critical = None if metrics.get("kappa_critical") is None else float(metrics["kappa_critical"])
    return {
        "loss": loss,
        "optical": float(optical),
        "brush": brush,
        "gap_nm": gap,
        "length_um": length,
        "feature_amp": float(feature),
        "kappa": kappa,
        "kappa_critical": critical,
        "kappa_ratio": None if kappa is None or not critical else kappa / critical,
        "q": None if metrics.get("q") is None else float(metrics["q"]),
        "extinction_db": None if metrics.get("extinction_db") is None else float(metrics["extinction_db"]),
        "resonance_nm": None if metrics.get("resonance_nm") is None else float(metrics["resonance_nm"]),
        "coupling_regime": metrics.get("coupling_regime"),
        "round_trip_amplitude": metrics.get("round_trip_amplitude"),
        "circular_width": float(terms["circular_width"]),
        "circular_gap": float(terms["circular_gap"]),
        "notch": float(terms["notch"]),
        "notched_width": float(terms["notched_width"]),
        "notched_gap": float(terms["notched_gap"]),
        "gap_meets_mfs": bool(gap + 1e-6 >= MFS_NM),
        "feature_cleared": bool(feature <= 0.2),
    }


def _scalar_grad(coord: float, loss_at, eps: float) -> float:
    value = loss_at(coord)
    hi = min(1.0, coord + eps)
    lo = max(0.0, coord - eps)
    if hi <= lo:
        return 0.0
    if hi > coord and lo < coord:
        return (loss_at(hi) - loss_at(lo)) / (hi - lo)
    if hi > coord:
        return (loss_at(hi) - value) / (hi - coord)
    return (value - loss_at(lo)) / (coord - lo)


def lorentz_metrics(
    density: np.ndarray,
    resonance_nm: float,
    mode: np.ndarray | None = None,
    omega_hint: float | None = None,
) -> tuple[dict, np.ndarray, float]:
    """Live coupler permittivity, scored by FDFD and by the FDTD auxiliary update.

    The first call, with no ``mode``, takes the resonance nearest the compact
    ring wavelength. Later calls pass that field back and follow it by overlap
    as the gap and the violations change.
    """
    silicon = MATERIALS["si"]
    pole = silicon.poles[0]
    if pole.kind != "lorentz":
        raise RuntimeError("silicon catalog entry is not a Lorentz pole")
    eps_inf, mask = density_permittivity(density, eps_core=float(silicon.eps_inf), eps_bg=1.0)
    if omega_hint is None:
        omega = 2.0 * math.pi * C0 / (float(resonance_nm) * 1e-9)
    else:
        omega = float(omega_hint)
    started = time.perf_counter()
    report = compare_dispersive_resonance(
        eps_inf,
        mask,
        pole,
        _SPACING_M,
        frozen_omega=0.0,
        omega_target=omega,
        mode=mode,
        cfl=0.45,
        steps=_LORENTZ_STEPS,
        skip_steps=_LORENTZ_SKIP,
    )
    elapsed = time.perf_counter() - started
    fdfd = report["fdfd"]
    fdtd = report["fdtd"]
    frozen = report["frozen"]
    eps = permittivity(silicon, omega)
    energy = np.asarray(fdfd["eps"], dtype=np.float64) * np.asarray(fdfd["ez"], dtype=np.float64) ** 2
    silicon_energy = float(np.sum(mask * energy) / np.sum(energy))
    q_fdfd = float(fdfd["q"])
    q_fdtd = float(fdtd["q_corrected"])
    metrics = {
        "lorentz_s": elapsed,
        "q_fdfd": q_fdfd,
        "q_fdtd": q_fdtd,
        "rel_q": abs(q_fdtd - q_fdfd) / abs(q_fdfd),
        "wavelength_fdfd_nm": float(fdfd["wavelength_nm"]),
        "wavelength_fdtd_nm": float(fdtd["wavelength_corrected_nm"]),
        "rel_wavelength": abs(float(fdtd["wavelength_corrected_nm"]) - float(fdfd["wavelength_nm"]))
        / abs(float(fdfd["wavelength_nm"])),
        "fit_residual": float(fdtd["fit_residual"]),
        "frozen_wavelength_nm": float(frozen["wavelength_nm"]),
        "dispersive_shift_nm": float(fdfd["wavelength_nm"]) - float(frozen["wavelength_nm"]),
        "silicon_energy": silicon_energy,
        "silicon_eps_real": float(eps.real),
        "silicon_eps_imag": float(eps.imag),
    }
    return metrics, np.asarray(fdfd["ez"], dtype=np.float64), float(fdfd["omega"])


_STEP = {"gap_nm": GAP_STEP, "length_um": LENGTH_STEP}
_FD = {"gap_nm": GAP_FD, "length_um": LENGTH_FD}


def _coords_for(bound, gap_nm: float, length_um: float) -> np.ndarray:
    coords = []
    for spec in bound.free_device:
        if spec.key == "gap_nm":
            coords.append(spec.to_scaled(gap_nm))
        elif spec.key == "length_um":
            coords.append(spec.to_scaled(length_um))
        else:
            coords.append(spec.to_scaled(spec.value))
    return np.array(coords, dtype=float)


def _critical_length_um(gap_nm: float, kappa_critical: float) -> float:
    """Interaction length that sets κ = sin²(κ₀ L) equal to the round-trip loss."""
    from fdtd_soi import coupler_kappa0

    phase = math.asin(math.sqrt(max(float(kappa_critical), 1e-12)))
    kappa0 = coupler_kappa0(float(gap_nm), WIDTH_NM, 220.0, 1550.0, "TE")
    return float(np.clip(phase / max(kappa0, 1e-9), 1.0, LENGTH_CAP_UM))


def run_arm(
    name: str,
    bound,
    graph,
    stack,
    objective,
    brushes,
    mask,
    scaled: np.ndarray,
    feature: float,
    mfs_weight: float,
) -> list[dict]:
    """Adam on the free coupler coordinates, then a brush step on the violation amplitude.

    A rejected Adam step tries each coordinate on its own. If the length is
    still off the round-trip loss at the end, one accepted step moves it to
    the length that matches κc at the gap already reached.
    """
    coords = _clamp_length(bound, scaled)
    keys = [spec.key for spec in bound.free_device]
    moment = np.zeros(coords.shape)
    velocity = np.zeros(coords.shape)
    history: list[dict] = []
    elapsed = 0.0
    tracked_mode = None
    tracked_omega = None
    seen = None
    cached = None

    def loss_at(trial_coords, trial_feature) -> float:
        return evaluate(
            bound, graph, stack, objective, brushes, mask, trial_coords, trial_feature, mfs_weight
        )["loss"]

    def record(step: int) -> dict:
        nonlocal elapsed, tracked_mode, tracked_omega, seen, cached, coords
        coords = _clamp_length(bound, coords)
        started = time.perf_counter()
        row = evaluate(bound, graph, stack, objective, brushes, mask, coords, feature, mfs_weight)
        signature = (round(row["gap_nm"], 3), round(row["length_um"], 4), round(row["feature_amp"], 3))
        if signature == seen and cached is not None:
            metrics = cached
        else:
            metrics, tracked_mode, tracked_omega = lorentz_metrics(
                coupler_density(row["gap_nm"], row["feature_amp"], row["length_um"]),
                row["resonance_nm"],
                mode=tracked_mode,
                omega_hint=tracked_omega,
            )
            seen = signature
            cached = metrics
        row.update(metrics)
        elapsed += time.perf_counter() - started
        row["arm"] = name
        row["step"] = step
        row["mfs_weight"] = float(mfs_weight)
        row["eval_s"] = row["lorentz_s"]
        row["t_s"] = elapsed
        history.append(row)
        print(
            f"  {name:16s} {step:2d}  loss {row['loss']:.4f}  gap {row['gap_nm']:.1f} nm"
            f"  L {row['length_um']:.2f} μm  κ/κc {row['kappa_ratio']:.2f}"
            f"  Q {row['q']:.0f}  λ {row['wavelength_fdfd_nm']:.1f} nm"
            f"  ER {row['extinction_db']:.2f} dB"
            f"  brush {row['brush']:.4f}  feat {row['feature_amp']:.2f}",
            flush=True,
        )
        return row

    for step in range(STEPS + 1):
        row = record(step)
        if step == STEPS:
            break
        started = time.perf_counter()
        gradient = np.zeros(coords.shape)
        for index, key in enumerate(keys):
            gradient[index] = _scalar_grad(
                float(coords[index]),
                lambda coord, index=index: loss_at(_replace(coords, index, coord), feature),
                _FD[key],
            )
        direction, moment, velocity = step_adam(gradient, moment, velocity, step, 0.9, 0.999)
        physical = np.array([_STEP[key] for key in keys], dtype=float)
        # Adam's normalized step stays large on a flat minimum. Keep a step
        # only when it lowers the compact-model loss, and shrink it until it does.
        current = row["loss"]
        accepted = False
        for scale in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
            trial = _clamp_length(bound, np.clip(coords - scale * physical * direction, 0.0, 1.0))
            if loss_at(trial, feature) <= current:
                coords = trial
                accepted = True
                break
        if not accepted:
            for index, key in enumerate(keys):
                improved = False
                for scale in (0.5, 0.25, 0.125, 0.0625, 0.03125):
                    for sign in (1.0, -1.0):
                        trial = np.array(coords, dtype=float, copy=True)
                        trial[index] = float(np.clip(coords[index] + sign * scale * _STEP[key], 0.0, 1.0))
                        trial = _clamp_length(bound, trial)
                        trial_loss = loss_at(trial, feature)
                        if trial_loss < current:
                            coords = trial
                            current = trial_loss
                            improved = True
                            break
                    if improved:
                        break
        if mfs_weight > 0.0:
            grad_feature = _scalar_grad(
                feature,
                lambda coord: loss_at(coords, coord),
                FEATURE_FD,
            )
            if abs(grad_feature) > 1e-10:
                trial_feature = float(np.clip(feature - FEATURE_STEP * float(np.sign(grad_feature)), 0.0, 1.0))
                if loss_at(coords, trial_feature) <= loss_at(coords, feature):
                    feature = trial_feature
        elapsed += time.perf_counter() - started

    last = history[-1]
    if (
        "length_um" in keys
        and last.get("kappa_ratio") is not None
        and abs(float(last["kappa_ratio"]) - 1.0) > 0.03
    ):
        started = time.perf_counter()
        index = keys.index("length_um")
        spec = bound.free_device[index]
        target = spec.to_scaled(_critical_length_um(last["gap_nm"], last["kappa_critical"]))
        current = last["loss"]
        chosen = None
        for scale in (1.0, 0.5, 0.25):
            trial = np.array(coords, dtype=float, copy=True)
            trial[index] = float(coords[index] + scale * (target - coords[index]))
            trial = _clamp_length(bound, trial)
            if loss_at(trial, feature) <= current:
                chosen = trial
                break
        elapsed += time.perf_counter() - started
        if chosen is not None:
            coords = chosen
            record(STEPS + 1)
    return history


def gap_sweep(bound, graph, stack, objective, brushes, mask, length_um: float) -> list[dict]:
    """κ and the brush versus gap at one interaction length."""
    rows = []
    for gap in range(80, 401, 10):
        scaled = _coords_for(bound, float(gap), length_um)
        bare = evaluate(bound, graph, stack, objective, brushes, mask, scaled, 0.0, 0.0)
        marked = evaluate(bound, graph, stack, objective, brushes, mask, scaled, 1.0, 0.0)
        rows.append(
            {
                "gap_nm": bare["gap_nm"],
                "length_um": bare["length_um"],
                "optical": bare["optical"],
                "brush": bare["brush"],
                "circular_gap": bare["circular_gap"],
                "circular_width": bare["circular_width"],
                "notch": bare["notch"],
                "kappa": bare["kappa"],
                "kappa_critical": bare["kappa_critical"],
                "kappa_ratio": bare["kappa_ratio"],
                "q": bare["q"],
                "extinction_db": bare["extinction_db"],
                "coupling_regime": bare["coupling_regime"],
                "marked_brush": marked["brush"],
                "marked_circular_width": marked["circular_width"],
                "marked_notch": marked["notch"],
                "marked_circular_gap": marked["circular_gap"],
            }
        )
    return rows


def assert_brush_sees_violations(samples: list[dict]) -> None:
    illegal = min(samples, key=lambda row: abs(row["gap_nm"] - 80.0))
    legal = min(samples, key=lambda row: abs(row["gap_nm"] - 250.0))
    if not illegal["circular_gap"] > legal["circular_gap"]:
        raise RuntimeError("narrow coupler gap did not raise the circular gap penalty")
    if not illegal["marked_circular_width"] > illegal["circular_width"]:
        raise RuntimeError("sub-resolution rib did not raise the width penalty")
    if not illegal["marked_notch"] > illegal["notch"]:
        raise RuntimeError("sidewall notch did not raise the notch penalty")


def critical_lengths(kappa_critical: float) -> list[dict]:
    """Interaction length that sets κ = sin²(κ₀ L) equal to the round-trip loss."""
    from fdtd_soi import coupler_kappa0

    phase = math.asin(math.sqrt(float(kappa_critical)))
    rows = []
    for gap in range(80, 401, 10):
        kappa0 = coupler_kappa0(float(gap), WIDTH_NM, 220.0, 1550.0, "TE")
        length = phase / kappa0
        rows.append(
            {
                "gap_nm": float(gap),
                "length_um": float(length),
                "reachable": bool(1.0 <= length <= 200.0),
                "kappa_critical": float(kappa_critical),
            }
        )
    return rows


def select_weight(samples: list[dict]) -> tuple[float, dict]:
    """Brush weight that leaves the minimum on the gap where κ matches the ring.

    A 10% κ error costs 0.01. The weight keeps the brush ripple among legal
    gaps below that, so fabrication does not pull a matched coupler off κc.
    """
    optical_best = min(samples, key=lambda row: row["optical"])
    legal = [row for row in samples if row["gap_nm"] + 1e-6 >= MFS_NM]
    ripple = max(row["brush"] for row in legal) - min(row["brush"] for row in legal)
    if ripple <= 1e-8:
        raise RuntimeError("brush penalty does not change across legal gaps")
    weight = 0.01 / ripple
    for _ in range(8):
        winner = min(samples, key=lambda row: row["optical"] + weight * row["brush"])
        if abs(winner["gap_nm"] - optical_best["gap_nm"]) <= 15.0 and winner["gap_nm"] + 1e-6 >= MFS_NM:
            return float(weight), optical_best
        weight *= 0.5
    raise RuntimeError("brush weight pulled the sweep minimum off the critical gap")


def _converged_index(history: list[dict]) -> int:
    losses = [row["loss"] for row in history]
    start = losses[0]
    best = min(losses)
    if start <= best:
        return 0
    limit = best + 0.1 * (start - best)
    for index, loss in enumerate(losses):
        if loss <= limit:
            return index
    return len(history) - 1


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values))


def arm_summary(history: list[dict]) -> dict:
    final = history[-1]
    best = min(history, key=lambda row: row["loss"])
    reached = _converged_index(history)
    return {
        "steps": STEPS,
        "records": len(history),
        "final": final,
        "best": best,
        "converged_step": reached,
        "converged_s": history[reached]["t_s"],
        "total_s": history[-1]["t_s"],
        "mean_lorentz_s": _mean([row["lorentz_s"] for row in history]),
        "mean_rel_q": _mean([row["rel_q"] for row in history]),
        "max_rel_q": max(row["rel_q"] for row in history),
        "mean_rel_wavelength": _mean([row["rel_wavelength"] for row in history]),
        "max_fit_residual": max(row["fit_residual"] for row in history),
        "q_fdfd": _mean([row["q_fdfd"] for row in history]),
        "q_fdtd": _mean([row["q_fdtd"] for row in history]),
        "dispersive_shift_nm": _mean([row["dispersive_shift_nm"] for row in history]),
        "wavelength_span_nm": max(row["wavelength_fdfd_nm"] for row in history)
        - min(row["wavelength_fdfd_nm"] for row in history),
        "silicon_eps_real": history[0]["silicon_eps_real"],
        "silicon_eps_imag": history[0]["silicon_eps_imag"],
        "ring_resonance_nm": history[0]["resonance_nm"],
    }


def run_unit_tests() -> dict:
    started = time.perf_counter()
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "test_inverse.py",
            "test_mfs_brush.py",
            "test_dispersive_resonance.py",
        ],
        cwd=Path(__file__).resolve().parent,
        capture_output=True,
        text=True,
    )
    elapsed = time.perf_counter() - started
    text = proc.stdout + proc.stderr
    count = re.search(r"Ran (\d+) tests", text)
    timed = re.search(r"Ran \d+ tests in ([0-9.]+)s", text)
    return {
        "ok": proc.returncode == 0 and "FAILED" not in text,
        "returncode": proc.returncode,
        "tests": int(count.group(1)) if count else None,
        "suite_seconds": float(timed.group(1)) if timed else None,
        "seconds": elapsed,
        "tail": "\n".join(text.strip().splitlines()[-8:]),
    }


def _fmt(value, digits=3) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    number = float(value)
    if abs(number) >= 1000:
        return f"{number:.0f}"
    if abs(number) >= 10:
        return f"{number:.2f}"
    return f"{number:.{digits}g}"


def _svg(path: Path, title: str, xlabel: str, ylabel: str, series: list[tuple], caption: str) -> None:
    width, height = 760, 420
    left, right, top, bottom = 72, 24, 42, 78
    xs = [x for _name, points, _color in series for x, _y in points]
    ys = [y for _name, points, _color in series for _x, y in points]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if xmax <= xmin:
        xmax = xmin + 1.0
    if ymax <= ymin:
        pad = abs(ymin) * 0.05 + 1e-6
        ymin, ymax = ymin - pad, ymax + pad
    else:
        pad = 0.06 * (ymax - ymin)
        ymin -= pad
        ymax += pad

    def px(x: float) -> float:
        return left + (x - xmin) / (xmax - xmin) * (width - left - right)

    def py(y: float) -> float:
        return top + (ymax - y) / (ymax - ymin) * (height - top - bottom)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fbfbfa"/>',
        f'<text x="{left}" y="26" font-family="Georgia, serif" font-size="16" fill="#1c1c1c">{title}</text>',
    ]
    for tick in range(5):
        fraction = tick / 4
        x = xmin + fraction * (xmax - xmin)
        y = ymin + fraction * (ymax - ymin)
        parts.append(
            f'<line x1="{px(x):.1f}" y1="{top}" x2="{px(x):.1f}" y2="{height - bottom}" stroke="#e4e4e0"/>'
        )
        parts.append(
            f'<line x1="{left}" y1="{py(y):.1f}" x2="{width - right}" y2="{py(y):.1f}" stroke="#e4e4e0"/>'
        )
        parts.append(
            f'<text x="{px(x):.1f}" y="{height - bottom + 18}" text-anchor="middle" font-family="ui-sans-serif, sans-serif" font-size="11" fill="#444">{x:.3g}</text>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{py(y) + 4:.1f}" text-anchor="end" font-family="ui-sans-serif, sans-serif" font-size="11" fill="#444">{y:.3g}</text>'
        )
    parts.append(
        f'<line x1="{left}" y1="{height - bottom}" x2="{width - right}" y2="{height - bottom}" stroke="#222"/>'
    )
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height - bottom}" stroke="#222"/>')
    for name, points, color in series:
        coords = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in points)
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{coords}"/>')
    for index, (name, _points, color) in enumerate(series):
        y = height - 28
        x = left + index * 220
        parts.append(f'<line x1="{x}" y1="{y - 4}" x2="{x + 22}" y2="{y - 4}" stroke="{color}" stroke-width="2"/>')
        parts.append(
            f'<text x="{x + 28}" y="{y}" font-family="ui-sans-serif, sans-serif" font-size="12" fill="#222">{name}</text>'
        )
    parts.append(
        f'<text x="{width / 2}" y="{height - bottom + 36}" text-anchor="middle" font-family="ui-sans-serif, sans-serif" font-size="12" fill="#222">{xlabel}</text>'
    )
    parts.append(
        f'<text x="18" y="{height / 2}" text-anchor="middle" font-family="ui-sans-serif, sans-serif" font-size="12" fill="#222" transform="rotate(-90 18 {height / 2})">{ylabel}</text>'
    )
    parts.append(
        f'<text x="{left}" y="{height - 8}" font-family="ui-sans-serif, sans-serif" font-size="11" fill="#555">{caption}</text>'
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts))


def _png(path: Path, rho: np.ndarray) -> None:
    shown = np.clip(rho, 0.0, 1.0).T[::-1, :]
    factor = 6
    shown = np.repeat(np.repeat(shown, factor, axis=0), factor, axis=1)
    void = np.array([18, 24, 38], dtype=np.float64)
    silicon = np.array([214, 186, 122], dtype=np.float64)
    rgb = void * (1.0 - shown[..., None]) + silicon * shown[..., None]
    image = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    height, width, _ = image.shape

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + image[row].tobytes() for row in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    )


def _csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "arm",
        "step",
        "t_s",
        "loss",
        "optical",
        "brush",
        "gap_nm",
        "length_um",
        "feature_amp",
        "kappa",
        "kappa_critical",
        "kappa_ratio",
        "q",
        "extinction_db",
        "circular_width",
        "circular_gap",
        "notch",
        "q_fdfd",
        "q_fdtd",
        "rel_q",
        "wavelength_fdfd_nm",
        "silicon_energy",
        "lorentz_s",
        "fit_residual",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _markdown(path: Path, context: dict) -> None:
    tests = context["tests"]
    joint = context["joint"]
    gap_only = context["gap_only"]
    initial = context["initial"]
    brushes = context["brushes"]
    weight = context["weight"]
    match = context["match"]
    samples = context["samples"]
    short = context["short"]
    curve = context["curve"]
    j_best = joint["best"]
    g_best = gap_only["best"]
    kcrit = float(initial["kappa_critical"])
    suite_s = tests["suite_seconds"] if tests["suite_seconds"] is not None else tests["seconds"]
    reachable = [row for row in curve if row["reachable"]]
    narrow = min(reachable, key=lambda row: row["gap_nm"])
    wide = max(reachable, key=lambda row: row["gap_nm"])

    def rel(row) -> float:
        return abs(row["kappa"] - kcrit) / kcrit

    def row(label, key, digits=3):
        return (
            f"| {label} | {_fmt(initial[key], digits)} | {_fmt(j_best[key], digits)} | {_fmt(g_best[key], digits)} |"
        )

    lines = [
        "# Coupled inverse-design benchmark",
        "",
        "Inverse design, foundry brushes, and the silicon Lorentz pole run in one loop.",
        "The compact ring model supplies loaded Q, extinction, and κ. κ is scored against",
        "the power the ring loses in one round trip, which is critical coupling. Gap and",
        "interaction length are both free on one arm. Each recorded design turns that",
        "iteration's density into the permittivity both solvers use: the ring wall at the",
        "locked radius, and the bus at the full interaction length.",
        "",
        "## Unit tests",
        "",
        "Ran `test_inverse.py`, `test_mfs_brush.py`, and `test_dispersive_resonance.py` before the coupled loop.",
        f"{tests['tests']} tests, {'all passed' if tests['ok'] else 'FAILED'}, {suite_s:.3f} s in the unittest timer ({tests['seconds']:.3f} s wall clock).",
        "",
        "## Setup",
        "",
        f"- Foundry minimum feature {MFS_NM:.0f} nm. Grid {DX_NM:.0f} nm. Circular brush radius {brushes.radius_px} px, enforced width {brushes.enforced_feature_nm:.0f} nm. Notch cut {brushes.notch_nm:.0f} nm. Brush smoothing β = {BRUSH_BETA:.0f}.",
        f"- Ring radius locked at 10 μm. Round-trip amplitude a = {initial['round_trip_amplitude']:.6f}, so the critical power coupling is κc = 1 − a² = {kcrit:.6f}.",
        f"- Start: gap {initial['gap_nm']:.0f} nm, interaction length {initial['length_um']:.0f} μm, violation amplitude {initial['feature_amp']:.0f}. At that length the ring is over-coupled (κ/κc = {initial['kappa_ratio']:.1f}). The bus is drawn at that full length, up to a {LENGTH_CAP_UM:.0f} μm cap that still fits in the window.",
        f"- With the length held at {START_LENGTH_UM:.0f} μm, the gap sweep's κ match is at {match['gap_nm']:.0f} nm. Lengths from {narrow['length_um']:.2f} μm at {narrow['gap_nm']:.0f} nm to {wide['length_um']:.2f} μm at {wide['gap_nm']:.0f} nm also hit κc inside the 1–200 μm coupler bounds.",
        f"- Brush weight {weight:.3f}. A 10% κ error costs 0.01, and this weight keeps the brush ripple among legal gaps below that, so the weighted minimum stays on the {match['gap_nm']:.0f} nm match.",
        f"- Adam gap step {GAP_STEP:.3f} in scaled coordinates (about {GAP_STEP * 450:.1f} nm). Length step {LENGTH_STEP:.3f} (about {LENGTH_STEP * 199:.2f} μm). Violation amplitude step {FEATURE_STEP:.2f}, accepted only when it lowers the loss. {STEPS} iterations.",
        "",
        "## Convergence",
        "",
        f"Gap and length: loss {initial['loss']:.4f} → {joint['final']['loss']:.4f}.",
        f"Lowest loss is {j_best['loss']:.4f} at iteration {j_best['step']}.",
        f"90% of the drop from the start to that lowest loss is in hand at iteration {joint['converged_step']} ({joint['converged_s']:.2f} s).",
        f"Wall time {joint['total_s']:.2f} s, of which the Lorentz pair averages {joint['mean_lorentz_s'] * 1000:.0f} ms per call.",
        "",
        f"Gap only, length held at {START_LENGTH_UM:.0f} μm: lowest loss {g_best['loss']:.4f} at iteration {g_best['step']} ({gap_only['best']['t_s']:.2f} s), endpoint loss {gap_only['final']['loss']:.4f}. Wall time {gap_only['total_s']:.2f} s.",
        "The table below uses the lowest-loss iterate of each arm. Histories are in `coupled_benchmark.json`.",
        "",
        "## Sensor metrics and fabrication",
        "",
        "| Metric | Initial | Gap and length | Gap only |",
        "| --- | ---: | ---: | ---: |",
        row("Gap (nm)", "gap_nm", 4),
        row("Interaction length (μm)", "length_um", 4),
        row("κ", "kappa"),
        row("κ / κc", "kappa_ratio"),
        row("Loaded Q", "q", 4),
        row("Extinction (dB)", "extinction_db"),
        row("Violation amplitude", "feature_amp"),
        row("Total brush penalty", "brush"),
        "",
        f"Gap and length: κ/κc = {j_best['kappa_ratio']:.3f} ({rel(j_best) * 100:.0f}% from critical), gap {j_best['gap_nm']:.1f} nm ({'meets' if j_best['gap_meets_mfs'] else 'misses'} {MFS_NM:.0f} nm), length {j_best['length_um']:.2f} μm, extinction {initial['extinction_db']:.2f} → {j_best['extinction_db']:.2f} dB, regime {j_best['coupling_regime']}.",
        f"Gap only: κ/κc = {g_best['kappa_ratio']:.3f} ({rel(g_best) * 100:.0f}% from critical), gap {g_best['gap_nm']:.1f} nm ({'meets' if g_best['gap_meets_mfs'] else 'misses'} {MFS_NM:.0f} nm), length held at {g_best['length_um']:.2f} μm, extinction {g_best['extinction_db']:.2f} dB, regime {g_best['coupling_regime']}.",
        f"Opening the gap from {initial['gap_nm']:.0f} nm to {g_best['gap_nm']:.0f} nm is how the locked-length arm matches κc at {START_LENGTH_UM:.0f} μm. Freeing the length gets to κ/κc = {j_best['kappa_ratio']:.2f} at {j_best['length_um']:.2f} μm and gap {j_best['gap_nm']:.1f} nm.",
        f"Violation amplitude {initial['feature_amp']:.2f} → {j_best['feature_amp']:.2f} on the joint arm and {g_best['feature_amp']:.2f} on the gap-only arm.",
        f"The sweep at {START_LENGTH_UM:.0f} μm still sees an illegal gap: at 80 nm the circular gap penalty is {min(samples, key=lambda item: abs(item['gap_nm'] - 80))['circular_gap']:.4f}, against {min(samples, key=lambda item: abs(item['gap_nm'] - 250))['circular_gap']:.4f} at 250 nm. A rib and a notch on that slice raise the width penalty from {min(samples, key=lambda item: abs(item['gap_nm'] - 80))['circular_width']:.4f} to {min(samples, key=lambda item: abs(item['gap_nm'] - 80))['marked_circular_width']:.4f} and the notch penalty from {min(samples, key=lambda item: abs(item['gap_nm'] - 80))['notch']:.4f} to {min(samples, key=lambda item: abs(item['gap_nm'] - 80))['marked_notch']:.4f}.",
        "",
        "## Critical-coupling sweep",
        "",
        "κ = sin²(κ₀(gap) · L). One round-trip loss is one curve in the gap–length plane.",
        f"At a {narrow['gap_nm']:.0f} nm gap the matching length is {narrow['length_um']:.2f} μm. At {match['gap_nm']:.0f} nm, with L fixed at {START_LENGTH_UM:.0f} μm, κ/κc = {match['kappa_ratio']:.3f} and the extinction is {match['extinction_db']:.1f} dB.",
        f"At 1 μm, the shortest allowed coupler, the closest sweep gap is {min(short, key=lambda item: abs(item['kappa_ratio'] - 1))['gap_nm']:.0f} nm (κ/κc = {min(short, key=lambda item: abs(item['kappa_ratio'] - 1))['kappa_ratio']:.3f}).",
        "",
        "## Lorentz pole across both solvers",
        "",
        f"The permittivity is the ring wall and the bus ({NX}×{NY} at {DX_NM:.0f} nm): void is ε = 1 and",
        f"silicon is ε∞ = {MATERIALS['si'].eps_inf}, with the fill fraction weighting the catalog",
        f"Lorentz pole (`si`, Δε = {MATERIALS['si'].poles[0].eps_delta}, ω0 = {MATERIALS['si'].poles[0].omega0:.3e} rad/s).",
        f"The curved guide is the {RING_RADIUS_UM:.0f} μm ring. The straight guide is the bus, the same length the compact model uses in κ.",
        "FDFD and the FDTD auxiliary update see that same array. The first layout takes",
        "the TMz mode nearest the compact-model ring wavelength; later layouts keep",
        "that mode by overlap. The Prony fit drops the first",
        f"{_LORENTZ_SKIP} of {_LORENTZ_STEPS} steps so the decay is the settled mode.",
        "Loaded Q in the table above is still the compact ring model: this window holds the",
        "coupling section, and the round trip is the compact circumference.",
        "",
        f"- FDFD Q {joint['q_fdfd']:.1f}, FDTD corrected Q {joint['q_fdtd']:.1f}, mean relative difference {joint['mean_rel_q']:.3e} (max {joint['max_rel_q']:.3e}).",
        f"- Mean relative wavelength difference {joint['mean_rel_wavelength']:.3e}. Worst FDTD fit residual {joint['max_fit_residual']:.3e}.",
        f"- Live FDFD wavelength is {abs(joint['dispersive_shift_nm']):.2f} nm {'longer' if joint['dispersive_shift_nm'] >= 0 else 'shorter'} than the same mode with permittivity frozen at ω = 0.",
        f"- Initial layout {initial['wavelength_fdfd_nm']:.2f} nm, gap-and-length selected {j_best['wavelength_fdfd_nm']:.2f} nm, gap-only selected {g_best['wavelength_fdfd_nm']:.2f} nm. The joint arm's wavelength moves {joint['wavelength_span_nm']:.2f} nm while the gap and the interaction length change.",
        f"- Silicon energy fraction {initial['silicon_energy']:.2f} on the initial layout and {j_best['silicon_energy']:.2f} on the joint selection (compact ring {joint['ring_resonance_nm']:.2f} nm).",
        f"- At the ring resonance the same pole gives ε = {joint['silicon_eps_real']:.4f} + {joint['silicon_eps_imag']:.4f} i.",
        f"- {joint['records']} recorded designs on the joint arm, mean Lorentz time {joint['mean_lorentz_s'] * 1000:.0f} ms.",
        "",
        "## Layouts",
        "",
        "Gold is silicon, navy is void. The curve is the ring wall at radius 10 μm. The straight guide is the bus, drawn at the full interaction length. The gap is the vertical opening between them.",
        "",
        "![Initial layout, 174 nm gap and 4 μm interaction length](layout_initial.png)",
        "",
        "![Gap and length at the lowest-loss iteration](layout_joint.png)",
        "",
        "![Gap only at the lowest-loss iteration, length held at 4 μm](layout_gap_only.png)",
        "",
        "![Loss versus iteration](convergence.svg)",
        "",
        "![Gap and interaction length versus iteration](gap_kappa.svg)",
        "",
        "![κ/κc versus gap at two interaction lengths](sweep.svg)",
        "",
        "![Interaction length that matches the round-trip loss](critical_length.svg)",
        "",
        "## Files",
        "",
        "- `coupled_benchmark.json` — full histories, the critical-coupling sweep, and the Lorentz records",
        "- `history.csv` — one row per iteration of each arm",
        "",
        "Reproduce with `backend/.venv/bin/python coupled_benchmark.py` from `backend`.",
        "",
    ]
    path.write_text("\n".join(lines))


def _jsonable(value):
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def main() -> None:
    _OUT.mkdir(parents=True, exist_ok=True)
    print("Unit tests", flush=True)
    tests = run_unit_tests()
    print(tests["tail"], flush=True)
    if not tests["ok"]:
        raise SystemExit("unit tests failed; coupled benchmark not started")

    brushes = length_scale_brushes(MFS_NM, DX_UM, GUIDE_UM)
    mask = design_mask(brushes)
    stack = Stack()
    probe = sensor_graph("all-pass")
    probe.nodes["cpl"].params["gap_nm"] = START_GAP_NM
    probe.nodes["cpl"].params["length_um"] = START_LENGTH_UM
    probe.lock("ring", "radius_um")
    if abs(float(probe.nodes["ring"].params["radius_um"]) - RING_RADIUS_UM) > 1e-6:
        raise RuntimeError("drawn ring radius does not match the compact model")
    for length in (START_LENGTH_UM, LENGTH_CAP_UM):
        drawn = drawn_bus_nm(length)
        want = length * 1e3
        if abs(drawn - want) > DX_NM:
            raise RuntimeError(f"bus drawn {drawn:.0f} nm for a {want:.0f} nm interaction length")
    starting = forward(probe, stack)
    if starting.get("kappa_critical") is None:
        raise RuntimeError("ring forward model did not return a critical coupling")
    objective = SystemObjective(kappa_weight=1.0, kappa_target=float(starting["kappa_critical"]))

    def prepare(lock_length: bool):
        graph = sensor_graph("all-pass")
        graph.nodes["cpl"].params["gap_nm"] = START_GAP_NM
        graph.nodes["cpl"].params["length_um"] = START_LENGTH_UM
        graph.lock("ring", "radius_um")
        free = {("cpl", "gap_nm"), ("cpl", "length_um")}
        if lock_length:
            graph.lock("cpl", "length_um")
            free = {("cpl", "gap_nm")}
        bound = bind(graph, system_specs(objective), free=free)
        return graph, bound

    graph, bound = prepare(False)
    if [spec.key for spec in bound.free_device] != ["gap_nm", "length_um"]:
        raise RuntimeError("expected the coupler gap and interaction length to be free")
    gap_graph, gap_bound = prepare(True)
    if [spec.key for spec in gap_bound.free_device] != ["gap_nm"]:
        raise RuntimeError("expected the gap-only arm to lock the interaction length")

    print("Critical-coupling sweep", flush=True)
    samples = gap_sweep(bound, graph, stack, objective, brushes, mask, START_LENGTH_UM)
    short = gap_sweep(bound, graph, stack, objective, brushes, mask, 1.0)
    assert_brush_sees_violations(samples)
    weight, match = select_weight(samples)
    curve = critical_lengths(float(starting["kappa_critical"]))
    print(
        f"κc {starting['kappa_critical']:.6f}, brush weight {weight:.4f},"
        f" {START_LENGTH_UM:.0f} μm match at {match['gap_nm']:.1f} nm",
        flush=True,
    )

    print("Gap and length", flush=True)
    joint_hist = run_arm(
        "gap and length",
        bound,
        graph,
        stack,
        objective,
        brushes,
        mask,
        _coords_for(bound, START_GAP_NM, START_LENGTH_UM),
        START_FEATURE,
        weight,
    )
    print("Gap only", flush=True)
    gap_hist = run_arm(
        "gap only",
        gap_bound,
        gap_graph,
        stack,
        objective,
        brushes,
        mask,
        _coords_for(gap_bound, START_GAP_NM, START_LENGTH_UM),
        START_FEATURE,
        weight,
    )
    joint = arm_summary(joint_hist)
    gap_only = arm_summary(gap_hist)

    for stale in ("layout_coupled.png", "layout_unconstrained.png"):
        leftover = _OUT / stale
        if leftover.exists():
            leftover.unlink()

    _png(
        _OUT / "layout_initial.png",
        coupler_density(joint_hist[0]["gap_nm"], joint_hist[0]["feature_amp"], joint_hist[0]["length_um"]),
    )
    _png(
        _OUT / "layout_joint.png",
        coupler_density(joint["best"]["gap_nm"], joint["best"]["feature_amp"], joint["best"]["length_um"]),
    )
    _png(
        _OUT / "layout_gap_only.png",
        coupler_density(gap_only["best"]["gap_nm"], gap_only["best"]["feature_amp"], gap_only["best"]["length_um"]),
    )

    _svg(
        _OUT / "convergence.svg",
        "Objective versus iteration",
        "Iteration",
        "log10(loss)",
        [
            ("Gap and length", [(row["step"], math.log10(max(row["loss"], 1e-8))) for row in joint_hist], "#1f4b99"),
            ("Gap only", [(row["step"], math.log10(max(row["loss"], 1e-8))) for row in gap_hist], "#b15c2e"),
        ],
        "Source: coupled_benchmark.py · (κ − κc)²/κc² plus the weighted brush penalty",
    )
    _svg(
        _OUT / "gap_kappa.svg",
        "Gap and interaction length",
        "Iteration",
        "Gap (nm)  ·  length (μm) × 40",
        [
            ("Gap and length", [(row["step"], row["gap_nm"]) for row in joint_hist], "#1f4b99"),
            ("Gap only", [(row["step"], row["gap_nm"]) for row in gap_hist], "#b15c2e"),
            ("Length × 40", [(row["step"], 40.0 * row["length_um"]) for row in joint_hist], "#2c6e49"),
        ],
        "Source: coupled_benchmark.py · length scaled by 40 so it shares the gap axis",
    )
    _svg(
        _OUT / "sweep.svg",
        "Coupling relative to the round-trip loss",
        "Gap (nm)",
        "log10(κ / κc)",
        [
            ("L = 4 μm", [(row["gap_nm"], math.log10(row["kappa_ratio"])) for row in samples], "#b15c2e"),
            ("L = 1 μm", [(row["gap_nm"], math.log10(row["kappa_ratio"])) for row in short], "#1f4b99"),
            ("Critical", [(row["gap_nm"], 0.0) for row in samples], "#2c6e49"),
        ],
        "Source: coupled_benchmark.py · zero is κ equal to the ring round-trip loss",
    )
    _svg(
        _OUT / "critical_length.svg",
        "Interaction length for critical coupling",
        "Gap (nm)",
        "Length (μm)",
        [
            ("Length for κc", [(row["gap_nm"], row["length_um"]) for row in curve], "#1f4b99"),
            ("Minimum length", [(row["gap_nm"], 1.0) for row in curve], "#b15c2e"),
        ],
        "Source: coupled_benchmark.py · lengths below 1 μm are outside the coupler bounds",
    )
    _csv(_OUT / "history.csv", joint_hist + gap_hist)

    payload = {
        "mfs_nm": MFS_NM,
        "dx_nm": DX_NM,
        "brush_beta": BRUSH_BETA,
        "enforced_feature_nm": brushes.enforced_feature_nm,
        "kappa_critical": starting["kappa_critical"],
        "round_trip_amplitude": starting["round_trip_amplitude"],
        "start_gap_nm": START_GAP_NM,
        "start_length_um": START_LENGTH_UM,
        "start_feature": START_FEATURE,
        "length_cap_um": LENGTH_CAP_UM,
        "nx": NX,
        "ny": NY,
        "mfs_weight": weight,
        "match_gap_nm": match["gap_nm"],
        "steps": STEPS,
        "gap_step": GAP_STEP,
        "length_step": LENGTH_STEP,
        "feature_step": FEATURE_STEP,
        "tests": tests,
        "sweep_length_4um": samples,
        "sweep_length_1um": short,
        "critical_length": curve,
        "gap_and_length": joint_hist,
        "gap_only": gap_hist,
    }
    (_OUT / "coupled_benchmark.json").write_text(json.dumps(_jsonable(payload), indent=2))
    _markdown(
        _OUT / "coupled_benchmark.md",
        {
            "tests": tests,
            "joint": joint,
            "gap_only": gap_only,
            "initial": joint_hist[0],
            "brushes": brushes,
            "weight": weight,
            "match": match,
            "samples": samples,
            "short": short,
            "curve": curve,
        },
    )
    print(
        f"Wrote {_OUT} · gap {joint['best']['gap_nm']:.1f} nm,"
        f" L {joint['best']['length_um']:.2f} μm,"
        f" κ/κc {joint['best']['kappa_ratio']:.3f},"
        f" ER {joint['best']['extinction_db']:.2f} dB",
        flush=True,
    )


if __name__ == "__main__":
    main()
