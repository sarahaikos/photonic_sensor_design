"""Sensing performance of a ring under fabricated geometry perturbations.

Each process corner offsets the ring sidewalls, then both the FDFD
curl-curl solve and the FDTD ringdown measure the resonance at the design
cladding index and at a small index step. Sensitivity is the wavelength
shift per RIU. The figure of merit is that sensitivity divided by the
linewidth λ/Q.

A hard 20 nm bias can move the resonance by tens of nanometres, far enough
that the nearest 1550 nm eigenvalue is another azimuthal order. The tracker
therefore searches a wide set of modes and keeps the field with the largest
overlap against the previous geometry, including after a cladding step.
The 10 nm grid resolves those 20 nm sidewall corners.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

from fdfd.operators import yee_operators
from fdtd.materials import C0, EPS0, MATERIALS, MU0
from fdtd.resonance import (
    _complex_pole,
    _wavelength_nm,
    density_permittivity,
    fdtd_dispersive_resonance,
    permittivity_at,
)
from geometry_bias import DensityField, apply_boundary_offset, detect_invalid
from monte_carlo import ProcessModel, Variation, manufacturing_samples


DX_UM = 0.010
RADIUS_UM = 2.0
WIDTH_UM = 0.45
PAD_UM = 0.50
N_CLAD = 1.33
DELTA_N = 0.01
WAVELENGTH_NM = 1550.0
BIAS_UM = 0.020
MC_SAMPLES = 6
MC_SCALE_UM = 0.015
MC_SEED = 4
FDTD_STEPS = 3000
FDTD_SKIP = 750
MODE_COUNT = 48
CFL = 0.45

_ROOT = Path(__file__).resolve().parents[1]
_OUT = _ROOT / "insights"


def ring_density(
    radius_um: float = RADIUS_UM,
    width_um: float = WIDTH_UM,
    dx_um: float = DX_UM,
    pad_um: float = PAD_UM,
) -> DensityField:
    """Binary ring wall. The hole is the enclosed sensing area."""
    radius_nm = float(radius_um) * 1e3
    width_nm = float(width_um) * 1e3
    dx_nm = float(dx_um) * 1e3
    pad_nm = float(pad_um) * 1e3
    span = 2.0 * (radius_nm + 0.5 * width_nm + pad_nm)
    n = int(math.ceil(span / dx_nm))
    xs = (np.arange(n) + 0.5) * dx_nm
    xx, yy = np.meshgrid(xs, xs, indexing="ij")
    center = 0.5 * (xs[0] + xs[-1])
    rho = (np.abs(np.hypot(xx - center, yy - center) - radius_nm) <= 0.5 * width_nm).astype(float)
    return DensityField(rho, dx=float(dx_um), origin=(0.0, 0.0))


def perturb_ring(field: DensityField, offset_um: float) -> DensityField:
    """Hard sidewall move. Positive grows the silicon and shrinks the hole."""
    return apply_boundary_offset(field, float(offset_um))


def _overlap(left, right) -> float:
    a = np.asarray(left, dtype=float).ravel()
    b = np.asarray(right, dtype=float).ravel()
    denom = (np.linalg.norm(a) + 1e-30) * (np.linalg.norm(b) + 1e-30)
    return abs(float(np.dot(a, b)) / denom)


def _pick_mode(eps, spacing, omega: float, prefer, k: int | None = None):
    if k is None:
        k = MODE_COUNT
    ops = yee_operators(eps.shape, spacing, bc="pec")
    laplace = -(ops.Dxb @ ops.Dxf + ops.Dyb @ ops.Dyf).astype(np.float64)
    mass = (MU0 * EPS0) * sparse.diags(np.asarray(eps, dtype=float).ravel())
    count = max(3, min(int(k), eps.size - 2))
    vals, vecs = eigsh(laplace, k=count, M=mass, sigma=float(omega) ** 2, which="LM")
    if prefer is None:
        freqs = np.sqrt(np.maximum(vals.real, 0.0))
        pick = int(np.argmin(np.abs(freqs - float(omega))))
        overlap = None
    else:
        overlaps = [_overlap(prefer, vecs[:, index]) for index in range(vecs.shape[1])]
        pick = int(np.argmax(overlaps))
        overlap = float(overlaps[pick])
    omega_eig = float(np.sqrt(max(vals[pick].real, 0.0)))
    ez = np.real(vecs[:, pick]).reshape(eps.shape)
    peak = int(np.argmax(np.abs(ez)))
    ez = ez * np.sign(ez.ravel()[peak])
    return omega_eig, np.ascontiguousarray(ez, dtype=np.float64), overlap


def solve_fdfd_tracked(
    density,
    n_clad: float,
    omega_target: float,
    mode=None,
    *,
    spacing: tuple[float, float] | None = None,
) -> dict:
    """Dispersive FDFD resonance that keeps the mode nearest ``mode`` by overlap."""
    silicon = MATERIALS["si"]
    pole = silicon.poles[0]
    rho = np.clip(np.asarray(density, dtype=float), 0.0, 1.0)
    grid, weight = density_permittivity(rho, eps_core=float(silicon.eps_inf), eps_bg=float(n_clad) ** 2)
    if spacing is None:
        spacing = (DX_UM * 1e-6, DX_UM * 1e-6)
    omega = float(omega_target)
    prefer = None if mode is None else np.asarray(mode, dtype=float)
    carried = prefer
    eps = permittivity_at(grid, weight, pole, omega)
    eig, ez, overlap = _pick_mode(eps, spacing, omega, prefer)
    query = eig
    for _ in range(16):
        eps = permittivity_at(grid, weight, pole, query)
        eig, ez, overlap = _pick_mode(eps, spacing, query, ez)
        if abs(eig - query) <= 1e-11 * abs(eig):
            omega = eig
            break
        query = eig
    else:
        omega = eig
    if carried is not None:
        overlap = _overlap(carried, ez)
    omega, gamma = _complex_pole(grid, weight, pole, eps, ez, omega)
    q = None if abs(gamma) <= 1e-30 * omega else float(omega / (2.0 * abs(gamma)))
    return {
        "omega": float(omega),
        "gamma": float(gamma),
        "wavelength_nm": float(_wavelength_nm(omega)),
        "q": q,
        "ez": ez,
        "eps_inf": grid,
        "mask": weight,
        "overlap": overlap,
    }


def _linewidth_nm(wavelength_nm: float, q: float | None) -> float | None:
    if q is None or not np.isfinite(q) or q <= 0.0:
        return None
    return float(wavelength_nm) / float(q)


def _fom(sensitivity: float, wavelength_nm: float, q: float | None) -> float | None:
    fwhm = _linewidth_nm(wavelength_nm, q)
    if fwhm is None or fwhm <= 0.0:
        return None
    return float(sensitivity) / fwhm


def sensing_metrics(
    density,
    *,
    n_clad: float = N_CLAD,
    delta_n: float = DELTA_N,
    omega_target: float | None = None,
    mode=None,
    fdtd_steps: int = FDTD_STEPS,
    fdtd_skip: int = FDTD_SKIP,
    dx_um: float = DX_UM,
) -> dict:
    """RI sensitivity and FOM of one geometry from FDFD and from FDTD."""
    if omega_target is None:
        omega_target = 2.0 * math.pi * C0 / (WAVELENGTH_NM * 1e-9)
    spacing = (float(dx_um) * 1e-6, float(dx_um) * 1e-6)
    started = time.perf_counter()
    cold = solve_fdfd_tracked(density, n_clad, omega_target, mode, spacing=spacing)
    hot = solve_fdfd_tracked(density, n_clad + delta_n, cold["omega"], cold["ez"], spacing=spacing)
    silicon = MATERIALS["si"]
    pole = silicon.poles[0]
    cold_time = fdtd_dispersive_resonance(
        cold["eps_inf"],
        cold["mask"],
        pole,
        spacing,
        cold["ez"],
        omega_hint=cold["omega"],
        cfl=CFL,
        steps=fdtd_steps,
        skip_steps=fdtd_skip,
    )
    hot_grid, hot_mask = density_permittivity(
        np.clip(np.asarray(density, dtype=float), 0.0, 1.0),
        eps_core=float(silicon.eps_inf),
        eps_bg=float(n_clad + delta_n) ** 2,
    )
    hot_time = fdtd_dispersive_resonance(
        hot_grid,
        hot_mask,
        pole,
        spacing,
        hot["ez"],
        omega_hint=hot["omega"],
        cfl=CFL,
        steps=fdtd_steps,
        skip_steps=fdtd_skip,
    )
    s_fdfd = (hot["wavelength_nm"] - cold["wavelength_nm"]) / float(delta_n)
    s_fdtd = (hot_time["wavelength_corrected_nm"] - cold_time["wavelength_corrected_nm"]) / float(delta_n)
    return {
        "n_clad": float(n_clad),
        "delta_n": float(delta_n),
        "wavelength_fdfd_nm": float(cold["wavelength_nm"]),
        "wavelength_fdtd_nm": float(cold_time["wavelength_corrected_nm"]),
        "wavelength_hot_fdfd_nm": float(hot["wavelength_nm"]),
        "wavelength_hot_fdtd_nm": float(hot_time["wavelength_corrected_nm"]),
        "q_fdfd": None if cold["q"] is None else float(cold["q"]),
        "q_fdtd": float(cold_time["q_corrected"]),
        "fwhm_fdfd_nm": _linewidth_nm(cold["wavelength_nm"], cold["q"]),
        "fwhm_fdtd_nm": _linewidth_nm(cold_time["wavelength_corrected_nm"], cold_time["q_corrected"]),
        "sensitivity_fdfd_nm_per_riu": float(s_fdfd),
        "sensitivity_fdtd_nm_per_riu": float(s_fdtd),
        "fom_fdfd": _fom(s_fdfd, cold["wavelength_nm"], cold["q"]),
        "fom_fdtd": _fom(s_fdtd, cold_time["wavelength_corrected_nm"], cold_time["q_corrected"]),
        "rel_sensitivity": abs(s_fdtd - s_fdfd) / max(abs(s_fdfd), 1e-12),
        "rel_wavelength": abs(cold_time["wavelength_corrected_nm"] - cold["wavelength_nm"])
        / abs(cold["wavelength_nm"]),
        "fit_residual": float(cold_time["fit_residual"]),
        "overlap": cold["overlap"],
        "seconds": time.perf_counter() - started,
        "omega": float(cold["omega"]),
        "ez": cold["ez"],
    }


def evaluate_offset(
    field: DensityField,
    offset_um: float,
    *,
    label: str,
    omega_target: float,
    mode,
    fdtd_steps: int = FDTD_STEPS,
    fdtd_skip: int = FDTD_SKIP,
) -> dict:
    """Sense one fabricated offset. Invalid layouts are recorded and not solved."""
    biased = perturb_ring(field, offset_um)
    check = detect_invalid(biased, reference=field)
    row = {
        "label": label,
        "offset_um": float(offset_um),
        "offset_nm": float(offset_um) * 1e3,
        "invalid": bool(check.invalid),
        "reasons": list(check.reasons),
        "fill": float(np.mean(biased.rho)),
    }
    if check.invalid:
        return row
    metrics = sensing_metrics(
        biased.rho,
        omega_target=omega_target,
        mode=mode,
        fdtd_steps=fdtd_steps,
        fdtd_skip=fdtd_skip,
        dx_um=field.dx,
    )
    row.update({key: value for key, value in metrics.items() if key != "ez"})
    row["ez"] = metrics["ez"]
    return row


def _finite(rows, key: str) -> list[float]:
    values = []
    for row in rows:
        value = row.get(key)
        if value is None or row.get("invalid"):
            continue
        if np.isfinite(value):
            values.append(float(value))
    return values


def stability(rows: list[dict], nominal: dict, key: str) -> dict:
    """Spread of one metric across the valid fabricated geometries."""
    values = _finite(rows, key)
    if not values:
        return {"n": 0}
    array = np.asarray(values, dtype=float)
    nom = nominal.get(key)
    worst = None
    if nom is not None and np.isfinite(nom) and abs(nom) > 1e-15:
        worst = float(np.max(np.abs(array - float(nom))) / abs(float(nom)))
    return {
        "n": int(array.size),
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "rel_std": float(np.std(array) / max(abs(float(np.mean(array))), 1e-15)),
        "worst_rel_from_nominal": worst,
    }


def process_offsets(n: int = MC_SAMPLES, scale_um: float = MC_SCALE_UM, seed: int = MC_SEED) -> list[float]:
    model = ProcessModel((Variation("offset", "normal", loc=0.0, scale=float(scale_um)),), seed=seed)
    draws = manufacturing_samples(model, int(n))
    return [float(value) for value in draws[:, 0]]


def run_benchmark(
    *,
    bias_um: float = BIAS_UM,
    mc_samples: int = MC_SAMPLES,
    fdtd_steps: int = FDTD_STEPS,
    fdtd_skip: int = FDTD_SKIP,
) -> dict:
    """Score eroded, nominal, dilated, and Monte Carlo rings in both solvers."""
    field = ring_density()
    omega = 2.0 * math.pi * C0 / (WAVELENGTH_NM * 1e-9)
    print("  nominal   offset +0.0 nm", flush=True)
    nominal = evaluate_offset(
        field,
        0.0,
        label="nominal",
        omega_target=omega,
        mode=None,
        fdtd_steps=fdtd_steps,
        fdtd_skip=fdtd_skip,
    )
    if nominal.get("invalid"):
        raise RuntimeError("nominal ring did not produce a resonance")
    print(
        f"           λ {nominal['wavelength_fdfd_nm']:.2f} nm  "
        f"S {nominal['sensitivity_fdfd_nm_per_riu']:.1f}/{nominal['sensitivity_fdtd_nm_per_riu']:.1f} nm/RIU  "
        f"FOM {nominal['fom_fdfd']:.1f}/{nominal['fom_fdtd']:.1f}",
        flush=True,
    )
    rows = []
    for label, offset in (("eroded", -float(bias_um)), ("nominal", 0.0), ("dilated", float(bias_um))):
        if label == "nominal":
            rows.append(nominal)
            continue
        print(f"  {label:8s}  offset {offset * 1e3:+.1f} nm", flush=True)
        row = evaluate_offset(
            field,
            offset,
            label=label,
            omega_target=nominal["omega"],
            mode=nominal["ez"],
            fdtd_steps=fdtd_steps,
            fdtd_skip=fdtd_skip,
        )
        rows.append(row)
        if not row.get("invalid"):
            print(
                f"           λ {row['wavelength_fdfd_nm']:.2f} nm  "
                f"S {row['sensitivity_fdfd_nm_per_riu']:.1f}/{row['sensitivity_fdtd_nm_per_riu']:.1f} nm/RIU  "
                f"FOM {row['fom_fdfd']:.1f}/{row['fom_fdtd']:.1f}",
                flush=True,
            )

    samples = []
    for index, offset in enumerate(process_offsets(mc_samples)):
        print(f"  sample {index:02d}  offset {offset * 1e3:+.1f} nm", flush=True)
        row = evaluate_offset(
            field,
            offset,
            label=f"mc{index:02d}",
            omega_target=nominal["omega"],
            mode=nominal["ez"],
            fdtd_steps=fdtd_steps,
            fdtd_skip=fdtd_skip,
        )
        samples.append(row)
        if not row.get("invalid"):
            print(
                f"           λ {row['wavelength_fdfd_nm']:.2f} nm  "
                f"S {row['sensitivity_fdfd_nm_per_riu']:.1f}/{row['sensitivity_fdtd_nm_per_riu']:.1f} nm/RIU  "
                f"FOM {row['fom_fdfd']:.1f}/{row['fom_fdtd']:.1f}",
                flush=True,
            )

    scored = [row for row in rows + samples if not row.get("invalid")]
    return {
        "dx_nm": DX_UM * 1e3,
        "radius_um": RADIUS_UM,
        "width_um": WIDTH_UM,
        "n_clad": N_CLAD,
        "delta_n": DELTA_N,
        "bias_nm": float(bias_um) * 1e3,
        "mc_samples": int(mc_samples),
        "corners": rows,
        "samples": samples,
        "nominal": {key: value for key, value in nominal.items() if key != "ez"},
        "stability": {
            "sensitivity_fdfd": stability(scored, nominal, "sensitivity_fdfd_nm_per_riu"),
            "sensitivity_fdtd": stability(scored, nominal, "sensitivity_fdtd_nm_per_riu"),
            "fom_fdfd": stability(scored, nominal, "fom_fdfd"),
            "fom_fdtd": stability(scored, nominal, "fom_fdtd"),
        },
        "solver_agreement": {
            "mean_rel_sensitivity": float(np.mean(_finite(scored, "rel_sensitivity"))),
            "max_rel_sensitivity": float(np.max(_finite(scored, "rel_sensitivity"))),
            "mean_rel_wavelength": float(np.mean(_finite(scored, "rel_wavelength"))),
        },
    }


def _public(row: dict) -> dict:
    return {key: value for key, value in row.items() if key != "ez"}


def _jsonable(value):
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return None
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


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
        parts.append(f'<line x1="{px(x):.1f}" y1="{top}" x2="{px(x):.1f}" y2="{height - bottom}" stroke="#e4e4e0"/>')
        parts.append(f'<line x1="{left}" y1="{py(y):.1f}" x2="{width - right}" y2="{py(y):.1f}" stroke="#e4e4e0"/>')
        parts.append(
            f'<text x="{px(x):.1f}" y="{height - bottom + 18}" text-anchor="middle" font-family="ui-sans-serif, sans-serif" font-size="11" fill="#444">{x:.3g}</text>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{py(y) + 4:.1f}" text-anchor="end" font-family="ui-sans-serif, sans-serif" font-size="11" fill="#444">{y:.3g}</text>'
        )
    parts.append(f'<line x1="{left}" y1="{height - bottom}" x2="{width - right}" y2="{height - bottom}" stroke="#222"/>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height - bottom}" stroke="#222"/>')
    parts.append(
        f'<text x="{(left + width - right) / 2:.1f}" y="{height - 28}" text-anchor="middle" font-family="ui-sans-serif, sans-serif" font-size="12" fill="#222">{xlabel}</text>'
    )
    parts.append(
        f'<text x="18" y="{(top + height - bottom) / 2:.1f}" text-anchor="middle" transform="rotate(-90 18 {(top + height - bottom) / 2:.1f})" font-family="ui-sans-serif, sans-serif" font-size="12" fill="#222">{ylabel}</text>'
    )
    legend_x = left
    for name, points, color in series:
        ordered = sorted(points)
        path_d = " ".join(
            f"{'M' if index == 0 else 'L'}{px(x):.1f},{py(y):.1f}" for index, (x, y) in enumerate(ordered)
        )
        parts.append(f'<path d="{path_d}" fill="none" stroke="{color}" stroke-width="2"/>')
        for x, y in ordered:
            parts.append(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="3.2" fill="{color}"/>')
        parts.append(f'<rect x="{legend_x}" y="{height - 58}" width="10" height="10" fill="{color}"/>')
        parts.append(
            f'<text x="{legend_x + 14}" y="{height - 49}" font-family="ui-sans-serif, sans-serif" font-size="11" fill="#222">{name}</text>'
        )
        legend_x += 18 + 7 * len(name)
    parts.append(
        f'<text x="{left}" y="{height - 12}" font-family="ui-sans-serif, sans-serif" font-size="10" fill="#666">{caption}</text>'
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts))


def write_report(result: dict, out: Path = _OUT) -> None:
    out.mkdir(parents=True, exist_ok=True)
    corners = [_public(row) for row in result["corners"]]
    samples = [_public(row) for row in result["samples"]]
    payload = dict(result)
    payload["corners"] = corners
    payload["samples"] = samples
    (out / "sensing_benchmark.json").write_text(json.dumps(_jsonable(payload), indent=2))

    scored = [row for row in corners + samples if not row.get("invalid")]
    _svg(
        out / "sensing_sensitivity.svg",
        "Refractive-index sensitivity under process bias",
        "Sidewall offset (nm)",
        "Sensitivity (nm/RIU)",
        [
            (
                "FDFD",
                [(row["offset_nm"], row["sensitivity_fdfd_nm_per_riu"]) for row in scored],
                "#1f4b99",
            ),
            (
                "FDTD",
                [(row["offset_nm"], row["sensitivity_fdtd_nm_per_riu"]) for row in scored],
                "#b15c2e",
            ),
        ],
        "Source: sensing_benchmark.py · Δλ/Δn across cladding index 1.33 → 1.34",
    )
    _svg(
        out / "sensing_fom.svg",
        "Figure of merit under process bias",
        "Sidewall offset (nm)",
        "FOM (1/RIU)",
        [
            ("FDFD", [(row["offset_nm"], row["fom_fdfd"]) for row in scored], "#1f4b99"),
            ("FDTD", [(row["offset_nm"], row["fom_fdtd"]) for row in scored], "#b15c2e"),
        ],
        "Source: sensing_benchmark.py · FOM = S / (λ/Q)",
    )

    nom = result["nominal"]
    stab_s = result["stability"]["sensitivity_fdfd"]
    stab_f = result["stability"]["fom_fdfd"]
    agree = result["solver_agreement"]
    lines = [
        "# Sensing performance under process variations",
        "",
        "A silicon ring is biased by fabricated sidewall offsets. Each valid layout",
        "is solved in FDFD and in FDTD at cladding index 1.33 and 1.34. Sensitivity",
        "is Δλ/Δn. The figure of merit is S divided by the linewidth λ/Q.",
        "",
        "## Setup",
        "",
        f"- Ring radius {result['radius_um']:.1f} μm, width {result['width_um']*1e3:.0f} nm, grid {result['dx_nm']:.0f} nm.",
        f"- Design cladding n = {result['n_clad']:.2f}, index step Δn = {result['delta_n']:.2f}.",
        f"- Process corners: eroded / nominal / dilated at ±{result['bias_nm']:.0f} nm.",
        f"- Monte Carlo: {result['mc_samples']} normal sidewall offsets.",
        "- The resonance nearest 1550 nm is tracked by field overlap so a bias step does not hop to another azimuthal order.",
        "",
        "## Nominal sensor",
        "",
        f"- Wavelength {nom['wavelength_fdfd_nm']:.2f} nm FDFD, {nom['wavelength_fdtd_nm']:.2f} nm FDTD.",
        f"- Sensitivity {nom['sensitivity_fdfd_nm_per_riu']:.1f} nm/RIU FDFD, {nom['sensitivity_fdtd_nm_per_riu']:.1f} nm/RIU FDTD.",
        f"- FOM {nom['fom_fdfd']:.1f} FDFD, {nom['fom_fdtd']:.1f} FDTD.",
        f"- Loaded Q {nom['q_fdfd']:.0f} FDFD, {nom['q_fdtd']:.0f} FDTD.",
        "",
        "## Corners",
        "",
        "| Corner | Offset (nm) | λ FDFD (nm) | S FDFD | S FDTD | FOM FDFD | FOM FDTD |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in corners:
        if row.get("invalid"):
            lines.append(f"| {row['label']} | {row['offset_nm']:.1f} | invalid | — | — | — | — |")
            continue
        lines.append(
            f"| {row['label']} | {row['offset_nm']:.1f} | {row['wavelength_fdfd_nm']:.2f} | "
            f"{row['sensitivity_fdfd_nm_per_riu']:.1f} | {row['sensitivity_fdtd_nm_per_riu']:.1f} | "
            f"{row['fom_fdfd']:.1f} | {row['fom_fdtd']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Stability",
            "",
            f"- Sensitivity FDFD: mean {stab_s['mean']:.1f} nm/RIU, std {stab_s['std']:.1f}, "
            f"worst relative move from nominal {stab_s['worst_rel_from_nominal']*100:.1f}%.",
            f"- FOM FDFD: mean {stab_f['mean']:.1f}, std {stab_f['std']:.1f}, "
            f"worst relative move from nominal {stab_f['worst_rel_from_nominal']*100:.1f}%.",
            f"- FDTD vs FDFD sensitivity: mean relative gap {agree['mean_rel_sensitivity']*100:.2f}%, "
            f"max {agree['max_rel_sensitivity']*100:.2f}%.",
            "",
            "## Files",
            "",
            "- `sensing_benchmark.json` — corners, Monte Carlo rows, and stability summaries",
            "- `sensing_sensitivity.svg` — sensitivity versus sidewall offset",
            "- `sensing_fom.svg` — figure of merit versus sidewall offset",
            "",
            "Reproduce with `backend/.venv/bin/python sensing_benchmark.py` from `backend`.",
            "",
        ]
    )
    (out / "sensing_benchmark.md").write_text("\n".join(lines))


def main() -> None:
    print("Sensing benchmark", flush=True)
    result = run_benchmark()
    write_report(result)
    nom = result["nominal"]
    print(
        f"Wrote {_OUT} · S {nom['sensitivity_fdfd_nm_per_riu']:.1f} nm/RIU, "
        f"FOM {nom['fom_fdfd']:.1f}, "
        f"worst ΔS {result['stability']['sensitivity_fdfd']['worst_rel_from_nominal']*100:.1f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
