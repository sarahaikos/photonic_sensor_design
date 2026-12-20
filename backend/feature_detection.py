"""Linewidth, spacing, enclosed area, and boundary curvature of a layout.

Linewidth and spacing are measured on the medial axis. At each ridge pixel
the width is the chord from one boundary to the other along the direction
away from the nearest boundary: ``d_near + d_far - 1`` pixels. Chords that
leave the window are not features; they are the open cladding around a
guide that runs to the edge. Straight bars and the gap between them come
out on the pixel. A raster circle is within a couple of pixels because the
walk is diagonal.

Enclosed area is the area of a void that does not touch the window edge.
A hole in a ring is one such void. Open cladding around a guide is not.

Curvature of a density is the curvature of a smoothed core contour, in
1/length. Curvature of a polygon is the turning angle divided by the mean
length of the two edges that meet there, which is 1/R for a regular polygon
around a circle of radius R.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, label, maximum_filter

from geometry_bias import CouplerSection, DensityField, PolygonLoop, signed_area


Geometry = DensityField | PolygonLoop | CouplerSection


@dataclass(frozen=True)
class NarrowFeature:
    kind: str
    x: float
    y: float
    size: float
    pixel_count: int


@dataclass(frozen=True)
class CurvatureSample:
    x: float
    y: float
    kappa: float

    @property
    def radius(self) -> float:
        if abs(self.kappa) < 1e-12:
            return math.inf
        return 1.0 / abs(self.kappa)


@dataclass(frozen=True)
class EnclosedVoid:
    x: float
    y: float
    area: float
    pixel_count: int


@dataclass(frozen=True)
class FeatureReport:
    min_linewidth: float
    min_spacing: float
    narrow_gaps: tuple[NarrowFeature, ...]
    narrow_bridges: tuple[NarrowFeature, ...]
    max_abs_curvature: float
    min_radius: float
    mean_abs_curvature: float
    curvature_samples: tuple[CurvatureSample, ...]
    kappas: np.ndarray = field(repr=False)
    min_enclosed_area: float = math.inf
    enclosed_voids: tuple[EnclosedVoid, ...] = ()
    small_enclosed: tuple[EnclosedVoid, ...] = ()


def _medial_widths(feature: np.ndarray) -> np.ndarray:
    """Width in pixels on the medial axis. NaN everywhere else.

    ``feature`` is the set being measured: core pixels for linewidth, void
    pixels for spacing. A width is recorded only when the far end of the
    chord lands on the complement inside the window.
    """
    feature = np.asarray(feature, dtype=bool)
    width = np.full(feature.shape, np.nan, dtype=float)
    if feature.size == 0 or not np.any(feature) or np.all(feature):
        return width
    dist, indices = distance_transform_edt(feature, return_indices=True)
    nearest_y = indices[0]
    nearest_x = indices[1]
    ridge = feature & (dist + 1e-9 >= maximum_filter(dist, size=3)) & (dist > 0.0)
    rows, cols = feature.shape
    limit = rows + cols + 2
    for y, x in zip(*np.nonzero(ridge)):
        vy = float(y - nearest_y[y, x])
        vx = float(x - nearest_x[y, x])
        norm = math.hypot(vy, vx)
        if norm < 0.5:
            continue
        uy = vy / norm
        ux = vx / norm
        far = None
        for step in range(1, limit):
            y2 = int(round(y + step * uy))
            x2 = int(round(x + step * ux))
            if y2 < 0 or x2 < 0 or y2 >= rows or x2 >= cols:
                far = None
                break
            if not feature[y2, x2]:
                far = step
                break
        if far is None:
            continue
        width[y, x] = float(dist[y, x] + far - 1.0)
    return width


def _minimum(width_px: np.ndarray, dx: float) -> float:
    finite = width_px[np.isfinite(width_px)]
    if finite.size == 0:
        return math.inf
    return float(np.min(finite) * dx)


def _cluster_narrow(
    width_px: np.ndarray,
    dx: float,
    origin: tuple[float, float],
    limit: float,
    kind: str,
) -> tuple[NarrowFeature, ...]:
    if not np.isfinite(limit) or limit <= 0.0:
        return ()
    mask = np.isfinite(width_px) & (width_px * dx < limit)
    labeled, count = label(mask)
    found: list[NarrowFeature] = []
    for index in range(1, count + 1):
        ys, xs = np.nonzero(labeled == index)
        local = width_px[ys, xs]
        pick = int(np.argmin(local))
        y = int(ys[pick])
        x = int(xs[pick])
        found.append(
            NarrowFeature(
                kind=kind,
                x=float(origin[0] + x * dx),
                y=float(origin[1] + y * dx),
                size=float(local[pick] * dx),
                pixel_count=int(ys.size),
            )
        )
    found.sort(key=lambda item: (item.size, item.x, item.y))
    return tuple(found)


def _rasterize(vertices: np.ndarray, dx: float) -> tuple[np.ndarray, tuple[float, float]]:
    pad = 2.0 * dx
    min_x = float(np.min(vertices[:, 0]) - pad)
    min_y = float(np.min(vertices[:, 1]) - pad)
    max_x = float(np.max(vertices[:, 0]) + pad)
    max_y = float(np.max(vertices[:, 1]) + pad)
    xs = np.arange(min_x, max_x, dx)
    ys = np.arange(min_y, max_y, dx)
    if xs.size < 3 or ys.size < 3:
        raise ValueError("polygon raster has no interior; choose a smaller dx")
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    flat_x = xx.ravel()
    flat_y = yy.ravel()
    inside = np.zeros(flat_x.shape, dtype=bool)
    n = len(vertices)
    for i in range(n):
        x1, y1 = vertices[i]
        x2, y2 = vertices[(i + 1) % n]
        crosses = (y1 > flat_y) != (y2 > flat_y)
        x_hit = (x2 - x1) * (flat_y - y1) / (y2 - y1 + 1e-30) + x1
        inside[crosses] ^= flat_x[crosses] < x_hit[crosses]
    return inside.reshape(xx.shape).astype(float), (min_x, min_y)


def vertex_curvatures(vertices: np.ndarray) -> tuple[np.ndarray, tuple[CurvatureSample, ...]]:
    """Turning curvature at each polygon vertex, in 1/length, and the samples."""
    v = np.asarray(vertices, dtype=float)
    n = len(v)
    kappas = np.zeros(n, dtype=float)
    samples: list[CurvatureSample] = []
    if n < 3 or abs(signed_area(v)) <= 1e-15:
        return kappas[:0], ()
    for i in range(n):
        previous = v[(i - 1) % n]
        current = v[i]
        nxt = v[(i + 1) % n]
        incoming = current - previous
        outgoing = nxt - current
        length_in = float(np.linalg.norm(incoming))
        length_out = float(np.linalg.norm(outgoing))
        if length_in < 1e-15 or length_out < 1e-15:
            kappa = 0.0
        else:
            cosine = float(np.clip(np.dot(incoming, outgoing) / (length_in * length_out), -1.0, 1.0))
            turn = math.acos(cosine)
            cross = float(incoming[0] * outgoing[1] - incoming[1] * outgoing[0])
            signed = math.copysign(turn, cross)
            kappa = signed / (0.5 * (length_in + length_out))
        kappas[i] = kappa
        samples.append(CurvatureSample(float(current[0]), float(current[1]), float(kappa)))
    return kappas, tuple(samples)


def _density_kappas(
    solid: np.ndarray,
    dx: float,
    origin: tuple[float, float],
    *,
    sigma: float = 1.0,
    margin: int = 3,
) -> tuple[np.ndarray, tuple[CurvatureSample, ...]]:
    """Curvature of a smoothed core contour. A straight edge is about zero.

    The contour of a disk has positive curvature when the core is the interior.
    Samples within ``margin`` pixels of the window edge are dropped so the
    frame itself is not read as a corner.
    """
    if solid.size == 0 or not np.any(solid) or np.all(solid):
        return np.zeros(0, dtype=float), ()
    field = gaussian_filter(solid.astype(float), sigma)
    gy, gx = np.gradient(field)
    gxx = np.gradient(gx, axis=1)
    gyy = np.gradient(gy, axis=0)
    gxy = np.gradient(gx, axis=0)
    numerator = gxx * gy * gy - 2.0 * gxy * gx * gy + gyy * gx * gx
    grad2 = gx * gx + gy * gy
    kappa = np.zeros_like(field)
    usable = grad2 > 1e-8
    kappa[usable] = -numerator[usable] / np.power(grad2[usable], 1.5) / dx
    boundary = usable & (field > 0.2) & (field < 0.8)
    if margin > 0 and min(solid.shape) > 2 * margin:
        boundary[:margin, :] = False
        boundary[-margin:, :] = False
        boundary[:, :margin] = False
        boundary[:, -margin:] = False
    ys, xs = np.nonzero(boundary)
    if ys.size == 0:
        return np.zeros(0, dtype=float), ()
    values = kappa[ys, xs]
    samples = [
        CurvatureSample(float(origin[0] + x * dx), float(origin[1] + y * dx), float(k))
        for y, x, k in zip(ys, xs, values)
    ]
    return np.asarray(values, dtype=float), tuple(samples)


def _empty_report() -> FeatureReport:
    return FeatureReport(
        min_linewidth=math.inf,
        min_spacing=math.inf,
        narrow_gaps=(),
        narrow_bridges=(),
        max_abs_curvature=0.0,
        min_radius=math.inf,
        mean_abs_curvature=0.0,
        curvature_samples=(),
        kappas=np.zeros(0, dtype=float),
        min_enclosed_area=math.inf,
        enclosed_voids=(),
        small_enclosed=(),
    )


def enclosed_voids(solid: np.ndarray, dx: float, origin: tuple[float, float] = (0.0, 0.0)) -> tuple[EnclosedVoid, ...]:
    """Voids that do not touch the window edge, with area in length squared."""
    solid = np.asarray(solid, dtype=bool)
    void = ~solid
    if void.size == 0 or not np.any(void):
        return ()
    labeled, count = label(void)
    if count == 0:
        return ()
    border = set(int(v) for v in np.unique(labeled[0, :]))
    border.update(int(v) for v in np.unique(labeled[-1, :]))
    border.update(int(v) for v in np.unique(labeled[:, 0]))
    border.update(int(v) for v in np.unique(labeled[:, -1]))
    border.discard(0)
    found: list[EnclosedVoid] = []
    pixel_area = float(dx) * float(dx)
    for index in range(1, count + 1):
        if index in border:
            continue
        ys, xs = np.nonzero(labeled == index)
        if ys.size == 0:
            continue
        found.append(
            EnclosedVoid(
                x=float(origin[0] + float(np.mean(xs)) * dx),
                y=float(origin[1] + float(np.mean(ys)) * dx),
                area=float(ys.size) * pixel_area,
                pixel_count=int(ys.size),
            )
        )
    found.sort(key=lambda item: (item.area, item.x, item.y))
    return tuple(found)


def _small_enclosed(voids: tuple[EnclosedVoid, ...], limit: float) -> tuple[EnclosedVoid, ...]:
    if not np.isfinite(limit) or limit <= 0.0:
        return ()
    return tuple(item for item in voids if item.area < limit)


def _finish(
    linewidth_px: np.ndarray,
    spacing_px: np.ndarray,
    dx: float,
    origin: tuple[float, float],
    kappas: np.ndarray,
    samples: tuple[CurvatureSample, ...],
    min_linewidth: float,
    min_spacing: float,
    voids: tuple[EnclosedVoid, ...] = (),
    min_enclosed_area: float = 0.0,
) -> FeatureReport:
    if kappas.size:
        absolute = np.abs(kappas)
        max_abs = float(np.max(absolute))
        mean_abs = float(np.mean(absolute))
    else:
        max_abs = 0.0
        mean_abs = 0.0
    min_radius = 1.0 / max_abs if max_abs > 1e-12 else math.inf
    order = sorted(samples, key=lambda sample: abs(sample.kappa), reverse=True)
    smallest = min((item.area for item in voids), default=math.inf)
    return FeatureReport(
        min_linewidth=_minimum(linewidth_px, dx),
        min_spacing=_minimum(spacing_px, dx),
        narrow_gaps=_cluster_narrow(spacing_px, dx, origin, min_spacing, "gap"),
        narrow_bridges=_cluster_narrow(linewidth_px, dx, origin, min_linewidth, "bridge"),
        max_abs_curvature=max_abs,
        min_radius=min_radius,
        mean_abs_curvature=mean_abs,
        curvature_samples=tuple(order[:12]),
        kappas=np.array(kappas, dtype=float, copy=True),
        min_enclosed_area=float(smallest),
        enclosed_voids=voids,
        small_enclosed=_small_enclosed(voids, min_enclosed_area),
    )


def analyze_features(
    geometry: Geometry,
    *,
    min_linewidth: float = 0.0,
    min_spacing: float = 0.0,
    min_enclosed_area: float = 0.0,
    dx: float | None = None,
) -> FeatureReport:
    """Measure the narrowest core, the narrowest gap, enclosed voids, and curvature.

    ``min_linewidth``, ``min_spacing``, and ``min_enclosed_area`` are the
    foundry limits used to collect violations. Pass 0 to measure the minima
    without flagging any of them. Lengths are in the geometry's own unit.
    """
    if isinstance(geometry, CouplerSection):
        origin = (0.0, 0.0)
        linewidth = np.array([[geometry.width_um]])
        spacing = np.array([[geometry.gap_um]])
        # Coupler strips are straight, so the sidewall curvature is zero.
        # The gap is open cladding, not an enclosed void.
        # The 1x1 arrays are already in length units: dx = 1 keeps them so.
        return _finish(
            linewidth,
            spacing,
            1.0,
            origin,
            np.zeros(0, dtype=float),
            (),
            min_linewidth,
            min_spacing,
            (),
            min_enclosed_area,
        )
    if isinstance(geometry, PolygonLoop):
        vertices = geometry.vertices
        if len(vertices) < 3:
            return _empty_report()
        kappas, samples = vertex_curvatures(vertices)
        span = max(float(np.ptp(vertices[:, 0])), float(np.ptp(vertices[:, 1])), 1e-9)
        pitch = float(dx) if dx is not None else span / 64.0
        if pitch <= 0.0:
            raise ValueError("dx must be positive")
        try:
            raster, origin = _rasterize(vertices, pitch)
        except ValueError:
            return _empty_report()
        solid = raster >= 0.5
        return _finish(
            _medial_widths(solid),
            _medial_widths(~solid),
            pitch,
            origin,
            kappas,
            samples,
            min_linewidth,
            min_spacing,
            enclosed_voids(solid, pitch, origin),
            min_enclosed_area,
        )
    if isinstance(geometry, DensityField):
        solid = geometry.rho >= 0.5
        kappas, samples = _density_kappas(solid, geometry.dx, geometry.origin)
        return _finish(
            _medial_widths(solid),
            _medial_widths(~solid),
            geometry.dx,
            geometry.origin,
            kappas,
            samples,
            min_linewidth,
            min_spacing,
            enclosed_voids(solid, geometry.dx, geometry.origin),
            min_enclosed_area,
        )
    raise TypeError(f"unsupported geometry {type(geometry).__name__}")
