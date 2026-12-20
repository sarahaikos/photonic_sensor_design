"""Signed boundary offsets for a mask, a polygon, or a coupler cross-section.

A positive offset grows the core: every sidewall moves outward. A negative
offset shrinks it. Lithography and etch bias are this kind of move, so a
directional coupler gets wider guides and a narrower gap when the offset is
positive. The input geometry is never written to. A zero offset is a copy.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import distance_transform_edt, label

from mfs_brush import circular_offsets, dilate_vjp, erode_vjp, soft_dilate, soft_erode


@dataclass(frozen=True)
class DensityField:
    """Core density on a grid. ``rho`` is 1 in the core and 0 in the cladding.

    ``dx`` and ``origin`` are in the same length unit as the bias offset
    (micrometers everywhere else in this project). ``origin`` is the center
    of pixel ``[0, 0]``, x along columns and y along rows.
    """

    rho: np.ndarray
    dx: float
    origin: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        rho = np.array(self.rho, dtype=float, copy=True)
        if rho.ndim != 2:
            raise ValueError("density must be a 2D array")
        if not np.isfinite(self.dx) or self.dx <= 0:
            raise ValueError("dx must be positive")
        origin = (float(self.origin[0]), float(self.origin[1]))
        object.__setattr__(self, "rho", rho)
        object.__setattr__(self, "origin", origin)


@dataclass(frozen=True)
class PolygonLoop:
    """One closed solid boundary, in the same length unit as the bias offset."""

    vertices: np.ndarray

    def __post_init__(self) -> None:
        vertices = np.array(self.vertices, dtype=float, copy=True)
        if vertices.ndim != 2 or vertices.shape[1] != 2:
            raise ValueError("vertices must have shape (N, 2)")
        object.__setattr__(self, "vertices", vertices)


@dataclass(frozen=True)
class CouplerSection:
    """Two parallel core strips. A sidewall offset changes width and gap together.

    Positive offset: each of the four sidewalls moves outward, so
    ``width`` grows by twice the offset and ``gap`` shrinks by twice the offset.
    """

    width_um: float
    gap_um: float
    length_um: float = 4.0
    height_nm: float = 220.0
    wavelength_nm: float = 1550.0
    n_clad: float = 1.33
    polarization: str = "TE"


Geometry = DensityField | PolygonLoop | CouplerSection


@dataclass(frozen=True)
class GeometryCheck:
    invalid: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class BiasVariant:
    offset: float
    geometry: Geometry
    invalid: bool
    reasons: tuple[str, ...]


def signed_area(vertices: np.ndarray) -> float:
    """Signed area. Positive when the boundary is counter-clockwise."""
    v = np.asarray(vertices, dtype=float)
    x, y = v[:, 0], v[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def copy_geometry(geometry: Geometry) -> Geometry:
    if isinstance(geometry, DensityField):
        return DensityField(geometry.rho, geometry.dx, geometry.origin)
    if isinstance(geometry, PolygonLoop):
        return PolygonLoop(geometry.vertices)
    if isinstance(geometry, CouplerSection):
        return replace(geometry)
    raise TypeError(f"unsupported geometry {type(geometry).__name__}")


def _signed_distance(solid: np.ndarray) -> np.ndarray:
    """Pixels inside the core are positive. Outside the window counts as cladding."""
    solid = np.asarray(solid, dtype=bool)
    if not np.any(solid):
        return np.full(solid.shape, -1.0e6, dtype=float)
    padded = np.pad(solid, 1, mode="constant", constant_values=False)
    inside = distance_transform_edt(padded)
    outside = distance_transform_edt(~padded)
    # Center-to-center distance is half a pixel past the contour, so the
    # contour itself sits at ±0.5. Positive offset and negative offset then
    # move that contour by the same number of pixels.
    signed = np.where(padded, inside - 0.5, -(outside - 0.5))
    return signed[1:-1, 1:-1]


def hard_offset_density(rho: np.ndarray, offset_px: float, threshold: float = 0.5) -> np.ndarray:
    """Move the 0.5 contour by ``offset_px`` pixels. Positive grows the core.

    A zero offset copies ``rho`` and leaves gray values alone. Any other
    offset returns a new binary mask; it does not write into ``rho``.
    """
    rho = np.asarray(rho, dtype=float)
    if abs(float(offset_px)) <= 1e-12:
        return np.array(rho, dtype=float, copy=True)
    distance = _signed_distance(rho >= threshold)
    return (distance + float(offset_px) >= 0.0).astype(float)


def _disk(rho: np.ndarray, radius: int, sign: float, beta: float) -> np.ndarray:
    if radius <= 0:
        return np.array(rho, dtype=float, copy=True)
    offsets = circular_offsets(radius)
    if sign > 0.0:
        return soft_dilate(rho, offsets, beta)
    return soft_erode(rho, offsets, beta)


def _disk_vjp(rho: np.ndarray, radius: int, sign: float, beta: float, upstream: np.ndarray) -> np.ndarray:
    if radius <= 0:
        return np.array(upstream, dtype=float, copy=True)
    offsets = circular_offsets(radius)
    if sign > 0.0:
        return dilate_vjp(rho, offsets, beta, upstream)
    return erode_vjp(rho, offsets, beta, upstream)


def soft_offset_density(rho: np.ndarray, offset_px: float, beta: float = 8.0) -> np.ndarray:
    """Smooth dilation or erosion. Fractional pixels blend the two nearest radii.

    The map is the one whose vector-Jacobian product is ``offset_density_vjp``.
    A constant field is unchanged, and ``rho`` is not modified.
    """
    rho = np.asarray(rho, dtype=float)
    magnitude = abs(float(offset_px))
    if magnitude <= 1e-12:
        return np.array(rho, dtype=float, copy=True)
    sign = 1.0 if offset_px > 0.0 else -1.0
    lower = int(np.floor(magnitude))
    fraction = magnitude - lower
    near = _disk(rho, lower, sign, beta)
    if fraction <= 1e-12:
        return near
    far = _disk(rho, lower + 1, sign, beta)
    return (1.0 - fraction) * near + fraction * far


def offset_density_vjp(
    rho: np.ndarray,
    offset_px: float,
    beta: float,
    upstream: np.ndarray,
) -> np.ndarray:
    """∂J/∂ρ for a scalar that depends on ``soft_offset_density`` through ``upstream``."""
    upstream = np.asarray(upstream, dtype=float)
    magnitude = abs(float(offset_px))
    if magnitude <= 1e-12:
        return np.array(upstream, dtype=float, copy=True)
    sign = 1.0 if offset_px > 0.0 else -1.0
    lower = int(np.floor(magnitude))
    fraction = magnitude - lower
    grad = (1.0 - fraction) * _disk_vjp(rho, lower, sign, beta, upstream)
    if fraction > 1e-12:
        grad = grad + fraction * _disk_vjp(rho, lower + 1, sign, beta, upstream)
    return grad


def _unit(vector: np.ndarray) -> np.ndarray | None:
    length = float(np.linalg.norm(vector))
    if length < 1e-15:
        return None
    return vector / length


def _line_intersection(
    point: np.ndarray,
    direction: np.ndarray,
    other_point: np.ndarray,
    other_direction: np.ndarray,
) -> np.ndarray | None:
    cross = float(direction[0] * other_direction[1] - direction[1] * other_direction[0])
    if abs(cross) < 1e-12:
        return None
    delta = other_point - point
    distance = float(delta[0] * other_direction[1] - delta[1] * other_direction[0]) / cross
    return point + distance * direction


def offset_polygon(vertices: np.ndarray, offset: float) -> np.ndarray:
    """Parallel-curve offset. Positive moves each edge along its outward normal.

    Winding is preserved, so a clockwise loop stays clockwise. The input
    array is not modified. A collapsed or reversed result is returned as-is
    and ``detect_invalid`` flags it.
    """
    v = np.array(vertices, dtype=float, copy=True)
    n = len(v)
    if n == 0 or abs(float(offset)) <= 1e-15:
        return v
    wind = 1.0 if signed_area(v) >= 0.0 else -1.0
    tangents: list[np.ndarray] = []
    normals: list[np.ndarray] = []
    for i in range(n):
        tangent = _unit(v[(i + 1) % n] - v[i])
        if tangent is None:
            return v
        # Right of the tangent is outward for a counter-clockwise loop.
        tangents.append(tangent)
        normals.append(wind * np.array([tangent[1], -tangent[0]]))
    out = np.zeros_like(v)
    shift = float(offset)
    for i in range(n):
        previous = i - 1
        point = _line_intersection(
            v[i] + shift * normals[previous],
            tangents[previous],
            v[i] + shift * normals[i],
            tangents[i],
        )
        if point is None:
            normal = normals[previous] + normals[i]
            direction = _unit(normal)
            point = v[i] + shift * (direction if direction is not None else normals[i])
        out[i] = point
    return out


def offset_coupler(section: CouplerSection, offset: float) -> CouplerSection:
    """Grow or shrink both strips. Positive offset widens the core and closes the gap."""
    shift = float(offset)
    return replace(
        section,
        width_um=float(section.width_um) + 2.0 * shift,
        gap_um=float(section.gap_um) - 2.0 * shift,
    )


def _radius(radius: float, name: str) -> float:
    value = float(radius)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} radius must be a non-negative length")
    return value


def dilate(geometry: Geometry, radius: float, *, soft: bool = False, beta: float = 8.0) -> Geometry:
    """Morphological dilation by a disk of ``radius``.
    Every core pixel grows out to ``radius``. On a coupler that is the same
    sidewall move as a positive offset of ``radius``: the guides widen and
    the gap closes. ``radius`` is in the geometry's length unit. Zero returns
    a copy. The input is not modified.
    """
    return apply_boundary_offset(geometry, _radius(radius, "dilation"), soft=soft, beta=beta)


def erode(geometry: Geometry, radius: float, *, soft: bool = False, beta: float = 8.0) -> Geometry:
    """Morphological erosion by a disk of ``radius``.
    Core that cannot hold the disk is removed. On a coupler the guides narrow
    and the gap opens. ``radius`` is in the geometry's length unit. Zero
    returns a copy. The input is not modified.
    """
    return apply_boundary_offset(geometry, -_radius(radius, "erosion"), soft=soft, beta=beta)


def dilate_density_vjp(
    rho: np.ndarray,
    radius_px: float,
    beta: float,
    upstream: np.ndarray,
) -> np.ndarray:
    """∂J/∂ρ for a loss that depends on the smooth dilation of ``rho``."""
    return offset_density_vjp(rho, _radius(radius_px, "dilation"), beta, upstream)


def erode_density_vjp(
    rho: np.ndarray,
    radius_px: float,
    beta: float,
    upstream: np.ndarray,
) -> np.ndarray:
    """∂J/∂ρ for a loss that depends on the smooth erosion of ``rho``."""
    return offset_density_vjp(rho, -_radius(radius_px, "erosion"), beta, upstream)


def apply_boundary_offset(
    geometry: Geometry,
    offset: float,
    *,
    soft: bool = False,
    beta: float = 8.0,
) -> Geometry:
    """Return a new geometry whose boundary has moved by ``offset``.

    Positive grows the core, negative shrinks it. ``soft`` uses the smooth
    disk on a density so an optimizer can differentiate the offset. Polygon
    and coupler offsets are exact either way.
    """
    if isinstance(geometry, DensityField):
        pixels = float(offset) / geometry.dx
        if soft:
            rho = soft_offset_density(geometry.rho, pixels, beta)
        else:
            rho = hard_offset_density(geometry.rho, pixels)
        return DensityField(rho, geometry.dx, geometry.origin)
    if isinstance(geometry, PolygonLoop):
        return PolygonLoop(offset_polygon(geometry.vertices, offset))
    if isinstance(geometry, CouplerSection):
        return offset_coupler(geometry, offset)
    raise TypeError(f"unsupported geometry {type(geometry).__name__}")


def _component_count(solid: np.ndarray) -> int:
    solid = np.asarray(solid, dtype=bool)
    if not np.any(solid):
        return 0
    return int(label(solid)[1])


def _enclosed_voids(solid: np.ndarray) -> int:
    """Void regions that do not touch the window edge. A hole in a ring is one."""
    void = ~np.asarray(solid, dtype=bool)
    if not np.any(void):
        return 0
    labeled, count = label(void)
    if count == 0:
        return 0
    border = set(int(v) for v in np.unique(labeled[0, :]))
    border.update(int(v) for v in np.unique(labeled[-1, :]))
    border.update(int(v) for v in np.unique(labeled[:, 0]))
    border.update(int(v) for v in np.unique(labeled[:, -1]))
    border.discard(0)
    return int(count - len(border))


def _offset_edges_reversed(reference: np.ndarray, current: np.ndarray) -> bool:
    """True when an edge flipped, which means the offset ate through the solid."""
    count = len(reference)
    for index in range(count):
        original = reference[(index + 1) % count] - reference[index]
        moved = current[(index + 1) % count] - current[index]
        if float(np.dot(original, moved)) <= 0.0:
            return True
    return False


def _segments_cross(a, b, c, d) -> bool:
    def orient(p, q, r) -> float:
        return float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    left = orient(a, b, c)
    right = orient(a, b, d)
    other_left = orient(c, d, a)
    other_right = orient(c, d, b)
    return left * right < 0.0 and other_left * other_right < 0.0


def _polygon_reasons(vertices: np.ndarray) -> list[str]:
    reasons: list[str] = []
    if not np.isfinite(vertices).all():
        reasons.append("non_finite")
        return reasons
    if len(vertices) < 3:
        reasons.append("too_few_vertices")
        return reasons
    edges = np.linalg.norm(np.roll(vertices, -1, axis=0) - vertices, axis=1)
    if np.any(edges < 1e-12):
        reasons.append("degenerate_edge")
    if abs(signed_area(vertices)) <= 1e-12:
        reasons.append("degenerate_area")
    n = len(vertices)
    hit = False
    for i in range(n):
        for j in range(i + 1, n):
            adjacent = j == i + 1 or (i == 0 and j == n - 1)
            if adjacent:
                continue
            if _segments_cross(vertices[i], vertices[(i + 1) % n], vertices[j], vertices[(j + 1) % n]):
                hit = True
                break
        if hit:
            break
    if hit:
        reasons.append("self_intersection")
    return reasons


def detect_invalid(geometry: Geometry, reference: Geometry | None = None) -> GeometryCheck:
    """Flag masks that vanished, flooded, merged, or crossed themselves.

    ``reference`` is the unbiased geometry. A drop in the number of core
    pieces (two guides that grow together) or in the number of enclosed
    holes is invalid only when that reference is supplied. The reference
    itself is not modified.
    """
    reasons: list[str] = []
    if isinstance(geometry, DensityField):
        rho = geometry.rho
        if not np.isfinite(rho).all():
            reasons.append("non_finite")
        elif np.any(rho < -1e-6) or np.any(rho > 1.0 + 1e-6):
            reasons.append("out_of_range")
        else:
            solid = rho >= 0.5
            if not np.any(solid):
                reasons.append("empty")
            elif np.all(solid):
                reasons.append("flooded")
            if isinstance(reference, DensityField) and reference.rho.shape == rho.shape:
                before = reference.rho >= 0.5
                if _component_count(solid) < _component_count(before):
                    reasons.append("components_lost")
                if _enclosed_voids(solid) < _enclosed_voids(before):
                    reasons.append("gaps_closed")
    elif isinstance(geometry, PolygonLoop):
        reasons.extend(_polygon_reasons(geometry.vertices))
        if isinstance(reference, PolygonLoop) and geometry.vertices.shape == reference.vertices.shape:
            if signed_area(reference.vertices) * signed_area(geometry.vertices) < 0.0:
                reasons.append("inverted")
            if _offset_edges_reversed(reference.vertices, geometry.vertices):
                reasons.append("collapsed")
    elif isinstance(geometry, CouplerSection):
        values = (
            geometry.width_um,
            geometry.gap_um,
            geometry.length_um,
            geometry.height_nm,
            geometry.wavelength_nm,
        )
        if not all(np.isfinite(v) for v in values):
            reasons.append("non_finite")
        if not np.isfinite(geometry.width_um) or geometry.width_um <= 0.0:
            reasons.append("non_positive_width")
        if not np.isfinite(geometry.gap_um) or geometry.gap_um <= 0.0:
            reasons.append("non_positive_gap")
        if not np.isfinite(geometry.length_um) or geometry.length_um <= 0.0:
            reasons.append("non_positive_length")
    else:
        raise TypeError(f"unsupported geometry {type(geometry).__name__}")
    # Keep the first occurrence of each reason, in discovery order.
    ordered = tuple(dict.fromkeys(reasons))
    return GeometryCheck(invalid=bool(ordered), reasons=ordered)


def generate_variants(
    geometry: Geometry,
    offsets,
    *,
    soft: bool = False,
    beta: float = 8.0,
) -> list[BiasVariant]:
    """One biased copy per offset, including whatever magnitudes the caller lists.

    The original geometry is left unchanged. Each variant carries its own
    array or vertex buffer.
    """
    variants: list[BiasVariant] = []
    for offset in offsets:
        biased = apply_boundary_offset(geometry, float(offset), soft=soft, beta=beta)
        check = detect_invalid(biased, reference=geometry)
        variants.append(
            BiasVariant(
                offset=float(offset),
                geometry=biased,
                invalid=check.invalid,
                reasons=check.reasons,
            )
        )
    return variants
