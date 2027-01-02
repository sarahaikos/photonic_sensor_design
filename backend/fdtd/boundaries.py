"""CPML absorbing boundaries, plus periodic / symmetry flags."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fdtd.materials import EPS0, MU0


@dataclass
class BoundarySpec:
    kind: str  # cpml | pbc | bloch | pec | pmc
    npml: int
    m: int = 3
    r0: float = 1e-12
    kappa_max: float = 7.0
    symmetry_x: str | None = None  # even | odd
    symmetry_y: str | None = None
    bloch_kx: float = 0.0
    bloch_ky: float = 0.0

    def to_dict(self) -> dict:
        return {
            "absorbing": "CPML" if self.kind == "cpml" else self.kind,
            "npml": self.npml,
            "polynomial_m": self.m,
            "kappa_max": self.kappa_max,
            "symmetry_x": self.symmetry_x,
            "symmetry_y": self.symmetry_y,
            "periodic": self.kind == "pbc",
            "bloch": self.kind == "bloch",
            "domain_reduction": _reduction(self.symmetry_x, self.symmetry_y),
        }


def _reduction(sx: str | None, sy: str | None) -> str:
    n = (2 if sx else 1) * (2 if sy else 1)
    return f"{n}x" if n > 1 else "none"


def cpml_profile(npml: int, dx: float, dt: float, n_max: float, m: int = 3, kappa_max: float = 7.0):
    """1D CPML σ, κ, b, c along one axis (Gedney)."""
    sigma_max = 0.8 * (m + 1) / (MU0 / EPS0) ** 0.5 / dx / n_max * 0.5
    # σ_max ≈ (m+1)/(150 π n dx) in SI-ish; use Taflove form:
    eta = (MU0 / EPS0) ** 0.5
    sigma_max = (m + 1) / (150.0 * np.pi * n_max * dx)
    rho = (np.arange(npml) + 0.5) / npml
    sigma = sigma_max * rho**m
    kappa = 1.0 + (kappa_max - 1.0) * rho**m
    alpha = 0.05 * (1.0 - rho)
    denom = kappa * EPS0 + dt * (sigma + kappa * alpha * EPS0)
    b = np.exp(-(sigma / kappa + alpha) * dt / EPS0)
    c = (sigma * (b - 1.0)) / (sigma * kappa + kappa**2 * alpha * EPS0 + 1e-30)
    return sigma, kappa, b, c, eta, sigma_max


def _fwd(field: np.ndarray, axis: int, spacing: float) -> np.ndarray:
    """Forward difference with a PEC exterior sample of zero."""
    out = np.zeros_like(field)
    if axis == 0:
        out[:-1, :] = (field[1:, :] - field[:-1, :]) / spacing
        out[-1, :] = -field[-1, :] / spacing
    else:
        out[:, :-1] = (field[:, 1:] - field[:, :-1]) / spacing
        out[:, -1] = -field[:, -1] / spacing
    return out


def _bwd(field: np.ndarray, axis: int, spacing: float) -> np.ndarray:
    """Backward difference with a PEC exterior sample of zero."""
    out = np.zeros_like(field)
    if axis == 0:
        out[1:, :] = (field[1:, :] - field[:-1, :]) / spacing
        out[0, :] = field[0, :] / spacing
    else:
        out[:, 1:] = (field[:, 1:] - field[:, :-1]) / spacing
        out[:, 0] = field[:, 0] / spacing
    return out


def _stretch_1d(n: int, npml: int, kappa: np.ndarray, b: np.ndarray, c: np.ndarray):
    kappa_1d = np.ones(n)
    b_1d = np.ones(n)
    c_1d = np.zeros(n)
    if npml < 1 or n < 2 * npml:
        return kappa_1d, b_1d, c_1d
    kappa_1d[:npml] = kappa[::-1]
    b_1d[:npml] = b[::-1]
    c_1d[:npml] = c[::-1]
    kappa_1d[-npml:] = kappa
    b_1d[-npml:] = b
    c_1d[-npml:] = c
    return kappa_1d, b_1d, c_1d


class CPML:
    """2D TMz convolutional PML. Corrects an unstretched Yee step in the outer cells."""

    def __init__(self, nx: int, ny: int, npml: int, dx: float, dy: float, dt: float, n_max: float):
        self.npml = int(npml)
        self.nx = int(nx)
        self.ny = int(ny)
        _, kx, bx, cx, _, _ = cpml_profile(self.npml, dx, dt, n_max)
        _, ky, by, cy, _, _ = cpml_profile(self.npml, dy, dt, n_max)
        self.kappa_x, self.bx, self.cx = _stretch_1d(self.nx, self.npml, kx, bx, cx)
        self.kappa_y, self.by, self.cy = _stretch_1d(self.ny, self.npml, ky, by, cy)
        self.psi_ezx = np.zeros((self.nx, self.ny))
        self.psi_ezy = np.zeros((self.nx, self.ny))
        self.psi_hxy = np.zeros((self.nx, self.ny))
        self.psi_hyx = np.zeros((self.nx, self.ny))

    def correct_h(self, ez: np.ndarray, hx: np.ndarray, hy: np.ndarray, dt: float, dx: float, dy: float) -> None:
        """Replace the unstretched H curl with the CPML stretched curl."""
        ez2 = np.asarray(ez, dtype=np.float64).reshape(self.nx, self.ny)
        hx2 = np.asarray(hx, dtype=np.float64).reshape(self.nx, self.ny)
        hy2 = np.asarray(hy, dtype=np.float64).reshape(self.nx, self.ny)
        dez_dy = _fwd(ez2, 1, dy)
        dez_dx = _fwd(ez2, 0, dx)
        self.psi_hxy = self.by * self.psi_hxy + self.cy * dez_dy
        self.psi_hyx = self.bx[:, None] * self.psi_hyx + self.cx[:, None] * dez_dx
        hx2 -= (dt / MU0) * ((1.0 / self.kappa_y - 1.0) * dez_dy + self.psi_hxy)
        hy2 += (dt / MU0) * ((1.0 / self.kappa_x[:, None] - 1.0) * dez_dx + self.psi_hyx)
        hx[...] = hx2.reshape(hx.shape)
        hy[...] = hy2.reshape(hy.shape)

    def correct_e(
        self,
        ez: np.ndarray,
        hx: np.ndarray,
        hy: np.ndarray,
        eps: np.ndarray,
        dt: float,
        dx: float,
        dy: float,
    ) -> None:
        """Replace the unstretched Ez curl with the CPML stretched curl."""
        ez2 = np.asarray(ez, dtype=np.float64).reshape(self.nx, self.ny)
        hx2 = np.asarray(hx, dtype=np.float64).reshape(self.nx, self.ny)
        hy2 = np.asarray(hy, dtype=np.float64).reshape(self.nx, self.ny)
        eps2 = np.asarray(eps, dtype=np.float64).reshape(self.nx, self.ny)
        dhy_dx = _bwd(hy2, 0, dx)
        dhx_dy = _bwd(hx2, 1, dy)
        self.psi_ezx = self.bx[:, None] * self.psi_ezx + self.cx[:, None] * dhy_dx
        self.psi_ezy = self.by * self.psi_ezy + self.cy * dhx_dy
        stretch = ((1.0 / self.kappa_x[:, None] - 1.0) * dhy_dx + self.psi_ezx) - (
            (1.0 / self.kappa_y - 1.0) * dhx_dy + self.psi_ezy
        )
        ez2 += (dt / EPS0) * stretch / np.maximum(eps2, 1e-30)
        ez[...] = ez2.reshape(ez.shape)
