"""Ring sensing metrics under fabricated sidewall offsets."""

from __future__ import annotations

import math
import unittest

import numpy as np

from fdtd.materials import C0
from geometry_bias import detect_invalid
from sensing_benchmark import (
    BIAS_UM,
    WAVELENGTH_NM,
    evaluate_offset,
    perturb_ring,
    ring_density,
    sensing_metrics,
    stability,
)


class SensingBenchmarkTest(unittest.TestCase):
    def test_twenty_nanometre_bias_changes_the_ring_and_keeps_the_hole(self):
        field = ring_density()
        eroded = perturb_ring(field, -BIAS_UM)
        dilated = perturb_ring(field, BIAS_UM)
        self.assertFalse(np.array_equal(eroded.rho, field.rho))
        self.assertFalse(np.array_equal(dilated.rho, field.rho))
        self.assertLess(float(np.mean(eroded.rho)), float(np.mean(field.rho)))
        self.assertGreater(float(np.mean(dilated.rho)), float(np.mean(field.rho)))
        self.assertFalse(detect_invalid(eroded, reference=field).invalid)
        self.assertFalse(detect_invalid(dilated, reference=field).invalid)
        self.assertTrue(np.array_equal(field.rho, ring_density().rho))
        ten_nm = perturb_ring(field, 0.010)
        self.assertFalse(np.array_equal(ten_nm.rho, field.rho))

    def test_nominal_sensitivity_is_positive_and_the_solvers_agree(self):
        field = ring_density()
        omega = 2.0 * math.pi * C0 / (WAVELENGTH_NM * 1e-9)
        metrics = sensing_metrics(field.rho, omega_target=omega, fdtd_steps=2000, fdtd_skip=500)
        self.assertGreater(metrics["sensitivity_fdfd_nm_per_riu"], 20.0)
        self.assertGreater(metrics["sensitivity_fdtd_nm_per_riu"], 20.0)
        self.assertGreater(metrics["wavelength_hot_fdfd_nm"], metrics["wavelength_fdfd_nm"])
        self.assertIsNotNone(metrics["fom_fdfd"])
        self.assertGreater(metrics["fom_fdfd"], 1.0)
        self.assertLess(metrics["rel_sensitivity"], 0.05)
        self.assertLess(metrics["rel_wavelength"], 1e-3)
        self.assertLess(metrics["fit_residual"], 1e-5)

    def test_process_corners_keep_a_finite_figure_of_merit(self):
        field = ring_density()
        omega = 2.0 * math.pi * C0 / (WAVELENGTH_NM * 1e-9)
        nominal = evaluate_offset(
            field, 0.0, label="nominal", omega_target=omega, mode=None, fdtd_steps=2000, fdtd_skip=500
        )
        eroded = evaluate_offset(
            field,
            -BIAS_UM,
            label="eroded",
            omega_target=nominal["omega"],
            mode=nominal["ez"],
            fdtd_steps=2000,
            fdtd_skip=500,
        )
        dilated = evaluate_offset(
            field,
            BIAS_UM,
            label="dilated",
            omega_target=nominal["omega"],
            mode=nominal["ez"],
            fdtd_steps=2000,
            fdtd_skip=500,
        )
        for row in (nominal, eroded, dilated):
            self.assertFalse(row["invalid"])
            self.assertTrue(np.isfinite(row["sensitivity_fdfd_nm_per_riu"]))
            self.assertTrue(np.isfinite(row["fom_fdfd"]))
            self.assertGreater(row["sensitivity_fdfd_nm_per_riu"], 0.0)
            self.assertLess(row["rel_sensitivity"], 0.08)
        self.assertGreater(eroded["overlap"], 0.9)
        self.assertGreater(dilated["overlap"], 0.9)
        spread = stability([nominal, eroded, dilated], nominal, "sensitivity_fdfd_nm_per_riu")
        self.assertEqual(spread["n"], 3)
        self.assertGreaterEqual(spread["max"], spread["min"])
        self.assertGreater(spread["worst_rel_from_nominal"], 0.0)


if __name__ == "__main__":
    unittest.main()
