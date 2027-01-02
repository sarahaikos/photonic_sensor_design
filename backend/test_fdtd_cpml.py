"""Convolutional CPML on the shared Yee stepper, and the live coupler run."""

from __future__ import annotations

import unittest

import numpy as np

from fdtd.boundaries import CPML, cpml_profile
from fdtd.engine import run_yee
from fdtd.mesh import YeeGrid
from fdtd.setup import describe_fdtd
from fdtd.yee import YeeFdtd


class CpmlProfileTest(unittest.TestCase):
    def test_profile_keeps_kappa_and_convolution_weights(self):
        sigma, kappa, b, c, _, _ = cpml_profile(8, 50e-9, 4e-17, 1.5)
        self.assertEqual(sigma.shape, (8,))
        self.assertTrue(np.all(kappa >= 1.0))
        self.assertGreater(kappa[-1], kappa[0])
        self.assertTrue(np.all((b > 0.0) & (b <= 1.0)))
        self.assertTrue(np.all(c <= 0.0))

    def test_pml_slabs_use_the_outer_edge_as_the_strongest_cell(self):
        cpml = CPML(40, 48, 8, 50e-9, 50e-9, 4e-17, 1.5)
        self.assertGreater(cpml.kappa_x[0], cpml.kappa_x[7])
        self.assertGreater(cpml.kappa_x[-1], cpml.kappa_x[-8])
        np.testing.assert_allclose(cpml.kappa_x[8:-8], 1.0)
        np.testing.assert_allclose(cpml.cx[8:-8], 0.0)


class CpmlStepperTest(unittest.TestCase):
    def test_quiet_pml_leaves_the_interior_on_the_unstretched_step(self):
        nx, ny, npml = 36, 40, 6
        dx = 50e-9
        pec = YeeFdtd(np.ones((nx, ny)), dx, bc="pec", cfl=0.49)
        cpml = YeeFdtd(np.ones((nx, ny)), dx, bc="pec", cfl=0.49)
        cpml.attach_cpml(npml, 1.0)
        ez = np.zeros((nx, ny))
        ez[nx // 2, ny // 2] = 1.0
        pec.set_electric(ez=ez)
        cpml.set_electric(ez=ez)
        pec.step()
        cpml.step()
        sl = (slice(npml + 2, nx - npml - 2), slice(npml + 2, ny - npml - 2), 0)
        np.testing.assert_allclose(cpml.Ez[sl], pec.Ez[sl], atol=1e-12)
        np.testing.assert_allclose(cpml.Hx[sl], pec.Hx[sl], atol=1e-12)
        np.testing.assert_allclose(cpml.Hy[sl], pec.Hy[sl], atol=1e-12)

    def test_cpml_absorbs_a_pulse_that_pec_reflects(self):
        nx, ny, npml = 40, 48, 8
        dx = 50e-9
        pec = YeeFdtd(np.ones((nx, ny)), dx, bc="pec", cfl=0.49)
        absorbing = YeeFdtd(np.ones((nx, ny)), dx, bc="pec", cfl=0.49)
        absorbing.attach_cpml(npml, 1.0)
        jz = np.zeros(pec.shape)
        for n in range(80):
            pulse = np.exp(-((n - 18) / 6.0) ** 2) * np.sin(0.35 * n)
            jz[nx // 2, ny // 2, 0] = pulse
            pec.step(jz=jz)
            absorbing.step(jz=jz)
        pec.run(220)
        absorbing.run(220)
        self.assertTrue(np.isfinite(absorbing.pack_e()).all())
        self.assertLess(absorbing.field_energy(), 0.25 * pec.field_energy())
        self.assertGreater(pec.field_energy(), 0.0)


class CouplerRunTest(unittest.TestCase):
    def test_describe_reports_convolutional_cpml(self):
        report = describe_fdtd(450.0, 220.0, 1550.0, 1.33, "TE", [], run_mode=False)
        self.assertEqual(report["boundaries"]["absorbing"], "CPML")
        self.assertIn("Convolutional CPML", report["boundaries"]["note"])
        self.assertNotIn("not in the update yet", report["boundaries"]["note"])

    def test_live_coupler_run_uses_the_shared_stepper(self):
        nx, ny = 32, 72
        x = np.linspace(-0.8, 0.8, nx)
        y = np.linspace(0.0, 3.6, ny)
        eps = np.full((nx, ny), 1.33**2)
        eps[np.abs(x + 0.225) <= 0.25] = 2.4**2
        eps[np.abs(x - 0.425) <= 0.25] = 2.4**2
        grid = YeeGrid(
            x=x,
            y=y,
            dx=50e-9,
            dy=50e-9,
            eps_r=eps,
            npml=6,
            n_max=2.4,
            conformal=False,
        )
        result = run_yee(
            grid,
            1550.0,
            src_y=float(y[10]),
            mon_y=float(y[-12]),
            through_x=-0.225,
            drop_x=0.425,
            wg_width_um=0.45,
            steps=900,
        )
        self.assertEqual(result["engine"], "yee-2d-ez")
        self.assertEqual(result["absorbing"], "CPML")
        self.assertTrue(np.isfinite(result["t_through"]))
        self.assertTrue(np.isfinite(result["t_drop"]))
        self.assertGreater(result["poynting_through"], 0.0)
        self.assertAlmostEqual(result["t_through"] + result["t_drop"], 1.0, places=6)
        self.assertGreaterEqual(result["t_through"], 0.0)
        self.assertGreaterEqual(result["t_drop"], 0.0)
        self.assertLessEqual(result["t_through"], 1.0)
        self.assertLessEqual(result["t_drop"], 1.0)
        self.assertIsNotNone(result["field"])
        self.assertEqual(len(result["field"]["intensity"]), nx)
        self.assertEqual(len(result["field"]["intensity"][0]), ny)


if __name__ == "__main__":
    unittest.main()
