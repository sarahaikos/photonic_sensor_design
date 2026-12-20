"""Boundary bias, design rules, bias sweeps, yield, and robust updates."""

from __future__ import annotations

import math
import unittest

import numpy as np

from bias_sweep import (
    compact_coupler_metrics,
    dilation_erosion_scenarios,
    fdfd_coupler_simulator,
    make_scenarios,
    run_bias_sweep,
    run_morphology_sweep,
)
from fabrication_penalty import DesignRules, fabrication_penalty, interface_curvature_penalty
from feature_detection import analyze_features, enclosed_voids, vertex_curvatures
from geometry_bias import (
    CouplerSection,
    DensityField,
    PolygonLoop,
    apply_boundary_offset,
    detect_invalid,
    dilate,
    erode,
    generate_variants,
    offset_density_vjp,
    signed_area,
    soft_offset_density,
)
from monte_carlo import (
    ProcessModel,
    SpecLimit,
    Variation,
    estimated_yield,
    manufacturing_samples,
    run_monte_carlo,
)
from robust_optimizer import (
    combine_objectives,
    optimize_robust,
    update_geometry,
    worst_case_performance,
)


def _bar(height: int, gap: int | None = None) -> DensityField:
    rho = np.zeros((height + (gap or 0) + height + 16, 48))
    rho[6 : 6 + height, 4:44] = 1.0
    if gap is not None:
        start = 6 + height + gap
        rho[start : start + height, 4:44] = 1.0
    return DensityField(rho, dx=1.0)


class GeometryBiasTest(unittest.TestCase):
    def test_positive_and_negative_offsets_keep_the_original(self):
        rho = np.zeros((21, 30))
        rho[8:13, 4:26] = 1.0
        geom = DensityField(rho, dx=1.0)
        before = geom.rho.copy()
        grown = apply_boundary_offset(geom, 2.0)
        shrunk = apply_boundary_offset(geom, -1.0)
        self.assertEqual(int(np.sum(grown.rho[:, 15])), 9)
        self.assertEqual(int(np.sum(grown.rho[10])), 26)
        self.assertEqual(int(np.sum(shrunk.rho[:, 15])), 3)
        self.assertEqual(int(np.sum(shrunk.rho[10])), 20)
        self.assertTrue(np.array_equal(geom.rho, before))
        self.assertIsNot(grown.rho, geom.rho)
        zero = apply_boundary_offset(geom, 0.0)
        self.assertTrue(np.array_equal(zero.rho, before))
        self.assertIsNot(zero.rho, geom.rho)
        rho[8, 4] = 0.0
        self.assertEqual(geom.rho[8, 4], 1.0)

    def test_variants_include_both_signs_and_flag_a_merge(self):
        geom = _bar(5, gap=4)
        variants = generate_variants(geom, [-1.0, 0.0, 3.0])
        self.assertEqual([item.offset for item in variants], [-1.0, 0.0, 3.0])
        self.assertFalse(variants[0].invalid)
        self.assertFalse(variants[1].invalid)
        self.assertTrue(variants[2].invalid)
        self.assertIn("components_lost", variants[2].reasons)
        self.assertTrue(np.array_equal(geom.rho, _bar(5, gap=4).rho))

    def test_filling_a_hole_is_invalid_and_the_ring_is_not(self):
        yy, xx = np.mgrid[0:32, 0:32]
        radius2 = (yy - 16) ** 2 + (xx - 16) ** 2
        ring = DensityField((radius2 <= 12**2) & (radius2 >= 5**2), dx=1.0)
        self.assertFalse(detect_invalid(ring).invalid)
        filled = apply_boundary_offset(ring, 6.0)
        check = detect_invalid(filled, reference=ring)
        self.assertTrue(check.invalid)
        self.assertIn("gaps_closed", check.reasons)
        self.assertFalse(detect_invalid(ring).invalid)

    def test_polygon_offset_grows_and_a_deep_inset_collapses(self):
        square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        original = PolygonLoop(square)
        grown = apply_boundary_offset(original, 0.1)
        shrunk = apply_boundary_offset(original, -0.05)
        self.assertGreater(signed_area(grown.vertices), 1.0)
        self.assertLess(signed_area(shrunk.vertices), 1.0)
        self.assertGreater(signed_area(shrunk.vertices), 0.0)
        self.assertTrue(np.array_equal(original.vertices, square))
        collapsed = apply_boundary_offset(original, -0.6)
        check = detect_invalid(collapsed, reference=original)
        self.assertTrue(check.invalid)
        self.assertIn("collapsed", check.reasons)

    def test_self_intersecting_polygon_is_invalid(self):
        bowtie = PolygonLoop([(0.0, 0.0), (1.0, 1.0), (0.0, 1.0), (1.0, 0.0)])
        check = detect_invalid(bowtie)
        self.assertTrue(check.invalid)
        self.assertIn("self_intersection", check.reasons)

    def test_coupler_offset_moves_width_and_gap_in_opposite_directions(self):
        section = CouplerSection(0.45, 0.20, length_um=4.0)
        grown = apply_boundary_offset(section, 0.02)
        shrunk = apply_boundary_offset(section, -0.02)
        self.assertAlmostEqual(grown.width_um, 0.49)
        self.assertAlmostEqual(grown.gap_um, 0.16)
        self.assertAlmostEqual(shrunk.width_um, 0.41)
        self.assertAlmostEqual(shrunk.gap_um, 0.24)
        self.assertEqual(section.width_um, 0.45)
        closed = apply_boundary_offset(section, 0.12)
        self.assertIn("non_positive_gap", detect_invalid(closed).reasons)

    def test_soft_offset_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(0)
        rho = rng.random((9, 8))
        beta = 6.0
        offset = 0.4
        upstream = rng.normal(size=rho.shape)

        def scalar(values):
            return float(np.sum(upstream * soft_offset_density(values, offset, beta)))

        grad = offset_density_vjp(rho, offset, beta, upstream)
        eps = 1e-6
        for i, j in ((0, 0), (4, 3), (8, 7)):
            up = rho.copy()
            down = rho.copy()
            up[i, j] += eps
            down[i, j] -= eps
            fd = (scalar(up) - scalar(down)) / (2.0 * eps)
            self.assertAlmostEqual(grad[i, j], fd, delta=max(1e-4, 2e-3 * abs(fd)))


class FeatureDetectionTest(unittest.TestCase):
    def test_linewidth_and_spacing_match_the_drawn_bars(self):
        for size in (3, 4, 5, 6):
            report = analyze_features(_bar(size, gap=size), min_linewidth=size + 1, min_spacing=size + 1)
            self.assertAlmostEqual(report.min_linewidth, size, delta=1e-6)
            self.assertAlmostEqual(report.min_spacing, size, delta=1e-6)
            self.assertTrue(report.narrow_bridges)
            self.assertTrue(report.narrow_gaps)
            self.assertLess(report.narrow_bridges[0].size, size + 1)
            clear = analyze_features(_bar(size, gap=size), min_linewidth=size - 0.5, min_spacing=size - 0.5)
            self.assertEqual(clear.narrow_bridges, ())
            self.assertEqual(clear.narrow_gaps, ())

    def test_a_single_bar_has_no_enclosed_gap_and_a_neck_is_a_bridge(self):
        report = analyze_features(_bar(5), min_linewidth=1.0, min_spacing=1.0)
        self.assertAlmostEqual(report.min_linewidth, 5.0, delta=1e-6)
        self.assertTrue(math.isinf(report.min_spacing))
        self.assertEqual(report.narrow_gaps, ())
        rho = np.zeros((24, 40))
        rho[4:16, 2:12] = 1.0
        rho[8:10, 12:28] = 1.0
        rho[4:16, 28:38] = 1.0
        neck = analyze_features(DensityField(rho, dx=1.0), min_linewidth=4.0, min_spacing=1.0)
        self.assertAlmostEqual(neck.min_linewidth, 2.0, delta=1e-6)
        self.assertEqual(neck.narrow_bridges[0].kind, "bridge")
        self.assertAlmostEqual(neck.narrow_bridges[0].size, 2.0, delta=1e-6)

    def test_straight_edge_is_flatter_than_a_tighter_disk(self):
        half = np.zeros((36, 48))
        half[:, :24] = 1.0
        edge = analyze_features(DensityField(half, dx=1.0))
        self.assertLess(edge.max_abs_curvature, 0.05)

        def disk(radius: int) -> DensityField:
            n = 2 * radius + 16
            yy, xx = np.mgrid[0:n, 0:n]
            center = n / 2.0
            solid = (yy - center) ** 2 + (xx - center) ** 2 <= radius**2
            return DensityField(solid, dx=1.0)

        small = analyze_features(disk(8))
        large = analyze_features(disk(18))
        self.assertGreater(small.mean_abs_curvature, large.mean_abs_curvature)
        self.assertGreater(small.max_abs_curvature, 0.0)

    def test_polygon_width_and_vertex_curvature(self):
        rectangle = PolygonLoop([(0.0, 0.0), (2.0, 0.0), (2.0, 0.4), (0.0, 0.4)])
        report = analyze_features(rectangle, min_linewidth=0.5, min_spacing=0.1)
        self.assertAlmostEqual(report.min_linewidth, 0.4, delta=0.06)
        self.assertTrue(math.isinf(report.min_spacing))
        self.assertTrue(report.narrow_bridges)
        square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        kappas, _samples = vertex_curvatures(square)
        self.assertTrue(np.allclose(kappas, math.pi / 2.0))
        wider = square * 2.0
        wider_k, _samples = vertex_curvatures(wider)
        self.assertLess(float(np.max(np.abs(wider_k))), float(np.max(np.abs(kappas))))
        with_midpoint = np.array(
            [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        )
        mid_k, _samples = vertex_curvatures(with_midpoint)
        self.assertAlmostEqual(mid_k[1], 0.0, delta=1e-9)


class FabricationPenaltyTest(unittest.TestCase):
    def test_a_narrow_bridge_costs_more_than_a_legal_bar(self):
        rules = DesignRules(min_linewidth=6.0, min_spacing=4.0)
        thin = fabrication_penalty(_bar(3, gap=8), rules)
        thick = fabrication_penalty(_bar(8, gap=8), rules)
        self.assertTrue(thin.differentiable)
        self.assertGreater(thin.hard_value, 0.0)
        self.assertEqual(thick.hard_value, 0.0)
        self.assertTrue(any(item.kind == "linewidth" for item in thin.violations))
        self.assertEqual(thick.violations, ())
        self.assertEqual(thin.gradient.shape, _bar(3, gap=8).rho.shape)

    def test_coupler_hinge_gradient_matches_finite_differences(self):
        section = CouplerSection(0.30, 0.10, length_um=4.0)
        rules = DesignRules(min_linewidth=0.40, min_spacing=0.16)
        penalty = fabrication_penalty(section, rules)
        self.assertGreater(penalty.value, 0.0)
        self.assertLess(penalty.gradient[0], 0.0)
        self.assertLess(penalty.gradient[1], 0.0)
        self.assertEqual(penalty.gradient[2], 0.0)
        eps = 1e-6
        for index, attr in enumerate(("width_um", "gap_um")):
            up = fabrication_penalty(CouplerSection(**{**section.__dict__, attr: getattr(section, attr) + eps}), rules)
            down = fabrication_penalty(CouplerSection(**{**section.__dict__, attr: getattr(section, attr) - eps}), rules)
            fd = (up.value - down.value) / (2.0 * eps)
            self.assertAlmostEqual(penalty.gradient[index], fd, places=5)

    def test_density_penalty_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(2)
        rho = 0.2 + 0.6 * rng.random((10, 10))
        rules = DesignRules(min_linewidth=0.3, min_spacing=0.3, min_radius=0.4)
        beta = 5.0
        penalty = fabrication_penalty(DensityField(rho, dx=0.1), rules, beta=beta)
        eps = 1e-6
        for i, j in ((1, 1), (4, 7), (9, 2)):
            up = rho.copy()
            down = rho.copy()
            up[i, j] += eps
            down[i, j] -= eps
            plus = fabrication_penalty(DensityField(up, dx=0.1), rules, beta=beta).value
            minus = fabrication_penalty(DensityField(down, dx=0.1), rules, beta=beta).value
            fd = (plus - minus) / (2.0 * eps)
            self.assertAlmostEqual(penalty.gradient[i, j], fd, delta=max(1e-4, 3e-3 * abs(fd)))

    def test_interface_curvature_gradient_matches_on_its_own(self):
        rng = np.random.default_rng(3)
        rho = 0.25 + 0.5 * rng.random((8, 8))
        value_grad = interface_curvature_penalty(rho, dx=0.2, kappa_max=1.0)
        _value, grad = value_grad
        eps = 1e-6
        up = rho.copy()
        down = rho.copy()
        up[3, 4] += eps
        down[3, 4] -= eps
        plus, _grad = interface_curvature_penalty(up, 0.2, 1.0)
        minus, _grad = interface_curvature_penalty(down, 0.2, 1.0)
        fd = (plus - minus) / (2.0 * eps)
        self.assertAlmostEqual(grad[3, 4], fd, delta=max(1e-5, 2e-3 * abs(fd)))

    def test_polygon_penalty_is_not_differentiable(self):
        square = PolygonLoop([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
        penalty = fabrication_penalty(square, DesignRules(0.2, 0.2, min_radius=1.0))
        self.assertFalse(penalty.differentiable)
        self.assertIsNone(penalty.gradient)
        self.assertGreater(penalty.hard_value, 0.0)
        loose = fabrication_penalty(square, DesignRules(0.2, 0.2, min_radius=0.01))
        self.assertEqual(loose.hard_value, 0.0)

    def test_a_small_enclosed_void_is_an_mfs_violation(self):
        rho = np.ones((20, 20))
        rho[8:11, 8:11] = 0.0
        field = DensityField(rho, dx=1.0)
        voids = enclosed_voids(field.rho >= 0.5, field.dx)
        self.assertEqual(len(voids), 1)
        self.assertAlmostEqual(voids[0].area, 9.0)
        report = analyze_features(field, min_enclosed_area=16.0)
        self.assertAlmostEqual(report.min_enclosed_area, 9.0)
        self.assertTrue(report.small_enclosed)
        tight = fabrication_penalty(field, DesignRules(0.0, 0.0, min_enclosed_area=16.0))
        loose = fabrication_penalty(field, DesignRules(0.0, 0.0, min_enclosed_area=4.0))
        self.assertGreater(tight.hard_value, 0.0)
        self.assertTrue(any(item.kind == "enclosed_area" for item in tight.violations))
        self.assertEqual(loose.hard_value, 0.0)
        open_bar = fabrication_penalty(_bar(5, gap=4), DesignRules(0.0, 0.0, min_enclosed_area=16.0))
        self.assertEqual(open_bar.hard_value, 0.0)

    def test_enclosed_area_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(4)
        rho = 0.2 + 0.6 * rng.random((10, 10))
        rules = DesignRules(min_linewidth=0.0, min_spacing=0.0, min_enclosed_area=0.3)
        beta = 5.0
        penalty = fabrication_penalty(DensityField(rho, dx=0.1), rules, beta=beta)
        eps = 1e-6
        up = rho.copy()
        down = rho.copy()
        up[4, 5] += eps
        down[4, 5] -= eps
        plus = fabrication_penalty(DensityField(up, dx=0.1), rules, beta=beta).value
        minus = fabrication_penalty(DensityField(down, dx=0.1), rules, beta=beta).value
        fd = (plus - minus) / (2.0 * eps)
        self.assertAlmostEqual(penalty.gradient[4, 5], fd, delta=max(1e-4, 3e-3 * abs(fd)))


class BiasSweepTest(unittest.TestCase):
    def test_positive_sidewall_bias_increases_kappa(self):
        section = CouplerSection(0.45, 0.20, length_um=2.0)
        scenarios = make_scenarios([-0.02, 0.0, 0.02], ["over-etch", "nominal", "under-etch"])
        sweep = run_bias_sweep(section, scenarios)
        kappas = sweep.column("kappa")
        self.assertGreater(kappas[2], kappas[1])
        self.assertGreater(kappas[1], kappas[0])
        self.assertEqual(sweep.worst("kappa").scenario.label, "under-etch")
        self.assertEqual(section.gap_um, 0.20)
        self.assertIn("n_eff", sweep.results[1].metrics)

    def test_a_closed_gap_is_not_simulated(self):
        section = CouplerSection(0.40, 0.05, length_um=2.0)
        calls = []

        def simulate(geometry):
            calls.append(geometry.gap_um)
            return {"kappa": 0.2}

        sweep = run_bias_sweep(section, make_scenarios([0.0, 0.04]), simulate)
        self.assertEqual(calls, [0.05])
        self.assertFalse(sweep.results[0].invalid)
        self.assertTrue(sweep.results[1].invalid)
        self.assertIsNone(sweep.column("kappa")[1])

    def test_dilation_and_erosion_are_independent_and_keep_the_original(self):
        rho = np.zeros((21, 30))
        rho[8:13, 4:26] = 1.0
        geom = DensityField(rho, dx=1.0)
        before = geom.rho.copy()
        grown = dilate(geom, 2.0)
        shrunk = erode(geom, 1.0)
        self.assertEqual(int(np.sum(grown.rho[:, 15])), 9)
        self.assertEqual(int(np.sum(shrunk.rho[:, 15])), 3)
        self.assertTrue(np.array_equal(geom.rho, before))
        self.assertTrue(np.array_equal(dilate(geom, 0.0).rho, before))
        self.assertTrue(np.array_equal(erode(geom, 0.0).rho, before))
        with self.assertRaises(ValueError):
            dilate(geom, -0.1)
        with self.assertRaises(ValueError):
            erode(geom, -0.1)

        section = CouplerSection(0.45, 0.20, length_um=2.0)
        dilated = dilate(section, 0.02)
        eroded = erode(section, 0.01)
        self.assertAlmostEqual(dilated.gap_um, 0.16)
        self.assertAlmostEqual(dilated.width_um, 0.49)
        self.assertAlmostEqual(eroded.gap_um, 0.22)
        self.assertAlmostEqual(eroded.width_um, 0.43)
        self.assertEqual(section.gap_um, 0.20)

    def test_morphology_sweep_uses_the_configured_radii(self):
        section = CouplerSection(0.45, 0.20, length_um=2.0)
        scenarios = dilation_erosion_scenarios([0.02], [0.01])
        self.assertEqual([item.operator for item in scenarios], ["nominal", "dilate", "erode"])
        self.assertEqual([item.radius for item in scenarios], [0.0, 0.02, 0.01])
        sweep = run_morphology_sweep(section, dilation_radii=[0.02], erosion_radii=[0.01])
        self.assertEqual(len(sweep.results), 3)
        nominal, dilated, eroded = (item.metrics["kappa"] for item in sweep.results)
        self.assertGreater(dilated, nominal)
        self.assertGreater(nominal, eroded)
        self.assertEqual(sweep.worst("kappa").scenario.operator, "dilate")
        self.assertEqual(section.gap_um, 0.20)
        only_erode = run_morphology_sweep(
            section,
            dilation_radii=[],
            erosion_radii=[0.01, 0.02],
            include_nominal=False,
        )
        self.assertEqual([item.scenario.operator for item in only_erode.results], ["erode", "erode"])
        self.assertLess(only_erode.results[0].metrics["gap_um"], only_erode.results[1].metrics["gap_um"])

    def test_fdfd_simulator_uses_the_supplied_solve(self):
        rho = np.zeros((12, 12))
        rho[4:8, 4:8] = 1.0
        geom = DensityField(rho, dx=1.0)

        def solve(field, *args, **kwargs):
            return (float(np.mean(field)), 1.0 - float(np.mean(field))), None, True

        xs = np.linspace(-1.0, 1.0, 12)
        simulate = fdfd_coupler_simulator(xs, xs, 1.0, 3.4, 1.4, 1550.0, 0.45, 0.2, solve=solve)
        metrics = simulate(geom)
        self.assertTrue(metrics["ok"])
        self.assertAlmostEqual(metrics["t_through"] + metrics["t_drop"], 1.0)

        def failed(*args, **kwargs):
            return None, None, False

        dead = fdfd_coupler_simulator(xs, xs, 1.0, 3.4, 1.4, 1550.0, 0.45, 0.2, solve=failed)
        self.assertFalse(dead(geom)["ok"])


class MonteCarloTest(unittest.TestCase):
    def test_distributions_and_perfect_correlation(self):
        model = ProcessModel(
            (
                Variation("a", "normal", loc=0.2, scale=1.0),
                Variation("b", "normal", loc=-0.4, scale=1.0),
            ),
            correlation=np.array([[1.0, 1.0], [1.0, 1.0]]),
            seed=5,
        )
        draws = manufacturing_samples(model, 1000)
        again = manufacturing_samples(model, 1000)
        self.assertTrue(np.allclose(draws, again))
        self.assertTrue(np.allclose(draws[:, 0] - 0.2, draws[:, 1] + 0.4))

        mixed = ProcessModel(
            (
                Variation("u", "uniform", low=-1.0, high=2.0),
                Variation("g", "lognormal", loc=0.0, scale=0.3),
                Variation("t", "truncnorm", loc=0.0, scale=1.0, low=-0.5, high=0.5),
            ),
            correlation=np.array([[1.0, 0.8, 0.0], [0.8, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            seed=6,
        )
        samples = manufacturing_samples(mixed, 4000)
        self.assertTrue(np.all(samples[:, 0] >= -1.0) and np.all(samples[:, 0] <= 2.0))
        self.assertTrue(np.all(samples[:, 1] > 0.0))
        self.assertTrue(np.all(samples[:, 2] >= -0.5) and np.all(samples[:, 2] <= 0.5))
        self.assertGreater(np.corrcoef(samples[:, 0], samples[:, 1])[0, 1], 0.5)

    def test_negative_correlation_of_width_and_gap(self):
        model = ProcessModel(
            (
                Variation("width", "normal", scale=1.0),
                Variation("gap", "normal", scale=1.0),
            ),
            correlation=np.array([[1.0, -0.85], [-0.85, 1.0]]),
            seed=7,
        )
        samples = manufacturing_samples(model, 12000)
        corr = np.corrcoef(samples[:, 0], samples[:, 1])[0, 1]
        self.assertAlmostEqual(corr, -0.85, delta=0.04)
        with self.assertRaises(ValueError):
            ProcessModel(
                (Variation("a", "normal"), Variation("b", "normal")),
                correlation=np.array([[1.0, 2.0], [2.0, 1.0]]),
            )

    def test_estimated_yield_counts_closed_gaps_as_failures(self):
        self.assertAlmostEqual(estimated_yield(np.array([True, False, True, True])), 0.75)
        section = CouplerSection(0.45, 0.20, length_um=4.0)
        quiet = ProcessModel((Variation("offset", "normal", scale=0.001),), seed=2)
        good = run_monte_carlo(
            section,
            quiet,
            80,
            compact_coupler_metrics,
            (SpecLimit("kappa", minimum=0.0, maximum=1.0),),
        )
        self.assertEqual(good.n_invalid, 0)
        self.assertEqual(good.yield_fraction, 1.0)
        wild = ProcessModel((Variation("offset", "normal", scale=0.08),), seed=3)
        rough = run_monte_carlo(
            section,
            wild,
            500,
            compact_coupler_metrics,
            (SpecLimit("kappa", minimum=0.0, maximum=1.0),),
        )
        self.assertGreater(rough.n_invalid, 0)
        self.assertLess(rough.yield_fraction, 1.0)
        self.assertAlmostEqual(rough.yield_fraction, rough.n_pass / rough.n)


class RobustOptimizerTest(unittest.TestCase):
    def test_worst_case_and_combined_objective(self):
        self.assertEqual(worst_case_performance([0.2, 0.5, 0.1]), 0.5)
        self.assertEqual(worst_case_performance([0.2, 0.5, 0.1], lower_is_better=False), 0.1)
        self.assertAlmostEqual(combine_objectives(0.5, 0.25, 2.0, 4.0), 2.0)

    def test_update_moves_against_the_gradient(self):
        section = CouplerSection(0.45, 0.20, length_um=4.0)
        moved = update_geometry(section, np.array([0.0, 1.0, 0.0]), 0.01)
        self.assertAlmostEqual(moved.gap_um, 0.19)
        self.assertAlmostEqual(moved.width_um, 0.45)
        rho = np.full((6, 6), 0.4)
        updated = update_geometry(DensityField(rho, dx=1.0), np.ones_like(rho), 0.1)
        self.assertTrue(np.all(updated.rho < rho))

    def test_coupler_optimization_opens_a_tight_gap(self):
        section = CouplerSection(0.45, 0.10, length_um=4.0)
        rules = DesignRules(min_linewidth=0.25, min_spacing=0.16)
        scenarios = make_scenarios([-0.01, 0.0, 0.01])

        def optical(geometry):
            kappa = compact_coupler_metrics(geometry)["kappa"]
            return (kappa - 0.01) ** 2

        result = optimize_robust(
            section,
            optical,
            rules,
            scenarios,
            steps=6,
            step_size=0.02,
        )
        self.assertGreater(result.geometry.gap_um, section.gap_um)
        scores = [row["objective"] for row in result.history]
        self.assertLess(min(scores), scores[0])
        self.assertEqual(section.gap_um, 0.10)
        self.assertGreater(result.evaluation.worst_case, 0.0)

        morphological = optimize_robust(
            section,
            optical,
            rules,
            make_scenarios([0.0]),
            steps=4,
            step_size=0.02,
            dilation_radii=[0.01],
            erosion_radii=[0.01],
        )
        self.assertGreater(morphological.geometry.gap_um, section.gap_um)
        morph_scores = [row["objective"] for row in morphological.history]
        self.assertLess(min(morph_scores), morph_scores[0])
        self.assertEqual(len(morphological.evaluation.optical_losses), 3)
        self.assertEqual(len(morphological.evaluation.fabrication_penalties), 3)
        self.assertGreaterEqual(
            morphological.evaluation.fabrication,
            max(morphological.evaluation.fabrication_penalties) - 1e-12,
        )

    def test_density_step_follows_the_optical_and_brush_gradients(self):
        rho = np.full((12, 12), 0.2)
        geom = DensityField(rho, dx=1.0)
        rules = DesignRules(min_linewidth=0.0, min_spacing=0.0)
        scenarios = make_scenarios([0.0])

        def optical_and_grad(geometry):
            mean = float(np.mean(geometry.rho))
            loss = (mean - 0.5) ** 2
            grad = np.full_like(geometry.rho, 2.0 * (mean - 0.5) / geometry.rho.size)
            return loss, grad

        result = optimize_robust(
            geom,
            lambda geometry: optical_and_grad(geometry)[0],
            rules,
            scenarios,
            optical_and_grad=optical_and_grad,
            steps=4,
            step_size=0.1,
        )
        self.assertGreater(float(np.mean(result.geometry.rho)), 0.2)
        self.assertTrue(np.allclose(geom.rho, 0.2))
        scores = [row["objective"] for row in result.history]
        self.assertLess(min(scores), scores[0])

        line = np.zeros((24, 24))
        line[10:14, 12] = 1.0
        thin = DensityField(line, dx=1.0)
        brush_rules = DesignRules(min_linewidth=5.0, min_spacing=0.0)
        before = fabrication_penalty(thin, brush_rules).value
        brushed = optimize_robust(
            thin,
            lambda geometry: 0.0,
            brush_rules,
            make_scenarios([0.0]),
            optical_and_grad=lambda geometry: (0.0, np.zeros_like(geometry.rho)),
            steps=4,
            step_size=0.08,
        )
        after = fabrication_penalty(brushed.geometry, brush_rules).value
        self.assertLess(after, before)

    def test_polygon_step_grows_area_toward_the_target(self):
        square = PolygonLoop([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
        rules = DesignRules(0.0, 0.0, 0.0)

        def optical(geometry):
            return (abs(signed_area(geometry.vertices)) - 1.5) ** 2

        result = optimize_robust(
            square,
            optical,
            rules,
            make_scenarios([0.0]),
            steps=5,
            step_size=0.04,
            fd_step=1e-5,
        )
        self.assertGreater(abs(signed_area(result.geometry.vertices)), 1.05)
        self.assertTrue(np.allclose(square.vertices, np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])))


if __name__ == "__main__":
    unittest.main()
