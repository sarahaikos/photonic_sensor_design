"""DAG system graphs, parameter scaling, and the dual-level tuner."""

from __future__ import annotations

import unittest

import numpy as np

from inverse.graph import GraphError, PhotonicGraph, from_devices, graphs_from_devices, sensor_graph
from inverse.parameters import ParameterSpec, bind, system_specs
from inverse.pipeline import (
    Stack,
    SystemObjective,
    evaluate_realizations,
    forward,
    inner_tune,
    realize_sensor,
    run_inverse,
    run_ring_inverse,
)


class DagTest(unittest.TestCase):
    def test_all_pass_order_and_devices(self):
        graph = sensor_graph("all-pass")
        self.assertEqual(graph.topological_order(), ["src", "bus", "cpl", "ring", "det"])
        kinds = [device["type"] for device in graph.to_devices()]
        self.assertEqual(kinds, ["waveguide", "coupler", "ring", "detector"])
        self.assertEqual(graph.bus_coupler_id(), "cpl")
        self.assertNotIn("src", kinds)

    def test_add_drop_is_acyclic_and_has_two_couplers(self):
        graph = sensor_graph("add-drop", heater=True)
        order = graph.topological_order()
        self.assertEqual(order[0], "src")
        self.assertIn("cpl_drop", order)
        self.assertLess(order.index("ring"), order.index("cpl_drop"))
        self.assertLess(order.index("heater"), order.index("ring"))
        couplers = [device for device in graph.to_devices() if device["type"] == "coupler"]
        self.assertEqual(len(couplers), 2)
        self.assertEqual(graph.nodes["ring"].params["config"], "add-drop")

    def test_cycle_is_rejected_and_not_kept(self):
        graph = PhotonicGraph()
        graph.add("a", "waveguide", {"length_um": 10.0})
        graph.add("b", "waveguide", {"length_um": 10.0})
        graph.connect("a", "out", "b", "in")
        with self.assertRaises(GraphError):
            graph.connect("b", "out", "a", "in")
        self.assertEqual(len(graph.edges), 1)
        self.assertEqual(graph.topological_order(), ["a", "b"])

    def test_port_rules(self):
        graph = sensor_graph("all-pass")
        with self.assertRaises(GraphError):
            graph.connect("cpl", "through", "det", "in")
        with self.assertRaises(GraphError):
            graph.connect("bus", "out", "ring", "heat")
        with self.assertRaises(GraphError):
            graph.connect("det", "in", "bus", "in")

    def test_from_devices_round_trip_kinds(self):
        devices = [
            {"type": "waveguide", "length_um": 80.0},
            {"type": "coupler", "gap_nm": 180.0, "length_um": 10.0},
            {"type": "ring", "radius_um": 8.0, "config": "all-pass"},
            {
                "type": "detector",
                "responsivity_a_per_w": 0.8,
                "dark_current_na": 1.0,
                "bandwidth_mhz": 50.0,
                "load_ohm": 50.0,
            },
        ]
        graph = from_devices(devices)
        rebuilt = graph.to_devices()
        self.assertEqual([device["type"] for device in rebuilt], ["waveguide", "coupler", "ring", "detector"])
        self.assertEqual(rebuilt[1]["gap_nm"], 180.0)
        self.assertEqual(rebuilt[2]["radius_um"], 8.0)
        self.assertEqual(graph.bus_coupler_id(), "cpl")

    def test_from_devices_can_score_add_drop_on_an_all_pass_placement(self):
        devices = [
            {"type": "waveguide", "length_um": 80.0},
            {"type": "coupler", "gap_nm": 180.0, "length_um": 10.0},
            {"type": "ring", "radius_um": 8.0, "config": "all-pass"},
            {
                "type": "detector",
                "responsivity_a_per_w": 0.8,
                "dark_current_na": 1.0,
                "bandwidth_mhz": 50.0,
                "load_ohm": 50.0,
            },
        ]
        graph = from_devices(devices, config="add-drop")
        self.assertEqual(graph.nodes["ring"].params["config"], "add-drop")
        self.assertEqual(graph.nodes["ring"].params["radius_um"], 8.0)
        couplers = [node for node in graph.nodes.values() if node.kind == "coupler"]
        self.assertEqual(len(couplers), 2)
        self.assertEqual(couplers[0].params["gap_nm"], 180.0)
        self.assertEqual(couplers[1].params["gap_nm"], 180.0)
        waveguides = [node for node in graph.nodes.values() if node.kind == "waveguide"]
        self.assertEqual(len(waveguides), 2)
        self.assertEqual(waveguides[1].params["length_um"], 80.0)
        detectors = [node for node in graph.nodes.values() if node.kind == "detector"]
        self.assertEqual(len(detectors), 2)

    def test_all_pass_override_keeps_the_through_path_of_an_add_drop_placement(self):
        devices = [
            {"id": "bus", "type": "waveguide", "length_um": 90.0},
            {"id": "drop_bus", "type": "waveguide", "length_um": 70.0},
            {"id": "cpl", "type": "coupler", "gap_nm": 160.0, "length_um": 11.0},
            {"id": "cpl_drop", "type": "coupler", "gap_nm": 210.0, "length_um": 9.0},
            {"id": "ring", "type": "ring", "radius_um": 9.0, "config": "add-drop"},
            {"id": "det", "type": "detector", "responsivity_a_per_w": 0.9},
            {"id": "det_drop", "type": "detector", "responsivity_a_per_w": 0.7},
        ]
        graph = from_devices(devices, config="all-pass")
        self.assertEqual(graph.nodes["ring"].params["config"], "all-pass")
        self.assertEqual(
            [device["type"] for device in graph.to_devices()],
            ["waveguide", "coupler", "ring", "detector"],
        )
        self.assertEqual(graph.nodes["bus"].params["length_um"], 90.0)
        self.assertEqual(graph.nodes["cpl"].params["gap_nm"], 160.0)
        self.assertNotIn("cpl_drop", graph.nodes)
        self.assertNotIn("drop_bus", graph.nodes)

    def test_both_architectures_keep_the_placed_geometry(self):
        devices = [
            {"type": "waveguide", "length_um": 80.0},
            {"type": "coupler", "gap_nm": 180.0, "length_um": 10.0},
            {"type": "ring", "radius_um": 8.0, "config": "all-pass"},
            {"type": "detector", "responsivity_a_per_w": 0.8},
        ]
        graphs = graphs_from_devices(devices, "both")
        self.assertEqual([graph.name for graph in graphs], ["all-pass sensor", "add-drop sensor"])
        self.assertEqual(graphs[0].nodes["ring"].params["config"], "all-pass")
        self.assertEqual(graphs[1].nodes["ring"].params["config"], "add-drop")
        self.assertEqual(graphs[0].nodes["ring"].params["radius_um"], 8.0)
        self.assertEqual(graphs[1].nodes["ring"].params["radius_um"], 8.0)
        result = run_inverse(graphs=graphs, steps=1, step_size=0.01)
        self.assertEqual(len(result["candidates"]), 2)
        self.assertEqual(sum(1 for candidate in result["candidates"] if candidate["selected"]), 1)
        self.assertIn(result["selected"], {"all-pass sensor", "add-drop sensor"})
        selected = next(candidate for candidate in result["candidates"] if candidate["selected"])
        ring = next(device for device in selected["graph"]["devices"] if device["type"] == "ring")
        self.assertEqual(ring["config"], "all-pass" if result["selected"] == "all-pass sensor" else "add-drop")
        if result["selected"] == "add-drop sensor":
            kinds = [device["type"] for device in selected["graph"]["devices"]]
            self.assertEqual(kinds.count("coupler"), 2)
            self.assertEqual(kinds.count("waveguide"), 2)


class ParameterTest(unittest.TestCase):
    def test_linear_and_log_round_trip_at_bounds(self):
        linear = ParameterSpec("gap_nm", "device", 200.0, 50.0, 500.0, node_id="cpl", key="gap_nm")
        self.assertEqual(linear.to_scaled(50.0), 0.0)
        self.assertEqual(linear.to_scaled(500.0), 1.0)
        self.assertAlmostEqual(linear.from_scaled(0.0), 50.0)
        self.assertAlmostEqual(linear.from_scaled(1.0), 500.0)
        self.assertAlmostEqual(linear.from_scaled(linear.to_scaled(200.0)), 200.0)
        # Out-of-range values sit on the bound in scaled space.
        self.assertEqual(linear.to_scaled(10.0), 0.0)

        log_spec = ParameterSpec("q_target", "system", 10.0, 1.0, 100.0, scale="log", frozen=True)
        self.assertAlmostEqual(log_spec.to_scaled(10.0), 0.5)
        self.assertAlmostEqual(log_spec.from_scaled(0.5), 10.0)

    def test_free_set_and_locks(self):
        graph = sensor_graph("all-pass")
        graph.lock("ring", "radius_um")
        bound = bind(graph, system_specs(SystemObjective()), free={("cpl", "gap_nm"), ("ring", "radius_um")})
        free = {(spec.node_id, spec.key) for spec in bound.free_device}
        self.assertEqual(free, {("cpl", "gap_nm")})
        packed = bound.pack()
        self.assertEqual(packed.shape, (1,))
        self.assertGreater(len(bound.system), 0)
        self.assertTrue(all(spec.frozen and spec.level == "system" for spec in bound.system))

    def test_apply_writes_only_free_parameters(self):
        graph = sensor_graph("all-pass")
        bound = bind(graph, [], free={("cpl", "gap_nm")})
        tuned = bound.apply(graph, np.array([1.0]))
        self.assertAlmostEqual(tuned.nodes["cpl"].params["gap_nm"], 500.0)
        self.assertEqual(tuned.nodes["cpl"].params["length_um"], 12.0)
        self.assertEqual(graph.nodes["cpl"].params["gap_nm"], 200.0)


class PipelineTest(unittest.TestCase):
    def test_inner_tune_moves_kappa_toward_target(self):
        graph = sensor_graph("all-pass")
        objective = SystemObjective(kappa_weight=1.0, kappa_target=0.1)
        before = forward(graph, Stack())
        result = inner_tune(
            graph,
            objective=objective,
            steps=12,
            step_size=0.03,
            free={("cpl", "gap_nm"), ("cpl", "length_um")},
        )
        after = result["metrics"]["kappa"]
        self.assertLess(abs(after - 0.1), abs(before["kappa"] - 0.1))
        self.assertLess(result["loss"], result["initial_loss"])
        self.assertEqual(result["history"][-1], result["loss"])
        radius = next(row for row in result["parameters"]["device"] if row["key"] == "radius_um")
        self.assertTrue(radius["frozen"])
        self.assertEqual(radius["value"], radius["initial"])

    def test_gap_and_length_can_match_the_round_trip_loss(self):
        graph = sensor_graph("all-pass")
        graph.lock("ring", "radius_um")
        graph.nodes["cpl"].params["gap_nm"] = 174.0
        graph.nodes["cpl"].params["length_um"] = 4.0
        over = forward(graph, Stack())
        critical = over["kappa_critical"]
        self.assertAlmostEqual(critical, 1.0 - over["round_trip_amplitude"] ** 2, places=6)
        self.assertGreater(over["kappa"], 10.0 * critical)
        objective = SystemObjective(kappa_weight=1.0, kappa_target=critical)
        result = inner_tune(
            graph,
            objective=objective,
            steps=30,
            step_size=0.01,
            free={("cpl", "gap_nm"), ("cpl", "length_um")},
        )
        after = result["metrics"]
        self.assertLess(abs(after["kappa"] - critical) / critical, 0.25)
        self.assertGreater(after["extinction_db"], over["extinction_db"])
        self.assertGreater(after["gap_nm"], 150.0)
        self.assertTrue(result["fabrication_aware"])
        self.assertEqual(set(result["realizations"]), {"eroded", "nominal", "dilated"})
        self.assertGreater(result["realizations"]["dilated"]["kappa"], result["realizations"]["eroded"]["kappa"])

    def test_outer_level_rejects_the_locked_coupler(self):
        objective = SystemObjective(kappa_weight=1.0, kappa_target=0.1)
        locked = sensor_graph("all-pass")
        locked.name = "locked coupler"
        locked.nodes["cpl"].params["gap_nm"] = 450.0
        locked.lock("cpl", "gap_nm")
        locked.lock("cpl", "length_um")
        open_gap = sensor_graph("all-pass")
        open_gap.name = "open coupler"
        open_gap.nodes["cpl"].params["gap_nm"] = 450.0
        result = run_inverse(
            graphs=[locked, open_gap],
            objective=objective,
            steps=10,
            step_size=0.04,
            free={("cpl", "gap_nm"), ("cpl", "length_um")},
        )
        self.assertEqual(result["selected"], "open coupler")
        by_name = {candidate["graph"]["name"]: candidate for candidate in result["candidates"]}
        self.assertLess(by_name["open coupler"]["loss"], by_name["locked coupler"]["loss"])
        self.assertEqual(result["levels"]["outer"], "discrete DAG architecture")
        self.assertEqual(result["levels"]["inner"], "continuous device parameters")

    def test_both_architectures_return_two_candidates(self):
        result = run_inverse(config="both", steps=1, step_size=0.01)
        self.assertEqual(len(result["candidates"]), 2)
        self.assertEqual(sum(1 for candidate in result["candidates"] if candidate["selected"]), 1)
        self.assertIn(result["selected"], {"all-pass sensor", "add-drop sensor"})
        self.assertTrue(result["fabrication_aware"])
        self.assertEqual(set(result["realizations"]), {"eroded", "nominal", "dilated"})

    def test_realizations_widen_the_guide_and_close_the_gap_when_dilated(self):
        graph = sensor_graph("all-pass")
        stack = Stack()
        dilated, dilated_stack, invalid = realize_sensor(graph, stack, 0.02)
        eroded, eroded_stack, eroded_invalid = realize_sensor(graph, stack, -0.02)
        self.assertFalse(invalid)
        self.assertFalse(eroded_invalid)
        self.assertAlmostEqual(dilated.nodes["cpl"].params["gap_nm"], 160.0)
        self.assertAlmostEqual(eroded.nodes["cpl"].params["gap_nm"], 240.0)
        self.assertAlmostEqual(dilated_stack.width_nm, 490.0)
        self.assertAlmostEqual(eroded_stack.width_nm, 410.0)
        self.assertEqual(graph.nodes["cpl"].params["gap_nm"], 200.0)
        joint = evaluate_realizations(graph, stack, SystemObjective(kappa_target=0.1))
        self.assertEqual(set(joint["realizations"]), {"eroded", "nominal", "dilated"})
        self.assertGreaterEqual(joint["worst_case"], joint["realizations"]["nominal"]["optical"])
        self.assertGreaterEqual(joint["objective"], joint["worst_case"])
        self.assertAlmostEqual(
            joint["objective"],
            joint["worst_case"] + 0.25 * joint["fabrication"],
        )

    def test_a_gap_below_the_foundry_spacing_raises_the_mfs_penalty(self):
        graph = sensor_graph("all-pass")
        graph.nodes["cpl"].params["gap_nm"] = 80.0
        tight = evaluate_realizations(graph, Stack(), SystemObjective(kappa_target=0.1))
        graph.nodes["cpl"].params["gap_nm"] = 250.0
        legal = evaluate_realizations(graph, Stack(), SystemObjective(kappa_target=0.1))
        self.assertGreater(tight["fabrication"], legal["fabrication"])
        self.assertGreater(tight["realizations"]["nominal"]["fabrication"], 0.0)

    def test_sidewall_bias_changes_the_ring_hole_and_the_guide_width(self):
        graph = sensor_graph("all-pass")
        stack = Stack()
        dilated, dilated_stack, invalid = realize_sensor(graph, stack, 0.02)
        eroded, eroded_stack, eroded_invalid = realize_sensor(graph, stack, -0.02)
        self.assertFalse(invalid)
        self.assertFalse(eroded_invalid)
        self.assertAlmostEqual(dilated.nodes["ring"].params["radius_um"], 10.0)
        self.assertAlmostEqual(eroded.nodes["ring"].params["radius_um"], 10.0)
        joint = evaluate_realizations(graph, stack, SystemObjective(fom_weight=1.0, kappa_weight=0.0))
        nom = joint["realizations"]["nominal"]
        dil = joint["realizations"]["dilated"]
        ero = joint["realizations"]["eroded"]
        self.assertAlmostEqual(nom["inner_radius_um"], 10.0 - 0.5 * 0.45)
        self.assertLess(dil["inner_radius_um"], nom["inner_radius_um"])
        self.assertGreater(ero["inner_radius_um"], nom["inner_radius_um"])
        self.assertIsNotNone(nom["metrics"]["fom"])
        self.assertGreater(nom["metrics"]["fom"], 1.0)
        self.assertNotAlmostEqual(dil["metrics"]["fom"], nom["metrics"]["fom"])
        closed, _stack, closed_invalid = realize_sensor(graph, Stack(width_nm=450.0), 10.0)
        self.assertTrue(closed_invalid)
        self.assertEqual(closed.nodes["ring"].params["radius_um"], 10.0)

    def test_a_tighter_ring_bend_raises_the_curvature_penalty(self):
        wide = sensor_graph("all-pass")
        tight = sensor_graph("all-pass")
        tight.nodes["ring"].params["radius_um"] = 0.6
        objective = SystemObjective(kappa_weight=0.0, fom_weight=1.0)
        loose = evaluate_realizations(wide, Stack(), objective)
        bent = evaluate_realizations(tight, Stack(), objective)
        self.assertGreater(bent["fabrication"], loose["fabrication"])

    def test_ring_inverse_loop_scores_corners_and_moves_the_radius(self):
        graph = sensor_graph("all-pass")
        graph.nodes["ring"].params["radius_um"] = 6.0
        objective = SystemObjective(
            kappa_weight=2000.0,
            kappa_target=0.003,
            match_critical=True,
            fom_weight=1.0,
            extinction_weight=50.0,
            extinction_target_db=10.0,
        )
        start = evaluate_realizations(graph, Stack(), objective)
        result = run_ring_inverse(
            graphs=[graph],
            objective=objective,
            steps=16,
            step_size=0.015,
        )
        radius = next(row for row in result["parameters"]["device"] if row["key"] == "radius_um")
        self.assertEqual(result["loop"], "ring")
        self.assertTrue(result["fabrication_aware"])
        self.assertEqual(set(result["realizations"]), {"eroded", "nominal", "dilated"})
        self.assertFalse(radius["frozen"])
        self.assertNotAlmostEqual(radius["value"], radius["initial"])
        self.assertLess(result["loss"], result["initial_loss"])
        self.assertLess(result["loss"], start["objective"])
        self.assertGreater(result["metrics"]["fom"], 1.0)
        self.assertGreater(result["realizations"]["nominal"]["fom"], 1.0)
        self.assertGreater(result["metrics"]["extinction_db"], 3.0)
        critical = result["metrics"]["kappa_critical"]
        self.assertLess(abs(result["metrics"]["kappa"] - critical) / critical, 0.75)
        self.assertIsNotNone(result["realizations"]["eroded"]["inner_radius_um"])
        self.assertLess(
            result["realizations"]["dilated"]["inner_radius_um"],
            result["realizations"]["eroded"]["inner_radius_um"],
        )

    def test_inverse_reports_layout_and_design_rule_yield(self):
        result = run_inverse(steps=1, step_size=0.01)
        self.assertIn("layout", result)
        self.assertEqual(set(result["layout"]["corners"]), {"eroded", "nominal", "dilated"})
        self.assertGreater(
            result["layout"]["corners"]["dilated"]["width_nm"],
            result["layout"]["corners"]["eroded"]["width_nm"],
        )
        self.assertLess(
            result["layout"]["corners"]["dilated"]["gap_nm"],
            result["layout"]["corners"]["eroded"]["gap_nm"],
        )
        report = result["yield"]
        self.assertGreaterEqual(report["yield_fraction"], 0.0)
        self.assertLessEqual(report["yield_fraction"], 1.0)
        self.assertEqual(report["n_pass"] + (report["n"] - report["n_pass"]), report["n"])
        self.assertEqual(report["corner_n"], 3)
        self.assertEqual(len(report["corners"]), 3)
        self.assertAlmostEqual(report["yield_fraction"], report["n_pass"] / report["n"])

        tight = sensor_graph("all-pass")
        tight.nodes["cpl"].params["gap_nm"] = 80.0
        failed = run_inverse(graphs=[tight], steps=1, step_size=0.01)
        self.assertLess(failed["yield"]["yield_fraction"], result["yield"]["yield_fraction"])
        self.assertLess(failed["yield"]["corner_pass"], 3)


if __name__ == "__main__":
    unittest.main()
