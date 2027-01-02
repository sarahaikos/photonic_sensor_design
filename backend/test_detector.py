"""Photodetector readout, including a dark port."""

from __future__ import annotations

import unittest

from circuit import analyze_circuit
from detector import analyze_detector


_DETECTOR = {
    "wavelength_nm": 1550.0,
    "responsivity_a_per_w": 0.9,
    "dark_current_na": 5.0,
    "bandwidth_mhz": 100.0,
    "load_ohm": 50.0,
}


class DetectorTest(unittest.TestCase):
    def test_zero_optical_power_has_zero_photocurrent(self):
        dark = analyze_detector(optical_power_uw=0.0, **_DETECTOR)
        lit = analyze_detector(optical_power_uw=1.0, **_DETECTOR)
        self.assertEqual(dark["photocurrent_ua"], 0.0)
        self.assertEqual(dark["snr"], 0.0)
        self.assertGreater(dark["noise_current_na"], 0.0)
        self.assertIsNotNone(dark["nep_pw_per_sqrt_hz"])
        self.assertGreater(dark["nep_pw_per_sqrt_hz"], 0.0)
        self.assertGreater(lit["photocurrent_ua"], 0.0)
        self.assertGreater(lit["noise_current_na"], dark["noise_current_na"])

    def test_circuit_photocurrent_matches_the_reported_port_power(self):
        result = analyze_circuit(
            width_nm=450.0,
            height_nm=220.0,
            wavelength_nm=1550.0,
            n_clad=1.33,
            polarization="TE",
            devices=[
                {"type": "waveguide", "length_um": 100.0},
                {"type": "coupler", "gap_nm": 200.0, "length_um": 12.0},
                {"type": "ring", "radius_um": 10.0, "config": "all-pass"},
                {
                    "type": "detector",
                    "responsivity_a_per_w": 0.9,
                    "dark_current_na": 5.0,
                    "bandwidth_mhz": 100.0,
                    "load_ohm": 50.0,
                },
            ],
            input_power_uw=10.0,
        )
        det = result["detectors"][0]
        expected_ua = det["responsivity_used"] * det["optical_power_uw"]
        self.assertAlmostEqual(det["photocurrent_ua"], expected_ua, places=9)
        self.assertGreater(det["noise_current_na"], 0.0)
        self.assertIsNotNone(det["nep_pw_per_sqrt_hz"])
