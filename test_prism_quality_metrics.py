import unittest

import numpy as np

from prism_quality import evaluate_prism_quality_chunk


class PrismQualityMetricsTests(unittest.TestCase):
    def setUp(self):
        h = np.sqrt(3) / 2
        self.base = np.array([[0, 0, 0], [1, 0, 0], [0.5, h, 0]], dtype=float)

    def evaluate(self, height):
        top = self.base + [0, 0, height]
        return evaluate_prism_quality_chunk(np.vstack([self.base, top]),
                                            [[0, 1, 2, 3, 4, 5]])

    def test_regular_prism(self):
        metrics = self.evaluate(1)
        self.assertAlmostEqual(metrics["scaled_jacobian"][0], 1)
        self.assertAlmostEqual(metrics["minimum_angle_deg"][0], 60)
        self.assertAlmostEqual(metrics["edge_aspect_ratio"][0], 1)
        self.assertAlmostEqual(metrics["boundary_layer_aspect_ratio"][0], 1)
        self.assertFalse(metrics["inverted"][0])

    def test_thin_layer_is_anisotropic_but_valid(self):
        metrics = self.evaluate(0.1)
        self.assertAlmostEqual(metrics["scaled_jacobian"][0], 1)
        self.assertAlmostEqual(metrics["edge_aspect_ratio"][0], 10)
        self.assertAlmostEqual(metrics["boundary_layer_aspect_ratio"][0], 10)
        self.assertFalse(metrics["inverted"][0])

    def test_reversed_growth_is_inverted(self):
        metrics = self.evaluate(-1)
        self.assertAlmostEqual(metrics["scaled_jacobian"][0], -1)
        self.assertTrue(metrics["inverted"][0])

    def test_edge_and_layer_aspect_ratios_have_distinct_meanings(self):
        base = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0]], dtype=float)
        points = np.vstack([base, base + [0, 0, 2]])
        metrics = evaluate_prism_quality_chunk(points, [[0, 1, 2, 3, 4, 5]])
        self.assertAlmostEqual(metrics["edge_aspect_ratio"][0], np.sqrt(5))
        self.assertAlmostEqual(metrics["boundary_layer_aspect_ratio"][0], np.sqrt(5) / 2)

    def test_zero_thickness_is_degenerate(self):
        metrics = self.evaluate(0)
        self.assertEqual(metrics["scaled_jacobian"][0], 0)
        self.assertTrue(np.isinf(metrics["edge_aspect_ratio"][0]))
        self.assertTrue(np.isinf(metrics["boundary_layer_aspect_ratio"][0]))
        self.assertFalse(metrics["inverted"][0])


if __name__ == "__main__":
    unittest.main()
