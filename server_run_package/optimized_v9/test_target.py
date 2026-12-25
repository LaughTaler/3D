"""Independent checks for V7 preprocessing."""
import unittest
import numpy as np
from target_reference import design, inverted


class TargetTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        self.f = np.array([[0, 1, 2]])

    def test_parallel(self):
        u = np.tile([0., 0., 1.], (3, 1))
        np.testing.assert_array_equal(design(self.x, self.f, u, 2., .22, 12.), u)

    def test_converging(self):
        u = np.array([[.6, 0., .8], [-.6, 0., .8], [0., 0., 1.]])
        original = u.copy()
        self.assertTrue(inverted(self.x, self.x + u, self.f).any())
        corrected = design(self.x, self.f, u, 1., .22, 12.)
        np.testing.assert_array_equal(u, original)
        np.testing.assert_allclose(np.linalg.norm(corrected, axis=1), 1.)
        for h in np.linspace(.01, 1., 20):
            self.assertFalse(inverted(self.x, self.x + h * corrected, self.f).any())


if __name__ == "__main__":
    unittest.main()
