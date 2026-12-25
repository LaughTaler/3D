"""Scheme A changes labels only on columns modified by the V7 solve."""
import unittest
import numpy as np
from train_model_3d import supervision_targets


class SupervisionTests(unittest.TestCase):
    def test_partial(self):
        raw = np.eye(3)
        ref = raw[[1, 2, 0]]
        labels, changed = supervision_targets(raw, ref, np.array([0., 2., 0.]))
        np.testing.assert_array_equal(changed, [False, True, False])
        np.testing.assert_array_equal(labels, np.eye(3)[[0, 2, 2]])
        np.testing.assert_array_equal(raw, np.eye(3))
        np.testing.assert_array_equal(ref, np.eye(3)[[1, 2, 0]])

    def test_no_correction(self):
        raw = np.eye(3)
        labels, changed = supervision_targets(raw, -raw, np.zeros(3))
        self.assertFalse(changed.any())
        np.testing.assert_array_equal(labels, raw)
        self.assertFalse(np.shares_memory(labels, raw))
