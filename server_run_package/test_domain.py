"""Fast CPU tests for V2 sampling and loss. No input meshes or weights needed."""
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from train_model_3d import (Train, direction_loss, interpolated_distance,
                            sample_domain, validation_points)
from utils import mixed_field, smooth_loss


class DomainTests(unittest.TestCase):
    def test_dynamic_coverage_and_reproducibility(self):
        wall = torch.zeros((3, 3))
        end = torch.eye(3)
        limit = torch.tensor([0.1, 0.2, 1.0])
        with patch.object(Train, "DOMAIN_BATCH_SIZE", 256), patch.object(Train, "DOMAIN_NEAR_FRACTION", 0.5):
            generator = torch.Generator().manual_seed(42)
            xyz, ids, s = sample_domain(wall, end, limit, generator)
            other = sample_domain(wall, end, limit, generator)
            replay = sample_domain(wall, end, limit, torch.Generator().manual_seed(42))
        self.assertFalse(torch.equal(ids, other[1]))
        self.assertFalse(torch.equal(s, other[2]))
        torch.testing.assert_close(replay[0], xyz)
        torch.testing.assert_close(xyz, end[ids] * s[:, None])
        self.assertTrue((s[:128] <= limit[ids[:128]]).all())
        self.assertTrue((s[128:] > limit[ids[128:]]).any())
        self.assertTrue(((0 <= s) & (s <= 1)).all())

    def test_probe_is_repeatable_and_uses_exact_distance(self):
        wall = np.zeros((3, 3))
        end = np.eye(3)
        args = (wall, end, np.ones(3), lambda p: np.linalg.norm(p, axis=1))
        a, b = validation_points(*args), validation_points(*args)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
        np.testing.assert_allclose(a[2], a[3])

    def test_interpolation_at_edges_and_between_knots(self):
        table = torch.tensor([[0., .3, .2], [0., .1, .6]])
        ids = torch.tensor([0, 1, 0, 1, 0])
        s = torch.tensor([0., .25, .5, .75, 1.])
        actual = interpolated_distance(table, ids, s)
        torch.testing.assert_close(actual, torch.tensor([0., .05, .3, .35, .2]))

    def test_mixed_direction_and_feature_gradient(self):
        normal = torch.tensor([[1., 0., 0.]]).repeat(2, 1)
        prediction = torch.tensor([[0., 1., 0.]]).repeat(2, 1).requires_grad_()
        weight = torch.tensor([1., .1])
        self.assertEqual(direction_loss(mixed_field(prediction, normal, 0.), normal, weight).item(), 0.)
        loss = direction_loss(mixed_field(prediction, normal, .5), normal, weight)
        loss.backward()
        self.assertGreater(loss.item(), 0.)
        self.assertGreater(prediction.grad[0].norm().item(), 0.)
        torch.testing.assert_close(prediction.grad[1], .1 * prediction.grad[0])

    def test_shared_center_gradient(self):
        model = nn.Sequential(nn.Linear(3, 3), nn.Tanh())
        xyz = torch.rand(8, 3)
        a = smooth_loss(model, xyz, .2)
        b = smooth_loss(model, xyz, .2, center=model(xyz))
        torch.testing.assert_close(a, b)
        for x, y in zip(torch.autograd.grad(a, model.parameters()), torch.autograd.grad(b, model.parameters())):
            torch.testing.assert_close(x, y)


if __name__ == "__main__":
    unittest.main()
