"""CPU tests for the joint objective. No previous runs or weights required."""
import unittest
from unittest.mock import patch
import torch
import numpy as np
from config import Training as Train
from fan_loss import fan_loss, signed_gaps, FanGroups
from train_model_3d import near_limit, sample_domain
from utils import SmoothHashPINN
from config import PINN

class Tests(unittest.TestCase):
    def setUp(self):
        self.basis = torch.eye(3)[None, :2]
        self.ends = torch.tensor([[.6, -.6]])

    def test_even_spacing_has_zero_loss(self):
        a = torch.linspace(.6, -.6, 9)[1:-1]
        d = torch.stack([a.cos(), a.sin(), torch.zeros_like(a)], 1)
        self.assertLess(fan_loss(d[None], self.basis, self.ends).item(), 1e-12)
        self.assertGreater(fan_loss(d.flip(0)[None], self.basis, self.ends).item(), .1)
        self.assertTrue((signed_gaps(a.flip(0)[None]) < 0).all())

    def test_collapsed_columns_receive_opposite_gradients(self):
        p = torch.tensor([1., 0., 0.]).repeat(1,7,1).requires_grad_()
        loss = fan_loss(p, self.basis, self.ends)
        loss.backward()
        self.assertTrue(p.grad.isfinite().all())
        self.assertLess(p.grad[0,0,1],0.)
        self.assertGreater(p.grad[0,-1,1],0.)

    def test_direction_gradient_reaches_same_hashgrid(self):
        torch.manual_seed(4)
        with patch.object(PINN, 'HASH_LOG2_SIZE', 7):
            model = SmoothHashPINN(np.zeros(3), np.ones(3), PINN)
        group = object.__new__(FanGroups)
        group.axes, group.bounds = self.basis, self.ends
        group.generator = torch.Generator().manual_seed(8)
        group.rows = np.arange(9)[None]
        group.xyz = torch.rand(4, 1, 7, 3)
        group.normals = torch.tensor([1., 0., 0.]).repeat(1,9,1)
        group.weight = torch.rand(4,1,7,1)*.5
        group.fractions = torch.ones(4,1,1,1)*.25
        group.loss(model).backward()
        for param in (model.embeddings, model.mlp[-1].weight):
            self.assertTrue(param.grad.isfinite().all())
            self.assertGreater(param.grad.abs().sum(), 0.)

    def test_sample_stays_inside_guide(self):
        w = np.zeros((3,3))
        e = np.eye(3)
        limit = torch.tensor(near_limit(w,e), dtype=torch.float32)
        _, ids, s = sample_domain(torch.Tensor(w), torch.Tensor(e), limit, torch.Generator())
        count = int(Train.DOMAIN_BATCH_SIZE * Train.DOMAIN_NEAR_FRACTION)
        self.assertTrue(((0 <= s) & (s <= 1)).all())
        self.assertTrue((s[:count] <= limit[ids[:count]]).all())

if __name__ == "__main__":
    unittest.main()
