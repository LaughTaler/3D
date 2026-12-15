"""CPU tests for the joint objective. No previous runs or weights required."""
import unittest
from unittest.mock import patch
import torch
import numpy as np
from config import Training as Train
from fan_loss import fan_loss, signed_gaps, FanGroups, progress_loss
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

    def test_project_before_measuring_length(self):
        # Both paths have unit 3D length, only the second projects fully.
        d = torch.tensor([[[.6, 0., .8], [1., 0., 0.]]], requires_grad=True)
        loss = progress_loss(d, self.basis, .9)
        self.assertAlmostEqual(loss.item(), .3**2 / 2)
        loss.backward()
        torch.testing.assert_close(d.grad, torch.tensor([[[-.3, 0., 0.], [0., 0., 0.]]]))

    def test_threshold_and_zero_displacement(self):
        d = torch.tensor([[[.9, 0., 0.], [0., 1., 0.], [0., 0., 0.]]], requires_grad=True)
        loss = progress_loss(d, self.basis, .9)
        self.assertAlmostEqual(loss.item(), .9**2 / 3)
        loss.backward()
        self.assertTrue(d.grad.isfinite().all())
        self.assertTrue((d.grad[:, :2] == 0).all())

    def test_correct_angles_do_not_hide_short_paths(self):
        a = torch.linspace(.6, -.6, 9)[1:-1]
        d = torch.stack([a.cos(), a.sin(), torch.zeros_like(a)], 1)[None]
        d[:, 3] *= .4
        self.assertLess(fan_loss(d, self.basis, self.ends).item(), 1e-12)
        self.assertAlmostEqual(progress_loss(d, self.basis, .9).item(), .5**2/7)

    def test_joint_losses_share_one_forward_and_use_thickness_weights(self):
        group = object.__new__(FanGroups)
        group.axes, group.bounds = self.basis, self.ends
        group.generator = torch.Generator().manual_seed(8)
        group.rows = np.arange(9)[None]
        group.xyz = torch.zeros(2, 1, 7, 3)
        group.normals = torch.tensor([1., 0., 0.]).repeat(1,9,1)
        group.weight = torch.ones(2,1,7,1)
        group.fractions = torch.tensor([.25, .75]).view(2,1,1,1)
        pred = torch.tensor([[1., 0., 0.], [-1., 0., 0.]]).repeat_interleave(7, dim=0)
        model = unittest.mock.Mock(return_value=pred)
        _, progress = group.loss(model)
        model.assert_called_once()
        self.assertAlmostEqual(progress.item(), (Train.MIN_FAN_PROGRESS-.5)**2)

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
        with patch.object(Train, 'MIN_FAN_PROGRESS', 1.0):
            fan, progress = group.loss(model)
        for term in (fan, progress):
            grads = torch.autograd.grad(term, (model.embeddings, model.mlp[-1].weight),
                                        retain_graph=True)
            for grad in grads:
                self.assertTrue(grad.isfinite().all())
                self.assertGreater(grad.abs().sum(), 0.)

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
