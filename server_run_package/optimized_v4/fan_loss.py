"""Group supervision for a single shared HashGrid. No pretrained field is used."""
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from config import MeshGeneration as Mesh, Training as Train, General, Files
from utils import calculate_f_d, mixed_field
from fan_geometry import unit, dot, detect_fans


def projected_angles(path, axes):
    uv = (path @ axes.transpose(1, 2))
    return torch.atan2(uv[..., 1], uv[..., 0])


def signed_gaps(angle):
    d = angle[:, :-1] - angle[:, 1:]
    return torch.atan2(torch.sin(d), torch.cos(d))


def projected_progress(displacement, axes):
    """Section-plane length of the net displacement divided by design travel.

    Callers supply displacement already scaled by the total layer thickness.
    Measure this length before fan_loss discards it by normalizing bearings.
    """
    return torch.linalg.vector_norm(displacement @ axes.transpose(1, 2), dim=-1)


def progress_loss(displacement, axes, minimum):
    ratio = projected_progress(displacement, axes)
    return F.relu(minimum - ratio).square().mean()


def fan_loss(displacement, axes, boundaries):
    """Compare cumulative projected bearings and signed gaps, with fixed ends.

    Use vectors on the unit circle to avoid angle wrap and undefined atan2
    gradients. The individual bearings provide a signal even in a collapsed fan.
    """
    uv = F.normalize(displacement @ axes.transpose(1, 2), dim=-1, eps=1.e-4)
    fraction = torch.linspace(0, 1, uv.shape[1]+2, device=uv.device, dtype=uv.dtype)
    angles = torch.lerp(boundaries[:, :1], boundaries[:, 1:], fraction)
    target = torch.stack([angles.cos(), angles.sin()], dim=-1)
    chain = torch.cat([target[:, :1], uv, target[:, -1:]], dim=1)
    a, b = chain[:, :-1], chain[:, 1:]
    turns = torch.stack([(a*b).sum(-1), a[..., 1]*b[..., 0]-a[..., 0]*b[..., 1]], dim=-1)
    spacing = angles[:, :1] - angles[:, 1:2]
    expected = torch.stack([spacing.cos(), spacing.sin()], dim=-1)
    return .5 * ((turns-expected).square().sum(-1).mean()
                 + (uv-target[:, 1:-1]).square().sum(-1).mean())


class FanGroups:
    def __init__(self, mesh, normals, targets, wall_ids, locator):
        h = Mesh.FIRST_LAYER_THICKNESS * Mesh.GROWTH_RATE**np.arange(Mesh.NUM_LAYERS)
        strips, _ = detect_fans(mesh, targets, h.sum())
        self.enabled = bool(strips)
        if not self.enabled:
            print("No eligible convex strips. Fan loss disabled for this input.")
            return
        if Train.FAN_REFRESH < 1 or Train.FAN_BATCH_SECTIONS < 1:
            raise ValueError("Invalid fan sampling count or refresh period")
        rows = np.vstack(strips)
        wall = np.asarray(mesh.vertices)
        axis = unit(normals[rows[:, 1:-1]].mean(1))
        span = unit(np.cross(axis, wall[rows[:, 0]] - wall[rows[:, -1]]))
        axes = np.stack([axis, np.cross(span, axis)], axis=1)
        uv = targets[rows[:, [0,-1]]] @ np.swapaxes(axes, 1, 2)
        bounds = np.arctan2(uv[..., 1], uv[..., 0])
        width = bounds[:, 0] - bounds[:, 1]
        valid = (width > np.deg2rad(30)) & (width < np.deg2rad(160))
        self.rows, axes, bounds = rows[valid], axes[valid], bounds[valid]
        self.enabled = bool(len(self.rows))
        if not self.enabled:
            print("No valid projected fans. Fan loss disabled.")
            return
        self.wall = wall[self.rows]
        self.locator = locator
        self.h = h
        self.generator = torch.Generator(device=General.DEVICE).manual_seed(torch.initial_seed()+2)
        self.axes = self.tensor(axes)
        self.initial_bounds = self.tensor(bounds)
        self.normals = self.tensor(normals[self.rows])
        self.fractions = self.tensor(h/h.sum()).view(-1, 1, 1, 1)
        self.folder = Path(Files.MODEL_SAVE_HASH).parent
        np.savez(self.folder / "fan_groups.npz", rows=self.rows, axes=axes,
                 wall_ids=wall_ids[self.rows], input_bounds_rad=bounds)
        print(f"Fan groups: {len(self.rows)} sections, {self.rows.shape[1]} columns, "
              f"weight={Train.LAMBDA_FAN}, refresh={Train.FAN_REFRESH}, "
              f"progress_weight={Train.LAMBDA_PROGRESS}, minimum={Train.MIN_FAN_PROGRESS}")

    @staticmethod
    def tensor(x):
        return torch.as_tensor(x, device=General.DEVICE, dtype=torch.float32)

    @torch.no_grad()
    def refresh(self, model, step):
        """Trace the current model with true wall distances. No external trajectories."""
        points = self.wall.copy()
        pos, factors = [], []
        for k, h in enumerate(self.h):
            flat = points.reshape(-1,3)
            distance = self.locator(flat) if k else np.zeros(len(flat), np.float32)
            weight = calculate_f_d(self.tensor(distance)).view(*points.shape[:2],1)
            xyz = self.tensor(flat).reshape(points.shape)
            net = model(xyz.reshape(-1,3)).reshape(points.shape)
            field = mixed_field(net, self.normals, weight)
            direction = field / (field.norm(dim=-1, keepdim=True) + 1.e-9)
            pos.append(xyz[:, 1:-1])
            factors.append(weight[:, 1:-1])
            points += h * direction.cpu().numpy()
        self.xyz = torch.stack(pos)
        self.weight = torch.stack(factors)
        displacement = self.tensor(points-self.wall)
        angles = projected_angles(displacement, self.axes)
        progress = projected_progress(displacement[:, 1:-1] / float(self.h.sum()),
                                      self.axes).cpu().numpy()
        current = angles[:, [0, -1]]
        # Bound the end references by the input rim directions to prevent collapse.
        # The two ends get no direct gradients from this loss.
        limit = (self.initial_bounds[:, :1]-self.initial_bounds[:, 1:]) * .20
        self.bounds = self.initial_bounds + (current-self.initial_bounds).clamp(-limit,limit)
        delta = torch.rad2deg(signed_gaps(angles)).cpu().numpy()
        if not np.isfinite(delta).all() or not np.isfinite(progress).all():
            raise FloatingPointError("Invalid fan trajectory")
        cv = delta.std(1) / np.maximum(np.abs(delta.mean(1)), 1.e-6)
        summary = [step, len(delta), np.median(cv), np.percentile(cv,95),
                   delta.min(), delta.max(), int((delta<=0).sum()),
                   progress.size, progress.min(), np.percentile(progress, 5),
                   np.median(progress), int((progress < Train.MIN_FAN_PROGRESS).sum())]
        path = self.folder / "fan_check.csv"
        with path.open("w" if step==0 else "a", newline="") as stream:
            wr = csv.writer(stream)
            if step==0:
                wr.writerow(["step","sections","median_cv","p95_cv","min_deg","max_deg","nonpositive_gaps",
                             "interior_columns","min_progress","p05_progress","median_progress","below_min_progress"])
            wr.writerow(summary)
        print(f"Fan check {step}: median CV={summary[2]:.4f}, nonpositive gaps={summary[6]}, "
              f"progress below {Train.MIN_FAN_PROGRESS:g}={summary[-1]}/{progress.size}")
        if step == int(Train.EPOCHS * .8):
            np.savetxt(self.folder/"fan_angles_deg.csv", delta, delimiter=",", fmt="%.7f")
            np.savetxt(self.folder/"fan_progress.csv", progress, delimiter=",", fmt="%.8f")

    def loss(self, model):
        # Re-evaluate every sampled group with live weights. The cached sample
        # locations and distances are detached, not the current network outputs.
        idx = torch.randperm(len(self.rows), device=self.axes.device,
                            generator=self.generator)[:Train.FAN_BATCH_SECTIONS]
        xyz = self.xyz[:,idx]
        pred = model(xyz.reshape(-1,3)).reshape(xyz.shape)
        field = mixed_field(pred, self.normals[idx,1:-1], self.weight[:,idx])
        disp = (F.normalize(field, dim=-1)*self.fractions).sum(0)
        axes = self.axes[idx]
        return (fan_loss(disp, axes, self.bounds[idx]),
                progress_loss(disp, axes, Train.MIN_FAN_PROGRESS))
