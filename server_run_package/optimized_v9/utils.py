"""Unit HashGrid residual and geometry used by both optimized stages."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from vtkmodules.vtkFiltersCore import vtkImplicitPolyDataDistance
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkDoubleArray
import pyvista as pv
from config import General, PINN as PINNConfig


class SmoothHashPINN(nn.Module):
    """
    Fully vectorized SmoothHashPINN.
    Removes Python loops over levels and corners to maximize GPU utilization.
    """
    def __init__(self, bounds_min, bounds_max, config_pinn):
        super().__init__()
        # 将边界注册为 buffer，这样它们会自动跟随模型移动到 GPU
        self.register_buffer('bounds_min', torch.tensor(bounds_min).float())
        self.register_buffer('bounds_max', torch.tensor(bounds_max).float())
        
        self.num_levels = config_pinn.HASH_NUM_LEVELS
        self.base_res = config_pinn.HASH_BASE_RES
        self.max_res = config_pinn.HASH_MAX_RES
        self.log2_hashmap_size = config_pinn.HASH_LOG2_SIZE
        self.features_per_level = config_pinn.HASH_FEATURES
        self.hash_table_size = 2 ** self.log2_hashmap_size

        # 1. 预计算所有层级的分辨率
        b = np.exp((np.log(self.max_res) - np.log(self.base_res)) / (self.num_levels - 1))
        resolutions = [int(self.base_res * (b ** i)) for i in range(self.num_levels)]
        # 注册为 buffer 以便向量化计算
        self.register_buffer('resolutions', torch.tensor(resolutions, dtype=torch.float32))
        
        # 2. 初始化哈希表 (合并为一个大 Tensor 以便并行查找)
        # Shape: [Total_Entries, Features] -> [L * T, F]
        total_size = self.num_levels * self.hash_table_size
        self.embeddings = nn.Parameter(torch.nn.init.uniform_(
            torch.empty(total_size, self.features_per_level), -1e-4, 1e-4))
        
        # 预计算每一层的索引偏移量: [0, T, 2T, ..., (L-1)T]
        # Shape: [1, L, 1] 用于广播
        level_offsets = torch.arange(self.num_levels) * self.hash_table_size
        self.register_buffer('level_offsets', level_offsets.view(1, self.num_levels, 1).long())

        # 哈希质数
        self.register_buffer("corners", torch.tensor([
            [0,0,0], [0,0,1], [0,1,0], [0,1,1],
            [1,0,0], [1,0,1], [1,1,0], [1,1,1]
        ], dtype=torch.long), persistent=False)
        self.primes = [1, 2654435761, 805459861]

        # Tiny MLP
        input_dim = self.num_levels * self.features_per_level
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 64),
            #ablation2
            nn.SiLU(),
            #nn.ReLU(),
            #nn.Tanh(),
            #nn.GELU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            #nn.ReLU(),
            #nn.Tanh(),
            #nn.GELU(),
            nn.Linear(64, 3)
        )

    def forward(self, x):
        # x: [Batch, 3]
        
        # 1. 归一化坐标
        box_size = self.bounds_max - self.bounds_min
        x_norm = (x - self.bounds_min) / (box_size + 1e-8)
        x_norm = torch.clamp(x_norm, 0.0, 1.0)

        # 2. 向量化计算所有层级的网格坐标
        # x_norm: [N, 3] -> [N, 1, 3]
        # resolutions: [L] -> [1, L, 1]
        # scaled_x: [N, L, 3] (并行计算所有 16 层)
        scaled_x = x_norm.unsqueeze(1) * self.resolutions.view(1, -1, 1)
        
        # 网格索引与权重
        x0 = scaled_x.floor().long()
        w = scaled_x - x0.float()
        
        # Smootherstep (C2 连续)
        w_smooth = w * w * w * (w * (w * 6.0 - 15.0) + 10.0)

        # ablation1
        #w_smooth = w
        #w_smooth = w * w * (3.0 - 2.0 * w)

        # w2 = w * w
        # w3 = w2 * w
        # w4 = w2 * w2
        # w_smooth = w4 * (35.0 - 84.0 * w + 70.0 * w2 - 20.0 * w3)

        # 3. 构造 8 个角点 (向量化)
        # offsets: [8, 3] -> 000, 001, ... 111
        offsets = self.corners
        # corners_pos: [N, L, 1, 3] + [8, 3] -> [N, L, 8, 3]
        corners_pos = x0.unsqueeze(2) + offsets.view(1, 1, 8, 3)
        
        # 4. 空间哈希 (并行计算所有层、所有点、所有角)
        # (x*p1 ^ y*p2 ^ z*p3) % T
        h_idx = ( (corners_pos[..., 0] * self.primes[0]) ^ 
                  (corners_pos[..., 1] * self.primes[1]) ^ 
                  (corners_pos[..., 2] * self.primes[2]) ) % self.hash_table_size
        
        # 加上层级偏移，得到全局索引
        # h_idx: [N, L, 8]
        # level_offsets: [1, L, 1]
        global_idx = h_idx + self.level_offsets
        
        # 5. 查表 (一次性查找所有特征)
        # global_idx: [N, L, 8] -> feats: [N, L, 8, F]
        feats = F.embedding(global_idx, self.embeddings)
        
        # 6. 三线性插值 (向量化)
        # w_smooth: [N, L, 3] -> 扩展为 [N, L, 1, 3]
        w_exp = w_smooth.unsqueeze(2)
        # offsets: [1, 1, 8, 3]
        off_tensor = offsets.view(1, 1, 8, 3).float()
        
        # 计算 8 个角的权重乘积
        # 如果 offset 是 0，取 (1-w)，如果是 1，取 w
        weights_xyz = w_exp * off_tensor + (1.0 - w_exp) * (1.0 - off_tensor)
        # 沿 xyz 维度累乘: [N, L, 8, 3] -> [N, L, 8, 1]
        corner_weights = weights_xyz.prod(dim=-1, keepdim=True)
        
        # 加权求和: [N, L, 8, F] * [N, L, 8, 1] -> sum -> [N, L, F]
        interpolated = (feats * corner_weights).sum(dim=2)
        
        # 7. 拼接并通过 MLP
        # [N, L, F] -> [N, L*F]
        encoded = interpolated.view(interpolated.shape[0], -1)
        out = self.mlp(encoded)
        
        return F.normalize(out, dim=1, eps=1e-8)


class WallDistance:
    """Nearest triangle distance only. Never take a normal from another wall."""
    def __init__(self, mesh):
        triangles = np.column_stack((np.full(len(mesh.faces), 3), mesh.faces))
        self.surface = pv.PolyData(np.asarray(mesh.vertices), triangles)
        self.locator = vtkImplicitPolyDataDistance()
        self.locator.SetInput(self.surface)

    def __call__(self, xyz):
        points = numpy_to_vtk(np.ascontiguousarray(xyz, dtype=np.float64))
        output = vtkDoubleArray()
        output.SetNumberOfTuples(len(xyz))
        self.locator.EvaluateFunction(points, output)
        distances = np.abs(vtk_to_numpy(output))
        if not np.isfinite(distances).all():
            raise ValueError("Nonfinite distance to wall")
        return distances.astype(np.float32)


def calculate_f_d(distance):
    return -PINNConfig.F_D_FACTOR * torch.expm1(-PINNConfig.EXP_DECAY_RATE * distance)


def mixed_field(predicted, source_normals, weight):
    return PINNConfig.HYBRID * source_normals + weight * predicted


def smooth_loss(model, xyz, step, center=None):
    """Squared deviation from the mean of six neighbors, averaged over xyz components."""
    if center is None:
        center = model(xyz)
    neighbors = torch.zeros_like(center)
    for offset in torch.eye(3, device=xyz.device, dtype=xyz.dtype) * step:
        neighbors = neighbors + model(xyz + offset) + model(xyz - offset)
    return (center - neighbors / 6).square().mean()


@torch.no_grad()
def evaluate_pinn_field_3d(model, points, source_normals, distance):
    model.eval()
    xyz = torch.as_tensor(points, device=General.DEVICE, dtype=torch.float32)
    normals = torch.as_tensor(source_normals, device=General.DEVICE, dtype=torch.float32)
    d = torch.as_tensor(distance, device=General.DEVICE, dtype=torch.float32)[:, None]
    weight = calculate_f_d(d)
    predicted = model(xyz)
    field = mixed_field(predicted, normals, weight)
    net_norm = torch.linalg.vector_norm(predicted, dim=1)
    if not torch.isfinite(field).all() or (torch.linalg.vector_norm(field, dim=1) < 1e-8).any():
        raise ValueError("Undefined mixed direction (nonfinite or near-zero vector)")
    return field.cpu().numpy(), {
        "network_norm": net_norm.cpu().numpy(),
        "effective_ratio": (weight[:, 0] * net_norm / PINNConfig.HYBRID).cpu().numpy(),
    }
