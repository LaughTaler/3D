# utils.py
import torch
import numpy as np
import trimesh
import torch.nn as nn
from scipy.spatial import KDTree
from scipy.interpolate import Rbf
import time
import torch.nn.functional as F
from config import PINN as PINNConfig
from config import General
import matplotlib.pyplot as plt
# ==============================================================================
#  (新) 带有傅里叶特征映射的PINN模型
# ==============================================================================
class PINN(nn.Module):
    """
    PINN model with Fourier Feature Mapping for the input.
    This helps the network to learn high-frequency functions, which is crucial for
    complex geometries and solutions.
    """
    def __init__(self, layer_sizes, input_dims, mapping_size=256, scale=10.0, epsilon=1e-8):
        """
        Args:
            layer_sizes (list): List of MLP layer sizes, e.g., [input_mapping_size, 64, 64, 3].
                                The first element MUST be the mapping_size.
            input_dims (int): Dimensionality of the raw input (e.g., 4 for x, y, z, d).
            mapping_size (int): The number of Fourier features to generate. Must be an even number.
            scale (float): Standard deviation of the random Gaussian matrix for Fourier features.
                           This is a crucial hyperparameter to tune.
            epsilon (float): Small constant for normalization.
        """
        super(PINN, self).__init__()
        
        if mapping_size % 2 != 0:
            raise ValueError("mapping_size must be an even number.")

        self.activation = nn.SiLU()
        self.epsilon = epsilon
        
        # 1. 傅里叶特征映射矩阵 B
        # B is not a trainable parameter, so we register it as a buffer.
        B = torch.randn((input_dims, mapping_size // 2)) * scale
        self.register_buffer('B', B)
        
        self.input_dims = input_dims
        self.mapping_size = mapping_size

        # 2. 创建MLP层
        # The actual input to the MLP is the mapped features, not the raw coordinates.
        mlp_layer_sizes = [mapping_size] + layer_sizes[1:] # Use mapping_size as the first layer's input
        
        self.layers = nn.ModuleList([
            nn.Linear(mlp_layer_sizes[i], mlp_layer_sizes[i+1]) for i in range(len(mlp_layer_sizes) - 1)
        ])
        
        # 3. 初始化网络权重
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def fourier_mapping(self, x):
        """
        Maps the input tensor x to a higher-dimensional space using Fourier features.
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_dims).
        Returns:
            torch.Tensor: Mapped tensor of shape (batch_size, mapping_size).
        """
        # Project input using the random matrix B
        # x @ self.B -> (batch_size, input_dims) @ (input_dims, mapping_size/2) -> (batch_size, mapping_size/2)
        x_proj = 2. * np.pi * x @ self.B
        
        # Concatenate sin and cos components
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)

    def forward(self, x):
        """
        Defines the forward pass with Fourier mapping and output normalization.
        """
        # 1. Apply Fourier Feature Mapping
        mapped_x = self.fourier_mapping(x)
        
        # 2. Pass through the MLP
        for i in range(len(self.layers) - 1):
            mapped_x = self.activation(self.layers[i](mapped_x))
        
        raw_output = self.layers[-1](mapped_x)
        
        # 3. Normalize the output vector
        norm = torch.norm(raw_output, p=2, dim=1, keepdim=True)
        normalized_output = raw_output / (norm + self.epsilon)
        
        return normalized_output

# ==============================================================================
#  标准 PINN 模型
# ==============================================================================
class PINN(nn.Module):
    """
    Standard MLP for PINN.
    """
    def __init__(self, layer_sizes, epsilon=1e-8):
        super(PINN, self).__init__()
        self.activation = nn.Tanh()
        self.epsilon = epsilon
        
        self.layers = nn.ModuleList([
            nn.Linear(layer_sizes[i], layer_sizes[i+1]) for i in range(len(layer_sizes) - 1)
        ])
        
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        for i in range(len(self.layers) - 1):
            x = self.activation(self.layers[i](x))
        raw_output = self.layers[-1](x)
        norm = torch.norm(raw_output, p=2, dim=1, keepdim=True)
        normalized_output = raw_output / (norm + self.epsilon)
        return normalized_output

# ==============================================================================
#  (优化版) 向量化 HashGrid PINN 模型
# ==============================================================================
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
        offsets = torch.tensor([
            [0,0,0], [0,0,1], [0,1,0], [0,1,1],
            [1,0,0], [1,0,1], [1,1,0], [1,1,1]
        ], device=x.device, dtype=torch.long)
        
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
        
        return out

# ==============================================================================
#  辅助函数
# ==============================================================================

def compute_laplacian(model, x_input, eps=1e-3):
    """
    [有限差分法] 计算拉普拉斯算子。
    Args:
        model: 模型实例
        x_input: 输入点 [N, 3]
        eps: 差分步长
    """
    # 1. 中心点
    u_center = model(x_input)
    laplacian_val = torch.zeros_like(u_center)
    
    # 2. 对三个维度分别计算差分 (一共 6 次额外 Forward)
    for i in range(3):
        offset = torch.zeros_like(x_input)
        offset[:, i] = eps
        
        x_plus = x_input + offset
        x_minus = x_input - offset
        
        u_plus = model(x_plus)
        u_minus = model(x_minus)
        
        # 差分公式: f''(x) ≈ (f(x+e) - 2f(x) + f(x-e)) / eps^2
        diff = (u_plus + u_minus - 2 * u_center) / (eps ** 2)
        laplacian_val += diff
        
    return laplacian_val

def calculate_f_d(d_tensor):
    factor = PINNConfig.F_D_FACTOR
    decay = PINNConfig.EXP_DECAY_RATE
    return factor * (1.0 - torch.exp(-decay * d_tensor))

# ==============================================================================
#  (补充) 缺失的几何处理与评估函数
#  请将这部分完整复制到 utils.py 的最末尾
# ==============================================================================

def find_closest_projection_and_interpolate_normals_3d(points, inner_mesh, inner_vertex_normals):
    """
    Finds the closest point on the mesh for each query point and interpolates normals.
    (k=1 case)
    """
    closest_points, distances, triangle_id = trimesh.proximity.closest_point(inner_mesh, points)
    triangles = inner_mesh.faces[triangle_id]
    verts = inner_mesh.vertices
    
    # Barycentric coordinates for interpolation
    barycentric_coords = trimesh.triangles.points_to_barycentric(
        triangles=verts[triangles], points=closest_points
    )
    
    # Vertex normals of the closest triangle
    normals_A = inner_vertex_normals[triangles[:, 0]]
    normals_B = inner_vertex_normals[triangles[:, 1]]
    normals_C = inner_vertex_normals[triangles[:, 2]]
    
    # Interpolate normals
    interpolated_normals = (barycentric_coords[:, 0, np.newaxis] * normals_A +
                            barycentric_coords[:, 1, np.newaxis] * normals_B +
                            barycentric_coords[:, 2, np.newaxis] * normals_C)
    
    # Normalize result
    norm = np.linalg.norm(interpolated_normals, axis=1, keepdims=True)
    interpolated_normals = np.divide(interpolated_normals, norm, out=np.zeros_like(interpolated_normals), where=norm!=0)
    
    return distances.astype(np.float32), interpolated_normals.astype(np.float32)

def find_k_closest_projections_and_interpolate_normals_3d(points, inner_mesh, inner_vertex_normals, k):
    """
    Robust normal estimation using k-nearest neighbors weighting.
    """
    if k == 1:
        return find_closest_projection_and_interpolate_normals_3d(points, inner_mesh, inner_vertex_normals)
        
    num_points = len(points)
    triangle_ids_k = np.zeros((num_points, k), dtype=np.int64)
    tree = inner_mesh.triangles_tree
    
    # 1. Query k nearest triangles
    for i, p in enumerate(points):
        ids = list(tree.nearest(p, num_results=k))
        if not ids:
            # Fallback if tree query fails
            _, _, single_face_id = trimesh.proximity.closest_point(inner_mesh, [p])
            triangle_ids_k[i, :] = single_face_id[0]
            continue
            
        ids_processed = ids[:k]
        num_found = len(ids_processed)
        if num_found < k:
            ids_processed.extend([ids_processed[-1]] * (k - num_found))
        triangle_ids_k[i, :] = ids_processed

    # 2. Compute distances and interpolated normals for all k neighbors
    triangles_k_verts = inner_mesh.vertices[inner_mesh.faces[triangle_ids_k]]
    points_repeated = np.repeat(points, k, axis=0)
    triangles_flat_verts = triangles_k_verts.reshape(-1, 3, 3)
    
    closest_points_flat = trimesh.triangles.closest_point(triangles_flat_verts, points_repeated)
    distances_flat = np.linalg.norm(points_repeated - closest_points_flat, axis=1)
    distances_k = distances_flat.reshape(num_points, k)
    
    bary_flat = trimesh.triangles.points_to_barycentric(triangles_flat_verts, closest_points_flat)
    normals_k_verts = inner_vertex_normals[inner_mesh.faces[triangle_ids_k]]
    
    bary_k = bary_flat.reshape(num_points, k, 3)
    bary_k_expanded = bary_k[..., np.newaxis]
    
    interpolated_normals_k = np.sum(bary_k_expanded * normals_k_verts, axis=2)
    norms = np.linalg.norm(interpolated_normals_k, axis=2, keepdims=True)
    interpolated_normals_k = np.divide(interpolated_normals_k, norms, out=np.zeros_like(interpolated_normals_k), where=norms!=0)
    
    # 3. Weighted average based on inverse distance
    weights = 1.0 / (distances_k + 1e-9)
    weights /= np.sum(weights, axis=1, keepdims=True)
    
    final_distances = np.sum(distances_k * weights, axis=1)
    weighted_normals = interpolated_normals_k * weights[..., np.newaxis]
    final_normals = np.sum(weighted_normals, axis=1)
    
    final_norm = np.linalg.norm(final_normals, axis=1, keepdims=True)
    final_normals = np.divide(final_normals, final_norm, out=np.zeros_like(final_normals), where=final_norm!=0)
    
    return final_distances.astype(np.float32), final_normals.astype(np.float32)

def evaluate_pinn_field_3d(model, points_xyz_np, inner_mesh, inner_vertex_normals, return_debug=False):
    """
    Evaluates the trained PINN model to get direction vectors.
    Handles both 'HashGrid' (3D input) and 'MLP' (4D input) modes automatically.
    """
    model.eval()
    with torch.no_grad():
        # 1. 计算几何特征 (距离 d, 法向 n)
        distances_np, normals_np = find_k_closest_projections_and_interpolate_normals_3d(
            points_xyz_np, inner_mesh, inner_vertex_normals, k=PINNConfig.K_NEIGHBORS
        )
        
        # 2. 准备 Tensor
        points_xyz_tensor = torch.tensor(points_xyz_np, dtype=torch.float32).to(General.DEVICE)
        distances_d_tensor = torch.tensor(distances_np, dtype=torch.float32).to(General.DEVICE).unsqueeze(1)
        normals_bc_tensor = torch.tensor(normals_np, dtype=torch.float32).to(General.DEVICE)
        
        # 3. 模型预测 (关键修改：根据模型类型区分输入)
        if PINNConfig.MODEL_TYPE == "HashGrid":
            # HashGrid 只需要 (x, y, z)
            network_output = model(points_xyz_tensor)
        else:
            # 传统 MLP 需要 (x, y, z, d)
            augmented_input = torch.cat([points_xyz_tensor, distances_d_tensor], dim=1)
            network_output = model(augmented_input)
            
        # 4. 物理混合公式: u = n + f(d) * net_out
        f_d = calculate_f_d(distances_d_tensor)
        u_hat = PINNConfig.HYBRID * normals_bc_tensor + f_d * network_output
        
        # 返回 numpy 数组，方便后续处理
        if return_debug:
            network_norm = torch.norm(network_output, p=2, dim=1)
            effective_ratio = (f_d.squeeze(1) * network_norm) / (PINNConfig.HYBRID + 1e-12)
            debug_info = {
                "distances": distances_d_tensor.squeeze(1).cpu().numpy(),
                "f_d": f_d.squeeze(1).cpu().numpy(),
                "network_norm": network_norm.cpu().numpy(),
                "effective_ratio": effective_ratio.cpu().numpy(),
            }
            return u_hat.cpu().numpy(), debug_info
        return u_hat.cpu().numpy()
