# train_model_3d.py
import numpy as np
import time
import torch
import torch.nn.functional as F
import trimesh
import pyvista as pv
import tetgen
import csv
import os  
from scipy.spatial import KDTree
from scipy.interpolate import Rbf

# Import configurations and utilities from separate files
from config import General, Files, PINN as PINNConfig, Training as TrainConfig, MeshGeneration as MeshConfig
from utils import PINN,SmoothHashPINN,compute_laplacian,find_closest_projection_and_interpolate_normals_3d, calculate_f_d,find_k_closest_projections_and_interpolate_normals_3d

# --- START OF MODIFIED VTK EXPORT FUNCTION ---
def save_boundary_conditions_vtk(filename, inner_mesh, outer_mesh, inner_vertex_normals, outer_vertex_normals):
    """
    (MODIFIED) 将内外边界合并到一个VTK文件中进行可视化。

    - 合并内外两个网格的几何体。
    - 将各自计算的法向量附加到对应的顶点上。
    - 添加一个名为 'region' 的标量场来区分内外边界 (0=内, 1=外)。
    """
    print(f"--- 正在保存边界条件可视化文件 (合并为单个VTK): {filename} ---")
    try:
        # 1. 将 trimesh 对象转换为 pyvista 对象
        inner_pv = pv.wrap(inner_mesh)
        outer_pv = pv.wrap(outer_mesh)

        # 2. 将法向量作为点数据附加到每个网格上
        inner_pv.point_data['normals'] = inner_vertex_normals
        outer_pv.point_data['normals'] = outer_vertex_normals

        # 3. 创建并附加 'region' 标识符，以便在可视化时区分
        inner_pv.point_data['region'] = np.zeros(inner_pv.n_points, dtype=np.int32)
        outer_pv.point_data['region'] = np.ones(outer_pv.n_points, dtype=np.int32)

        # 4. 使用 PyVista 的 '+' 操作符合并两个网格
        # PyVista 会自动合并点、面，并连接同名的数据数组 ('normals', 'region')
        merged_mesh = inner_pv + outer_pv
        
        # 5. 保存合并后的单个 PolyData 对象为 .vtk 文件
        merged_mesh.save(filename, binary=True)
        print(f"  - 可视化文件已保存到 '{filename}'")
        print("  - 提示: 在ParaView中, 您可以使用 'region' 标量来给内外边界上色以作区分。")

    except Exception as e:
        import traceback
        print(f"  - 错误: 保存边界条件VTK文件失败: {e}")
        traceback.print_exc()
# --- END OF MODIFIED VTK EXPORT FUNCTION ---

def read_vtk_and_extract_boundaries(vtk_file_path):
    # ... (此函数无变化)
    print(f"--- 正在读取VTK文件并提取边界: {vtk_file_path} ---")
    start_time = time.time()
    grid = pv.read(vtk_file_path)
    if not isinstance(grid, pv.UnstructuredGrid):
        raise TypeError("输入文件不是一个有效的PyVista非结构化网格。")
    if pv.CellType.WEDGE not in grid.celltypes:
        raise ValueError("VTK文件中未找到三棱柱(Wedge, Type 13)单元。")
    points = grid.points
    wedge_cells = grid.cells_dict[pv.CellType.WEDGE]
    print(f"  - 发现 {len(wedge_cells)} 个三棱柱单元。")
    inner_faces_orig_indices = []
    outer_faces_orig_indices = []
    outer_vertex_normals_map = np.zeros_like(points, dtype=np.float32)
    for cell in wedge_cells:
        p0, p1, p2, p3, p4, p5 = cell
        inner_faces_orig_indices.append([p0, p1, p2])
        outer_faces_orig_indices.append([p3, p4, p5])
        side_edges = {
            p3: points[p3] - points[p0],
            p4: points[p4] - points[p1],
            p5: points[p5] - points[p2]
        }
        for idx, vec in side_edges.items():
            norm = np.linalg.norm(vec)
            if norm > 1e-8:
                outer_vertex_normals_map[idx] = vec / norm
            else:
                outer_vertex_normals_map[idx] = np.array([0., 0., 1.])
    print("  - 正在创建Trimesh网格对象...")
    inner_mesh = trimesh.Trimesh(vertices=points, faces=inner_faces_orig_indices, process=True)
    outer_mesh = trimesh.Trimesh(vertices=points, faces=outer_faces_orig_indices, process=True)
    print("  - 正在将外边界法向映射到新的顶点索引...")
    kdtree = KDTree(points)
    _, original_indices = kdtree.query(outer_mesh.vertices)
    final_outer_vertex_normals = outer_vertex_normals_map[original_indices]
    print(f"  - 内边界网格创建成功: {len(inner_mesh.vertices)} 个顶点, {len(inner_mesh.faces)} 个面。")
    print(f"  - 外边界网格创建成功: {len(outer_mesh.vertices)} 个顶点, {len(outer_mesh.faces)} 个面。")
    print(f"  - VTK处理完成，耗时 {time.time() - start_time:.2f} 秒。")
    return inner_mesh, outer_mesh, final_outer_vertex_normals

def read_vtk_and_extract_boundaries_2d(vtk_file_path):
    """
    针对面网格(Surface Mesh)改写的边界提取函数。
    [修复版] 增加了类型检查和表面提取，防止 UnstructuredGrid 报错。
    """
    print(f"--- 正在读取面网格VTK文件并提取边界: {vtk_file_path} ---")
    start_time = time.time()

    # 1. 使用 pyvista 读取
    grid = pv.read(vtk_file_path)
    
    # --- [关键修复] ---
    # 如果读取的是 UnstructuredGrid，它没有 is_all_triangles 属性。
    # 我们必须先用 extract_surface() 把它转成 PolyData (表面网格)。
    if not isinstance(grid, pv.PolyData):
        print(f"  - 检测到输入为 {type(grid).__name__}，正在提取表面转换为 PolyData...")
        grid = grid.extract_surface()
    # ------------------

    # 转换为三角面片网格（如果输入包含多边形）
    # 现在 grid 肯定是 PolyData，可以安全使用 is_all_triangles
    if not grid.is_all_triangles:
        print("  - 网格包含非三角面片，正在进行三角化...")
        grid = grid.triangulate()

    # 获取顶点和面数据
    # pyvista 的 cells 格式为 [n_points, p1, p2, p3, n_points, p4, p5, p6, ...]
    # 我们将其重塑为标准的 [N, 3] 格式
    # 注意：只有在 triangulate() 后，才能安全地假设每个面都是 4 个元素 (1个计数 + 3个索引)
    points = grid.points.astype(np.float32)
    try:
        faces = grid.faces.reshape(-1, 4)[:, 1:] 
    except ValueError:
        # 双重保险：如果 reshape 失败，说明 triangulation 可能有遗漏或异常
        print("  - 警告: 面数据格式异常，尝试强制重新三角化...")
        grid = grid.triangulate()
        faces = grid.faces.reshape(-1, 4)[:, 1:]

    print(f"  - 发现 {len(points)} 个顶点，{len(faces)} 个三角面片。")

    # 2. 创建 Trimesh 对象 (inner_mesh)
    # [cite_start]对应论文中提到的 SDF 或 NeRF 的表面重建基础 [cite: 16, 18]
    inner_mesh = trimesh.Trimesh(vertices=points, faces=faces, process=True)
    
    # 3. 计算顶点法向 (作为外边界法向 map)
    # 在推进前沿网格生成中，法向决定了第一层的生长方向
    inner_mesh.fix_normals() # 确保法向一致性
    vertex_normals = inner_mesh.vertex_normals.astype(np.float32)

    # 4. 构造 outer_mesh
    # 由于是纯面网格输入，我们通过沿着法向稍微偏移一个极小值来模拟“外边界”
    # 这样可以保持原有的 PINN 训练流程(inner/outer 对齐)不变
    offset_dist = 1e-4 
    outer_points = points + vertex_normals * offset_dist
    outer_mesh = trimesh.Trimesh(vertices=outer_points, faces=faces, process=False)

    # 5. 准备返回结果
    # 这里的 final_outer_vertex_normals 是 PINN 学习的重要目标
    final_outer_vertex_normals = vertex_normals

    print(f"  - 内边界(物面)创建成功: {len(inner_mesh.vertices)} 个顶点")
    print(f"  - 外边界(引导层)方向提取完成。")
    print(f"  - 处理完成，耗时 {time.time() - start_time:.2f} 秒。")

    return inner_mesh, outer_mesh, final_outer_vertex_normals

def normalize_mesh_3d(mesh):
    # ... (此函数无变化)
    print("--- 正在归一化3D网格 ---")
    mesh.fix_normals()
    print("  - 网格绕向已修正，确保所有法线朝外。")
    center = mesh.bounds.mean(axis=0)
    scale = mesh.scale
    if scale < 1e-6: scale = 1.0
    mesh.vertices -= center
    mesh.vertices /= scale
    print(f"  - 网格已居中于 {center} 并以因子 {scale} 进行缩放。")
    return mesh, center, scale

def get_angle_weighted_vertex_normals(mesh):
    # ... (此函数无变化)
    print("  - 正在计算角度加权的顶点法向量...")
    return mesh.vertex_normals.astype(np.float32)

def sample_points_in_domain_3d(outer_mesh, inner_mesh, inner_vertex_normals):
    # ... (此函数无变化)
    print("  - 开始在3D环形域内生成物理点 (新策略)...")
    start_time = time.time()
    print("    - (1/5) 通过四面体剖分生成体积点...")
    if not getattr(TrainConfig, "USE_TETGEN_DOMAIN_POINTS", True):
        print("      - [System] TetGen domain points disabled; using pushed domain points only.")
        sample_layers = [1, 2, 5, 10, 15, 20, 25, MeshConfig.NUM_LAYERS]
        if abs(MeshConfig.GROWTH_RATE - 1.0) < 1e-12:
            push_distances = [
                MeshConfig.FIRST_LAYER_THICKNESS * layer
                for layer in sample_layers
            ]
        else:
            push_distances = [
                MeshConfig.FIRST_LAYER_THICKNESS
                * (MeshConfig.GROWTH_RATE ** layer - 1.0)
                / (MeshConfig.GROWTH_RATE - 1.0)
                for layer in sample_layers
            ]
        vertices = inner_mesh.vertices
        pushed_points = np.vstack([vertices + dist * inner_vertex_normals for dist in push_distances])
        final_domain_points = np.unique(pushed_points, axis=0)
        print(f"      - Pushed domain points: {len(final_domain_points)} ({len(push_distances)} layers).")
        print(f"  - Domain point generation finished with {len(final_domain_points)} points, time {time.time() - start_time:.2f} s.")
        return final_domain_points.astype(np.float32)
    outer_faces_pv = np.hstack([np.full((len(outer_mesh.faces), 1), 3), outer_mesh.faces])
    inner_faces_pv = np.hstack([np.full((len(inner_mesh.faces), 1), 3), inner_mesh.faces + len(outer_mesh.vertices)])
    combined_vertices = np.vstack([outer_mesh.vertices, inner_mesh.vertices])
    combined_faces = np.vstack([outer_faces_pv, inner_faces_pv])
    unified_plc_mesh = pv.PolyData(combined_vertices, faces=combined_faces)
    tet = tetgen.TetGen(unified_plc_mesh)
    tet.add_hole(inner_mesh.center_mass)
    try:
        tet.tetrahedralize("pq1.414a")
        all_tet_points = tet.grid.points
        num_input_vertices = len(combined_vertices)
        if len(all_tet_points) > num_input_vertices:
            tet_points = all_tet_points[num_input_vertices:]
            print(f"      - 四面体剖分成功。总共 {len(all_tet_points)} 个点，其中新增内部点 {len(tet_points)} 个。")
        else:
            tet_points = np.empty((0, 3), dtype=np.float32)
            print(f"      - 四面体剖分完成，但未生成新的内部点。")
    except RuntimeError as e:
        print("\n      - 错误: Tetgen 剖分失败。", e)
        tet_points = np.empty((0, 3), dtype=np.float32)
    print("    - (2/5) 沿法线方向在物面附近添加分层点...")
    #push_distances = [0.01,0.001,0.0001] 
    # Optional: compact near-wall samples aligned with current mesh growth settings.
    # Uncomment this block when you want the smooth-loss samples to cover the
    # cumulative heights actually used by boundary-layer generation.
    sample_layers = [1, 2, 5, 10, 15, 20, 25, MeshConfig.NUM_LAYERS]
    if abs(MeshConfig.GROWTH_RATE - 1.0) < 1e-12:
        push_distances = [
            MeshConfig.FIRST_LAYER_THICKNESS * layer
            for layer in sample_layers
        ]
    else:
        push_distances = [
            MeshConfig.FIRST_LAYER_THICKNESS
            * (MeshConfig.GROWTH_RATE ** layer - 1.0)
            / (MeshConfig.GROWTH_RATE - 1.0)
            for layer in sample_layers
        ]
    vertices = inner_mesh.vertices
    pushed_points_list = []
    for dist in push_distances:
        pushed_points_list.append(vertices + dist * inner_vertex_normals)
    pushed_points = np.vstack(pushed_points_list)
    print(f"      - 沿法线添加了 {len(pushed_points)} 个点 ({len(push_distances)} 层)。")
    print("    - (3/5) 合并所有点...")
    all_points = np.vstack([tet_points, pushed_points])
    all_points = np.unique(all_points, axis=0)
    print(f"      - 合并后总点数 (去重后): {len(all_points)}。")
    final_domain_points = all_points
    print(f"  - 物理点生成完成，最终得到 {len(final_domain_points)} 个点，耗时 {time.time() - start_time:.2f} 秒。")
    return final_domain_points.astype(np.float32)

def compute_physics_loss_3d(u_hat, points_xyz):
    # ... (此函数无变化)
    total_laplacian_loss = 0.0
    for i in range(u_hat.shape[1]):
        u_i = u_hat[:, i]
        grad_u_i = torch.autograd.grad(u_i, points_xyz, grad_outputs=torch.ones_like(u_i), create_graph=True)[0]
        laplacian_u_i = 0.0
        for j in range(points_xyz.shape[1]):
            grad_u_i_j = grad_u_i[:, j]
            grad_of_grad_j = torch.autograd.grad(grad_u_i_j, points_xyz, grad_outputs=torch.ones_like(grad_u_i_j), create_graph=True)[0]
            laplacian_u_i += grad_of_grad_j[:, j]
        loss_i = F.mse_loss(laplacian_u_i, torch.zeros_like(laplacian_u_i))
        total_laplacian_loss += loss_i
    return total_laplacian_loss / u_hat.shape[1]

def calculate_importance_weights_3d(points, mesh, k=10):
    # ... (此函数无变化)
    print(f"  - 正在为 {len(points)} 个点计算重要性权重 (高效R-tree版, k={k})...")
    start_time = time.time()
    num_points = len(points)
    face_normals = mesh.face_normals
    tree = mesh.triangles_tree
    triangle_ids_k = np.zeros((num_points, k), dtype=np.int64)
    for i, p in enumerate(points):
        ids = list(tree.nearest(p, num_results=k))
        if not ids:
            _, _, single_face_id = trimesh.proximity.closest_point(mesh, [p])
            triangle_ids_k[i, :] = single_face_id[0]
            continue
        ids_processed = ids[:k]
        num_found = len(ids_processed)
        if num_found < k:
            ids_processed.extend([ids_processed[-1]] * (k - num_found))
        triangle_ids_k[i, :] = ids_processed
    neighbor_normals = face_normals[triangle_ids_k]
    ref_normals = neighbor_normals[:, 0, :]
    dot_products = np.abs(np.einsum('ij,ikj->ik', ref_normals, neighbor_normals))
    v = np.min(dot_products, axis=1)
    weights = 1.0 - v
    weights += 1e-6
    print(f"  - 权重计算完成，耗时 {time.time() - start_time:.2f} 秒。")
    return weights

def sample_inner_boundary_points_by_curvature(mesh, vertex_normals, num_points):
    # ... (此函数无变化)
    print(f"  - 开始通过曲率进行内边界点重要性采样 (目标点数: {num_points})...")
    start_time = time.time()
    n_vertices = len(mesh.vertices)
    weights = np.zeros(n_vertices)
    vertex_faces = mesh.vertex_faces
    face_normals = mesh.face_normals
    for i in range(n_vertices):
        adjacent_face_indices = vertex_faces[i]
        if len(adjacent_face_indices) < 2:
            weights[i] = 0.0
            continue
        adjacent_normals = face_normals[adjacent_face_indices]
        ref_normal = adjacent_normals[0]
        dot_products = np.abs(np.dot(adjacent_normals, ref_normal))
        min_dot_product = np.min(dot_products)
        weights[i] = 1.0 - min_dot_product
    weights += 1e-6
    probabilities = weights / np.sum(weights)
    if np.isnan(probabilities).any() or np.sum(weights) <= 0:
        print("    - 警告: 内边界权重计算出现问题，回退到均匀随机采样。")
        indices = np.random.choice(n_vertices, num_points, replace=False)
    else:
        indices = np.random.choice(n_vertices, num_points, replace=False, p=probabilities)
    sampled_points = mesh.vertices[indices].astype(np.float32)
    sampled_normals = vertex_normals[indices].astype(np.float32)
    print(f"  - 内边界点采样完成，耗时 {time.time() - start_time:.2f} 秒。")
    return sampled_points, sampled_normals

def calculate_distance_and_interpolate_normals_rbf_3d(query_points, mesh, vertex_normals):
    # ... (此函数无变化)
    print(f"  - 正在为 {len(query_points)} 个点计算距离和法向 (RBF插值法)...")
    start_time = time.time()
    source_points = mesh.vertices
    tree = KDTree(source_points)
    distances, _ = tree.query(query_points, k=1)
    rbf_nx = Rbf(source_points[:, 0], source_points[:, 1], source_points[:, 2], vertex_normals[:, 0], function='multiquadric')
    rbf_ny = Rbf(source_points[:, 0], source_points[:, 1], source_points[:, 2], vertex_normals[:, 1], function='multiquadric')
    rbf_nz = Rbf(source_points[:, 0], source_points[:, 1], source_points[:, 2], vertex_normals[:, 2], function='multiquadric')
    interp_nx = rbf_nx(query_points[:, 0], query_points[:, 1], query_points[:, 2])
    interp_ny = rbf_ny(query_points[:, 0], query_points[:, 1], query_points[:, 2])
    interp_nz = rbf_nz(query_points[:, 0], query_points[:, 1], query_points[:, 2])
    interpolated_normals = np.vstack([interp_nx, interp_ny, interp_nz]).T
    norms = np.linalg.norm(interpolated_normals, axis=1, keepdims=True)
    norms[norms < 1e-8] = 1.0
    normalized_normals = interpolated_normals / norms
    print(f"  - RBF法向计算完成，耗时 {time.time() - start_time:.2f} 秒。")
    return distances.astype(np.float32), normalized_normals.astype(np.float32)

def solve_potential_field_with_pinn_3d(inner_mesh_data, outer_mesh, outer_vertex_normals):
    # 确定当前的模式
    is_hash_mode = (PINNConfig.MODEL_TYPE == "HashGrid")
    mode_name = "HashGrid (Instant NGP)" if is_hash_mode else "MLP (Baseline)"
    print(f"\n--- 步骤 1: (PINN) 开始训练神经网络 [{mode_name}] ---")
    
    start_time = time.time()
    inner_mesh = inner_mesh_data['mesh']
    inner_vertex_normals = inner_mesh_data['vertex_normals']

    # 1. 准备物理域内的点
    domain_pts_xyz = sample_points_in_domain_3d(outer_mesh, inner_mesh, inner_vertex_normals)
    # 重要性采样 (保持不变)
    if len(domain_pts_xyz) > TrainConfig.NUM_DOMAIN_POINTS:
        print(f"  - 采样点过多 ({len(domain_pts_xyz)})，下采样至 {TrainConfig.NUM_DOMAIN_POINTS} 个。")
        weights = calculate_importance_weights_3d(domain_pts_xyz, inner_mesh, k=6)
        probabilities = weights / np.sum(weights)
        indices = np.random.choice(len(domain_pts_xyz), TrainConfig.NUM_DOMAIN_POINTS, replace=False, p=probabilities)
        domain_pts_xyz = domain_pts_xyz[indices]
    
    # [关键修改 1] 确保域内点数据常驻 GPU 显存
    # detach() 确保它不是计算图的一部分 (只是数据源)
    # requires_grad_(True) 对于有限差分法其实不是必须的，但如果用自动求导则需要
    # 这里我们用有限差分，所以数据本身不需要梯度，但在输入模型时模型参数需要梯度
    print("  - [System] 将域内点数据搬运至 GPU 显存...")
    domain_pts_tensor = torch.tensor(domain_pts_xyz, dtype=torch.float32).to(General.DEVICE)
    
    # 2. 准备外边界点 (保持不变)
    print("  - 正在准备外边界点 (采样)...")
    bc_outer_points_xyz, face_indices = trimesh.sample.sample_surface(outer_mesh, count=TrainConfig.NUM_OUTTER_BOUNDARY_POINTS)
    # ... (省略中间插值代码，保持原样) ...
    # 假设你原来的代码这里还有法向插值逻辑 ...
    # 为了节省篇幅，我这里简写了，请确保保留原文件中 "插值目标法向" 的那一段代码
    # ...
    # (这里重新生成一遍必要的变量，防止你直接复制粘贴漏掉了)
    triangles = outer_mesh.triangles[face_indices]
    bary_coords = trimesh.triangles.points_to_barycentric(triangles, bc_outer_points_xyz)
    vert_indices = outer_mesh.faces[face_indices]
    vert_normals = outer_vertex_normals[vert_indices]
    interpolated_normals = np.einsum('ij,ijk->ik', bary_coords, vert_normals)
    norms = np.linalg.norm(interpolated_normals, axis=1, keepdims=True)
    norms[norms < 1e-8] = 1.0
    bc_outer_target_normals_np = interpolated_normals / norms

    bc_outer_distances, bc_outer_inner_normals_np = find_k_closest_projections_and_interpolate_normals_3d(bc_outer_points_xyz, inner_mesh, inner_vertex_normals, PINNConfig.K_NEIGHBORS)
    p_bc_outer_xyz = torch.tensor(bc_outer_points_xyz.astype(np.float32)).to(General.DEVICE)
    d_bc_outer = torch.tensor(bc_outer_distances).to(General.DEVICE).unsqueeze(1)
    bc_outer_inner_normals_tensor = torch.tensor(bc_outer_inner_normals_np.astype(np.float32)).to(General.DEVICE)
    target_bc_outer = torch.tensor(bc_outer_target_normals_np.astype(np.float32), device=General.DEVICE)

    # 3. 准备内边界点 (保持不变)
    # ... (省略中间逻辑，保持原样) ...
    num_inner_vertices = len(inner_mesh.vertices)
    if num_inner_vertices > TrainConfig.NUM_INNTER_BOUNDARY_POINTS:
        p_bc_inner_xyz_np, target_bc_inner_np = sample_inner_boundary_points_by_curvature(inner_mesh, inner_vertex_normals, TrainConfig.NUM_INNTER_BOUNDARY_POINTS)
    else:
        p_bc_inner_xyz_np = inner_mesh.vertices.astype(np.float32)
        target_bc_inner_np = inner_vertex_normals.astype(np.float32)
    d_bc_inner_np = np.zeros((len(p_bc_inner_xyz_np), 1), dtype=np.float32)
    p_bc_inner_xyz = torch.tensor(p_bc_inner_xyz_np).to(General.DEVICE)
    d_bc_inner = torch.tensor(d_bc_inner_np).to(General.DEVICE)
    target_bc_inner = torch.tensor(target_bc_inner_np).to(General.DEVICE)
    
    # 4. 初始化模型 (保持不变)
    if is_hash_mode:
        print("  - [Init] 初始化 SmoothHashPINN...")
        all_verts = np.vstack([inner_mesh.vertices, outer_mesh.vertices])
        b_min = all_verts.min(0) - 0.1
        b_max = all_verts.max(0) + 0.1
        pinn_model = SmoothHashPINN(b_min, b_max, PINNConfig).to(General.DEVICE)
        
        optimizer_adam = torch.optim.Adam([
            # 修改点：直接将这个 Parameter 放入列表
            {'params': [pinn_model.embeddings], 'lr': TrainConfig.LR_HASH_EMBEDDING}, 
            {'params': pinn_model.mlp.parameters(), 'lr': TrainConfig.LR_HASH_NET}
        ], betas=(0.9, 0.99), eps=1e-15)
    else:
        print("  - [Init] 初始化标准 PINN (MLP)...")
        pinn_model = PINN(PINNConfig.NETWORK_LAYERS).to(General.DEVICE)
        optimizer_adam = torch.optim.Adam(pinn_model.parameters(), lr=TrainConfig.LEARNING_RATE)

    # ==========================================
    # [新增] 初始化 Loss 记录文件路径
    # ==========================================
    log_dir = "hash" if is_hash_mode else "old"
    os.makedirs(log_dir, exist_ok=True)
    loss_log_path = f"{log_dir}/loss_log.csv"
    
    # 创建并写入 CSV 表头
    with open(loss_log_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        if is_hash_mode:
            writer.writerow(["Epoch", "Total_Loss", "BC_Outer_Loss", "BC_Inner_Loss", "Smooth_Loss"])
        else:
            writer.writerow(["Epoch", "Total_Loss", "BC_Outer_Loss", "BC_Inner_Loss"])
    print(f"  - [System] Loss 记录文件已初始化: {loss_log_path}")


    # --- 开始训练 ---
    print("\n--- 开始训练 (Adam) ---")
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer_adam, step_size=2000, gamma=0.8)
    adam_epochs = int(TrainConfig.EPOCHS * 0.8) 
    
    # 初始化计时器
    t_batch_start = time.time()

    # ==========================================
        # Ablation
        #   "baseline"  -> 纯余弦损失 (仅约束方向)
        #   "chord"     -> 纯平方欧氏弦长损失 (隐式统一约束方向与模长)
        #   "norm" -> 纯基础平方模长惩罚 (仅约束模长，极端对照组)
        # ==========================================
    ABLATION_MODE = "baseline"

    f_d_bc_outer = calculate_f_d(d_bc_outer)
    f_d_bc_inner = calculate_f_d(d_bc_inner)

    if not is_hash_mode:
        p_bc_outer_aug = torch.cat([p_bc_outer_xyz, d_bc_outer], dim=1)
        p_bc_inner_aug = torch.cat([p_bc_inner_xyz, d_bc_inner], dim=1)

    pending_losses = []
    for epoch in range(adam_epochs):
        optimizer_adam.zero_grad()

        # b) 外边界损失
        if is_hash_mode:
            net_out_bc_outer = pinn_model(p_bc_outer_xyz)
        else:
            net_out_bc_outer = pinn_model(p_bc_outer_aug)
            
        u_hat_bc_outer = PINNConfig.HYBRID*bc_outer_inner_normals_tensor + f_d_bc_outer * net_out_bc_outer
        if ABLATION_MODE == "baseline":
            # 1. 原始实现：纯余弦损失
            cos_sim_outer = F.cosine_similarity(u_hat_bc_outer, target_bc_outer, dim=1)
            loss_bc_outer = torch.mean(1.0 - cos_sim_outer)

        elif ABLATION_MODE == "chord":
            # 2. 独立实现 A：平方欧氏弦长损失
            # 公式: ||v - n||^2
            loss_bc_outer = torch.mean(torch.sum((u_hat_bc_outer - target_bc_outer) ** 2, dim=1))

        elif ABLATION_MODE == "norm":
            # 3. 独立实现 B：纯基础平方模长惩罚 (极端消融对照组)
            # 公式: (||v|| - 1)^2
            norm_outer = torch.norm(u_hat_bc_outer + 1e-8, p=2, dim=1)
            loss_bc_outer = torch.mean((norm_outer - 1.0) ** 2)

        # c) 内边界损失
        if is_hash_mode:
            net_out_bc_inner = pinn_model(p_bc_inner_xyz)
        else:
            net_out_bc_inner = pinn_model(p_bc_inner_aug)
            
        u_hat_bc_inner = PINNConfig.HYBRID * target_bc_inner + f_d_bc_inner * net_out_bc_inner
            
        if ABLATION_MODE == "baseline":
            # Original version:
            cos_sim_inner = F.cosine_similarity(net_out_bc_inner, target_bc_inner, dim=1)
            #cos_sim_inner = F.cosine_similarity(u_hat_bc_inner, target_bc_inner, dim=1)
            loss_bc_inner = torch.mean(1.0 - cos_sim_inner)

        elif ABLATION_MODE == "chord":
            # Original version:
            loss_bc_inner = torch.mean(torch.sum((net_out_bc_inner - target_bc_inner) ** 2, dim=1))
            # loss_bc_inner = torch.mean(torch.sum((u_hat_bc_inner - target_bc_inner) ** 2, dim=1))

        elif ABLATION_MODE == "norm":
            # Original version:
            norm_inner = torch.norm(net_out_bc_inner + 1e-8, p=2, dim=1)
            #norm_inner = torch.norm(u_hat_bc_inner + 1e-8, p=2, dim=1)
            loss_bc_inner = torch.mean((norm_inner - 1.0) ** 2)
        total_loss = (TrainConfig.LAMBDA_BC_OUTER * loss_bc_outer + TrainConfig.LAMBDA_BC_INNER * loss_bc_inner)
        
        # e) [方案B优化] 全GPU采样平滑损失
        loss_smooth = torch.tensor(0.0, device=General.DEVICE)
        if is_hash_mode:
            # 1. 增大 Batch Size 以喂饱 GPU
            batch_size = 4096 # <--- [修改] 增大到 4096
            n_domain = domain_pts_tensor.shape[0]
            
            # 2. 直接在 GPU 上生成随机索引
            # torch.randint 比 randperm 更快，且 device=General.DEVICE 避免了 CPU->GPU 拷贝
            if n_domain > batch_size:
                idx = torch.randperm(n_domain, device=General.DEVICE)[:batch_size]
                batch_x = domain_pts_tensor[idx] # 显存内索引，速度极快
            else:
                batch_x = domain_pts_tensor
            
            # 3. 使用有限差分法 (确保 utils.py 里的 compute_laplacian 已经是有限差分版本)
            eps = 2.0/ PINNConfig.HASH_MAX_RES
            lap_val = compute_laplacian(pinn_model, batch_x, eps)
            loss_smooth = torch.mean(lap_val ** 2)
            
            total_loss += TrainConfig.LAMBDA_SMOOTH * loss_smooth

        total_loss.backward()
        optimizer_adam.step()
        scheduler.step()
        
        losses = [total_loss.detach(), loss_bc_outer.detach(), loss_bc_inner.detach()]
        if is_hash_mode:
            losses.append(loss_smooth.detach())
        pending_losses.append(torch.stack(losses))

        if (epoch + 1) % 100 == 0 or epoch + 1 == adam_epochs:
            # Batch the transfer to avoid synchronizing the GPU on every iteration.
            rows = torch.stack(pending_losses).cpu().tolist()
            first_epoch = epoch + 2 - len(rows)
            with open(loss_log_path, mode='a', newline='') as f:
                csv.writer(f).writerows([step, *row] for step, row in enumerate(rows, first_epoch))
            pending_losses.clear()

            total, outer, inner, *smooth = rows[-1]
            log_str = (f"Epoch [{epoch+1}/{adam_epochs}], Total: {total:.4e}, "
                       f"BC_Outer: {outer:.4e}, BC_Inner: {inner:.4e}")
            if is_hash_mode:
                log_str += f", Smooth: {smooth[0]:.4e}"
            duration = time.time() - t_batch_start
            print(f"{log_str} | Time ({len(rows)} epochs): {duration:.2f} s")
            t_batch_start = time.time()

    print(f"\nPINN训练完成，总耗时: {time.time() - start_time:.2f} 秒")
    return pinn_model, {"points": domain_pts_xyz}


# --- Main Execution ---
if __name__ == "__main__":
    # ... (主流程无变化)
    print(f"Using device: {General.DEVICE}")

    # [新增] 动态路径选择逻辑
    if PINNConfig.MODEL_TYPE == "HashGrid":
        print("[System] 检测到模式: HashGrid (Instant NGP)")
        save_model_path = Files.MODEL_SAVE_HASH
        save_geo_path = Files.GEOMETRY_SAVE_HASH
        viz_boundary_path = Files.BOUNDARY_VIZ_HASH
        viz_solution_path = Files.SOLUTION_VIZ_HASH
    else:
        print("[System] 检测到模式: MLP (Standard)")
        save_model_path = Files.MODEL_SAVE
        save_geo_path = Files.GEOMETRY_SAVE
        viz_boundary_path = Files.BOUNDARY_VIZ
        viz_solution_path = Files.SOLUTION_VIZ

    # 自动创建保存目录
    #os.makedirs(os.path.dirname(save_model_path), exist_ok=True)

    try:
        raw_inner_mesh, raw_outer_mesh, outer_vertex_normals = read_vtk_and_extract_boundaries(Files.INPUT_VTK)
        #raw_inner_mesh, raw_outer_mesh, outer_vertex_normals = read_vtk_and_extract_boundaries_2d(Files.INPUT_VTK)
        norm_inner_mesh, center, scale = normalize_mesh_3d(raw_inner_mesh)
        print("--- 正在对外边界应用相同的归一化变换 ---")
        raw_outer_mesh.vertices -= center
        raw_outer_mesh.vertices /= scale
        print(f"scale大小为{scale}")
        norm_outer_mesh = raw_outer_mesh
        print("  - 外边界归一化完成。")
        inner_vertex_normals = get_angle_weighted_vertex_normals(norm_inner_mesh)
        inner_mesh_data = {'mesh': norm_inner_mesh, 'vertex_normals': inner_vertex_normals}
        save_boundary_conditions_vtk(
            viz_boundary_path, # 使用动态路径
            norm_inner_mesh,
            norm_outer_mesh,
            inner_vertex_normals,
            outer_vertex_normals
        )
        model, viz_data = solve_potential_field_with_pinn_3d(
            inner_mesh_data, 
            norm_outer_mesh, 
            outer_vertex_normals
        )
        print(f"--- 正在保存训练结果 ---")
        torch.save(model.state_dict(), save_model_path) # 使用动态路径
        print(f"  - 模型已保存到: '{save_model_path}'")

        np.savez(
            save_geo_path, # 使用动态路径
            inner_vertices=norm_inner_mesh.vertices,
            inner_faces=norm_inner_mesh.faces,
            inner_vertex_normals=inner_vertex_normals,
            center=center,
            scale=scale
        )
        print(f"  - 几何数据已保存到: '{save_geo_path}'")
        
        print(f"--- 正在保存向量场可视化文件 ---")
        result_grid = pv.PolyData(viz_data["points"])
        result_grid.save(viz_solution_path, binary=True) # 使用动态路径
        print(f"  - VTK solution file saved to '{viz_solution_path}'")
        
        print("\n成功! 3D模型训练完毕。")

        # # ==========================================================
        # # [新增] 绘制并保存内部 2D 向量场切片图 (用于消融实验对比)
        # # ==========================================================
        # print(f"--- 正在生成 2D 向量场切片图 ---")
        # # 动态获取归一化后网格的 X 和 Y 边界，稍微留一点边距
        # x_min, y_min, z_min = norm_inner_mesh.bounds[0]
        # x_max, y_max, z_max = norm_inner_mesh.bounds[1]
        
        # # 为了包含外边界，我们将画图范围扩大一点点 (比如 1.5 倍)
        # max_extent = max(abs(z_min), abs(z_max), abs(y_min), abs(y_max)) * 1.5
        # plot_bounds = (-max_extent, max_extent)
        
        # # 根据当前模型类型生成不同的图片名称
        # if PINNConfig.MODEL_TYPE == "HashGrid":
        #     # 如果你在测不同的激活函数，这里可以手动改名，如 quiver_hash_relu.png
        #     img_name = "quiver_slice_HashGrid_SiLU.png" 
        # else:
        #     img_name = "quiver_slice_MLP_SiLU.png"
            
        # # 调用我们刚才写的画图函数 (请确保已经将该函数定义在上方或 utils.py 中导入)
        # plot_slice_vector_field_yz(
        #     model=model, 
        #     x_plane=0.0, # 切在 X=0 的平面 (假设你的模型在此平面有特征)
        #     resolution=35, 
        #     bounds=plot_bounds, 
        #     save_path=img_name
        # )
        # # ==========================================================

    except Exception as e:
        import traceback
        print(f"\n发生意外错误: {e}")
        traceback.print_exc()

