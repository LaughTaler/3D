# generate_mesh_3d.py
import numpy as np
import vtk
from vtkmodules.util.numpy_support import numpy_to_vtk
import torch
import trimesh
import trimesh.collision
import meshio
import time
import os
import csv
import json

from collections import defaultdict

# Import configurations and utilities from separate files
from config import General, Files, PINN as PINNConfig, MeshGeneration as MeshConfig
from utils import WallDistance, evaluate_pinn_field_3d, SmoothHashPINN
from prism_quality import METRIC_FILES, evaluate_prism_quality_chunk, print_quality_summary
from concave_check import report_layers
from fan_check import report_fans
from pathlib import Path

# --- Functions specific to the mesh generation process ---
#=======================================旧版本四面体检测======================================
# def check_tet_volume(p0, p1, p2, p3):
#     """
#     Calculates the signed volume of a single tetrahedron (p0, p1, p2, p3).
#     A positive volume indicates a valid, non-inverted element relative to the winding order.
#     The value is proportional to the Jacobian determinant.
#     """
#     v1 = p1 - p0
#     v2 = p2 - p0
#     v3 = p3 - p0
#     # Scalar triple product gives 6x the signed volume
#     signed_volume = np.dot(v3, np.cross(v1, v2))
#     return signed_volume > 1e-18 #1e-12 # Use a small tolerance for floating point issues

# def is_prism_valid(p0, p1, p2, p3, p4, p5):
#     """
#     Checks if a prism is valid by decomposing it into three tetrahedra
#     and ensuring each has a positive volume. This is a robust check against inversion.

#     Prism vertices:
#     Base: p0, p1, p2
#     Top:  p3, p4, p5 (p3 corresponds to p0, p4 to p1, p5 to p2)
#     """
#     # A standard, non-overlapping decomposition of a triangular prism into three tetrahedra.
#     # We check the volume of each one.
#     tet1_ok = check_tet_volume(p0, p1, p2, p5)
#     tet2_ok = check_tet_volume(p0, p1, p5, p4)
#     tet3_ok = check_tet_volume(p0, p4, p5, p3)
    
#     return tet1_ok and tet2_ok and tet3_ok

# def check_prism_top_face_quality(p0, p1, p2, p3, p4, p5):
#     """
#     Performs a quality check by forming three tetrahedra from the top face
#     and each of the base vertices. All must have positive volume.
#     This helps prevent highly skewed or distorted elements from forming.

#     Prism vertices:
#     Base: p0, p1, p2
#     Top:  p3, p4, p5
#     """
#     # Tet 1: Top face (p3, p4, p5) and base vertex p0
#     tet1_ok = check_tet_volume(p3, p4, p5, p0)
    
#     # Tet 2: Top face (p3, p4, p5) and base vertex p1
#     tet2_ok = check_tet_volume(p3, p4, p5, p1)

#     # Tet 3: Top face (p3, p4, p5) and base vertex p2
#     tet3_ok = check_tet_volume(p3, p4, p5, p2)

#     return tet1_ok and tet2_ok and tet3_ok

#==========================================================================================
#=====================================最新四面体质量检测函数===================================
def check_tet_volume(p0, p1, p2, p3):
    """
    计算混合积（雅可比行列式正比值）。保留符号，坚决不加 abs()
    """
    v1 = p1 - p0
    v2 = p2 - p0
    v3 = p3 - p0
    return np.dot(v3, np.cross(v1, v2))
def format_pt(pt):
    """辅助函数：将坐标点格式化为整洁的字符串"""
    return np.array2string(pt, precision=6, floatmode='fixed', suppress_small=True)
def is_prism_valid_twostage(p0, p1, p2, p3, p4, p5, tolerance_ratio=0.05):
    """
    带详细错误诊断信息的两段式三棱柱质量检测法
    返回:
        is_valid (bool): 是否合法
        error_info (str or None): 如果不合法，返回详细的错误原因和点信息；如果合法返回 None
    """
    # ==========================================
    # Stage 1: 宏观拓扑检测
    # ==========================================
    base_normal = np.cross(p1 - p0, p2 - p0)
    top_normal = np.cross(p4 - p3, p5 - p3)
    
    n_base = base_normal / (np.linalg.norm(base_normal) + 1e-15)
    n_top = top_normal / (np.linalg.norm(top_normal) + 1e-15)
    
    dot_prod = np.dot(n_base, n_top)
    
    if dot_prod < -0.05: 
        error_info = (
            f"[Stage 1 失败] 宏观拓扑翻转 (严重倒扣)!\n"
            f"  原因: 顶底面法向夹角超过90度 (Dot = {dot_prod:.4f})\n"
            f"  相关底面点对: p0={format_pt(p0)}, p1={format_pt(p1)}, p2={format_pt(p2)}\n"
            f"  相关顶面点对: p3={format_pt(p3)}, p4={format_pt(p4)}, p5={format_pt(p5)}"
        )
        return False, error_info

    # ==========================================
    # Stage 2: 微观雅可比容差检测
    # ==========================================
    vol1 = check_tet_volume(p0, p1, p2, p5)
    vol2 = check_tet_volume(p0, p1, p5, p4)
    vol3 = check_tet_volume(p0, p4, p5, p3)
    
    total_vol = vol1 + vol2 + vol3

    tol = abs(total_vol) * tolerance_ratio
    
    # 如果总体积为负，说明单元整体反转或节点顺序错误，直接拦截
    if total_vol < -1e-15:
        error_info = (
            f"[Stage 2 失败] 单元整体反转!\n"
            f"  原因: 总体积为负 ({total_vol:.3e})\n"
        )
        return False, error_info

    # 正常的容差检测（此时 total_vol 必定 > 0）
    passed1 = (vol1 >= -tol)
    passed2 = (vol2 >= -tol)
    passed3 = (vol3 >= -tol)
        
    if not (passed1 and passed2 and passed3):
        # 如果走到这里，说明发生了超过容差的马鞍面扭曲，我们需要找出具体是哪一面墙扭曲了
        failed_details = []
        if not passed1: 
            failed_details.append(f"Tet1(p0,p1,p2,p5) 体积为 {vol1:.3e}")
        if not passed2: 
            failed_details.append(f"Tet2(p0,p1,p5,p4) 体积为 {vol2:.3e} <- 通常是侧边墙壁扭曲")
        if not passed3: 
            failed_details.append(f"Tet3(p0,p4,p5,p3) 体积为 {vol3:.3e}")
            
        error_info = (
            f"[Stage 2 失败] 微观局部翻转超限 (马鞍面极度扭曲)!\n"
            f"  原因: 子四面体负向体积超出了 {tolerance_ratio*100}% 的容差 (容差限值={tol:.3e}, 总体积={total_vol:.3e})\n"
            f"  失败详情: {', '.join(failed_details)}\n"
            f"  发生扭曲的节点:\n"
            f"    [p0] = {format_pt(p0)}, [p1] = {format_pt(p1)}, [p2] = {format_pt(p2)}\n"
            f"    [p3] = {format_pt(p3)}, [p4] = {format_pt(p4)}, [p5] = {format_pt(p5)}"
        )
        return False, error_info
        
    # 全部通过
    return True, None

#============================================================================================

#======================================质量评估函数===========================================
def compute_angle(v1, v2):
    """计算两个向量之间的夹角（角度制）"""
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    if norm_v1 < 1e-12 or norm_v2 < 1e-12:
        return 0.0
    cos_theta = np.dot(v1, v2) / (norm_v1 * norm_v2)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta))
def triangle_skewness(pA, pB, pC):
    """计算三角形面的等角歪斜率 (理想角度为 60 度)"""
    vAB = pB - pA; vAC = pC - pA
    vBA = pA - pB; vBC = pC - pB
    vCA = pA - pC; vCB = pB - pC
    
    a1 = compute_angle(vAB, vAC)
    a2 = compute_angle(vBA, vBC)
    a3 = compute_angle(vCA, vCB)
    
    angles = [a1, a2, a3]
    min_a, max_a = min(angles), max(angles)
    
    # 歪斜率公式：max( (theta_max - theta_e)/(180 - theta_e), (theta_e - theta_min)/theta_e )
    return max((max_a - 60.0) / 120.0, (60.0 - min_a) / 60.0)
def quad_skewness(pA, pB, pC, pD):
    """
    计算四边形的等角歪斜率（高鲁棒性版本）。
    输入 pA, pB, pC, pD 必须是沿着四边形边界依次相邻的顶点（拓扑顺序）。
    利用对角线叉乘计算参考法向，以正确识别大于 180 度的凹角（内凹畸变），
    以及处理自交（蝴蝶结形状）等极端退化情况。
    """
    # 计算对角线向量
    diag1 = pC - pA
    diag2 = pD - pB
    
    # 利用对角线叉乘定义该四边形的参考法向
    n_face = np.cross(diag1, diag2)
    n_norm = np.linalg.norm(n_face)
    
    # 如果法向极小，说明四边形严重退化（面积为0或共线自交成"蝴蝶结"），直接返回最差歪斜率 1.0
    if n_norm < 1e-12:
        return 1.0
        
    n_face = n_face / n_norm
    
    pts = [pA, pB, pC, pD]
    angles = []
    
    for i in range(4):
        p_prev = pts[i - 1]
        p_curr = pts[i]
        p_next = pts[(i + 1) % 4]
        
        # v1: 当前点指向下一个点
        v1 = p_next - p_curr
        # v2: 当前点指向前一个点
        v2 = p_prev - p_curr
        
        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)
        
        # 边长为0，发生退化
        if norm_v1 < 1e-12 or norm_v2 < 1e-12:
            return 1.0
            
        v1 = v1 / norm_v1
        v2 = v2 / norm_v2
        
        # 使用 atan2 计算带符号的角度（基于投影到参考法向平面的旋转）
        det = np.dot(np.cross(v1, v2), n_face)
        dot = np.dot(v1, v2)
        angle_rad = np.arctan2(det, dot)
        angle_deg = np.degrees(angle_rad)
        
        # 将角度转换到 0~360 度的真实内角空间（负数说明是大于 180 度的优角）
        if angle_deg < 0:
            angle_deg += 360.0
            
        angles.append(angle_deg)
        
    min_a, max_a = min(angles), max(angles)
    
    # 歪斜率公式：计算与理想 90 度的最大偏离比例
    skewness = max((max_a - 90.0) / 90.0, (90.0 - min_a) / 90.0)
    
    # 截断到 [0, 1] 范围内，超过 1 说明严重扭曲
    return min(max(skewness, 0.0), 1.0)

def _safe_norm_batch(vectors):
    return np.linalg.norm(vectors, axis=1)

def _angle_batch(v1, v2):
    norm_v1 = _safe_norm_batch(v1)
    norm_v2 = _safe_norm_batch(v2)
    valid = (norm_v1 >= 1e-12) & (norm_v2 >= 1e-12)
    angles = np.zeros(len(v1), dtype=np.float64)
    if np.any(valid):
        cos_theta = np.einsum('ij,ij->i', v1[valid], v2[valid]) / (norm_v1[valid] * norm_v2[valid])
        cos_theta = np.clip(cos_theta, -1.0, 1.0)
        angles[valid] = np.degrees(np.arccos(cos_theta))
    return angles

def _triangle_skewness_batch(pA, pB, pC):
    vAB = pB - pA; vAC = pC - pA
    vBA = pA - pB; vBC = pC - pB
    vCA = pA - pC; vCB = pB - pC
    a1 = _angle_batch(vAB, vAC)
    a2 = _angle_batch(vBA, vBC)
    a3 = _angle_batch(vCA, vCB)
    min_a = np.minimum(np.minimum(a1, a2), a3)
    max_a = np.maximum(np.maximum(a1, a2), a3)
    return np.maximum((max_a - 60.0) / 120.0, (60.0 - min_a) / 60.0)

def _quad_skewness_batch(pA, pB, pC, pD):
    diag1 = pC - pA
    diag2 = pD - pB
    n_face = np.cross(diag1, diag2)
    n_norm = _safe_norm_batch(n_face)
    skewness = np.ones(len(pA), dtype=np.float64)
    valid_face = n_norm >= 1e-12
    if not np.any(valid_face):
        return skewness

    n_unit = np.zeros_like(n_face, dtype=np.float64)
    n_unit[valid_face] = n_face[valid_face] / n_norm[valid_face, None]
    pts = (pA, pB, pC, pD)
    angles = []
    valid_edges = valid_face.copy()

    for i in range(4):
        p_prev = pts[i - 1]
        p_curr = pts[i]
        p_next = pts[(i + 1) % 4]
        v1 = p_next - p_curr
        v2 = p_prev - p_curr
        norm_v1 = _safe_norm_batch(v1)
        norm_v2 = _safe_norm_batch(v2)
        edge_valid = (norm_v1 >= 1e-12) & (norm_v2 >= 1e-12)
        valid_edges &= edge_valid
        valid = valid_face & edge_valid
        angle_deg = np.zeros(len(pA), dtype=np.float64)
        if np.any(valid):
            v1_unit = v1[valid] / norm_v1[valid, None]
            v2_unit = v2[valid] / norm_v2[valid, None]
            det = np.einsum('ij,ij->i', np.cross(v1_unit, v2_unit), n_unit[valid])
            dot = np.einsum('ij,ij->i', v1_unit, v2_unit)
            angle_valid = np.degrees(np.arctan2(det, dot))
            angle_deg[valid] = np.where(angle_valid < 0.0, angle_valid + 360.0, angle_valid)
        angles.append(angle_deg)

    valid = valid_face & valid_edges
    if np.any(valid):
        stacked = np.vstack(angles)
        min_a = np.min(stacked[:, valid], axis=0)
        max_a = np.max(stacked[:, valid], axis=0)
        skew_valid = np.maximum((max_a - 90.0) / 90.0, (90.0 - min_a) / 90.0)
        skewness[valid] = np.clip(skew_valid, 0.0, 1.0)
    return skewness

def _evaluate_mesh_quality_chunk(points_np, prisms_np):
    pts = points_np[prisms_np]
    p0, p1, p2, p3, p4, p5 = [pts[:, i, :] for i in range(6)]

    v1 = p1 - p0
    v2 = p2 - p0
    n_base = np.cross(v1, v2)
    n_base_norm = _safe_norm_batch(n_base)
    ortho_q = np.zeros(len(prisms_np), dtype=np.float64)
    valid_base = n_base_norm > 1e-12
    if np.any(valid_base):
        n_unit = n_base[valid_base] / n_base_norm[valid_base, None]
        e0 = p3[valid_base] - p0[valid_base]
        e1 = p4[valid_base] - p1[valid_base]
        e2 = p5[valid_base] - p2[valid_base]
        oq0 = np.abs(np.einsum('ij,ij->i', e0, n_unit) / (_safe_norm_batch(e0) + 1e-12))
        oq1 = np.abs(np.einsum('ij,ij->i', e1, n_unit) / (_safe_norm_batch(e1) + 1e-12))
        oq2 = np.abs(np.einsum('ij,ij->i', e2, n_unit) / (_safe_norm_batch(e2) + 1e-12))
        ortho_q[valid_base] = np.minimum(np.minimum(oq0, oq1), oq2)

    s_base = _triangle_skewness_batch(p0, p1, p2)
    s_top = _triangle_skewness_batch(p3, p4, p5)
    s_side1 = _quad_skewness_batch(p0, p1, p4, p3)
    s_side2 = _quad_skewness_batch(p1, p2, p5, p4)
    s_side3 = _quad_skewness_batch(p2, p0, p3, p5)
    skewness = np.maximum.reduce([s_base, s_top, s_side1, s_side2, s_side3])
    return ortho_q, skewness
def _evaluate_mesh_quality_scalar_reference(points_np, prisms_list):
    """
    遍历所有生成的三棱柱，计算并统计正交质量和歪斜率。
    返回正交质量和歪斜率的列表。
    """
    print("\n--- 正在计算网格质量 (Orthogonal Quality & Skewness) ---")
    
    ortho_qualities = []
    skewnesses = []
    
    for prism in prisms_list:
        p0, p1, p2, p3, p4, p5 = [points_np[idx] for idx in prism]
        
        # 1. 计算正交质量 (Orthogonal Quality)
        # 定义底面法向
        v1 = p1 - p0
        v2 = p2 - p0
        n_base = np.cross(v1, v2)
        n_base_norm = np.linalg.norm(n_base)
        
        if n_base_norm > 1e-12:
            n_base = n_base / n_base_norm
            # 计算三条侧棱（生长方向）与底面法向的夹角余弦值
            e0 = p3 - p0; oq0 = abs(np.dot(e0, n_base) / (np.linalg.norm(e0) + 1e-12))
            e1 = p4 - p1; oq1 = abs(np.dot(e1, n_base) / (np.linalg.norm(e1) + 1e-12))
            e2 = p5 - p2; oq2 = abs(np.dot(e2, n_base) / (np.linalg.norm(e2) + 1e-12))
            # 单元的正交质量取最差（最小）的那条边
            ortho_q = min(oq0, oq1, oq2)
        else:
            ortho_q = 0.0 # 退化底面
            
        ortho_qualities.append(ortho_q)
        
        # 2. 计算等角歪斜率 (Equiangle Skewness)
        # 歪斜率越小越好 (0为完美，1为退化)。角度质量通常可理解为 1 - Skewness。
        s_base = triangle_skewness(p0, p1, p2)
        s_top = triangle_skewness(p3, p4, p5)
        
        # 侧面是四边形，注意顶点顺序要连成一圈
        s_side1 = quad_skewness(p0, p1, p4, p3)
        s_side2 = quad_skewness(p1, p2, p5, p4)
        s_side3 = quad_skewness(p2, p0, p3, p5)
        
        # 单元的歪斜率取所有5个面中最差（最大）的一个
        cell_skewness = max(s_base, s_top, s_side1, s_side2, s_side3)
        skewnesses.append(cell_skewness)

    # 统计并输出结果
    oq_min, oq_max, oq_avg = np.min(ortho_qualities), np.max(ortho_qualities), np.mean(ortho_qualities)
    sk_min, sk_max, sk_avg = np.min(skewnesses), np.max(skewnesses), np.mean(skewnesses)
    
    print(f"  [正交质量 Orthogonal Quality] (1 最优, 0 最差)")
    print(f"    - 最小值: {oq_min:.4f}")
    print(f"    - 最大值: {oq_max:.4f}")
    print(f"    - 平均值: {oq_avg:.4f}")
    
    print(f"  [等角歪斜率 Equiangle Skewness] (0 最优, 1 最差)")
    print(f"    - 最小值: {sk_min:.4f}")
    print(f"    - 最大值: {sk_max:.4f}")
    print(f"    - 平均值: {sk_avg:.4f}")
    print(f"  *(注: 角度质量 Angular Quality 近似等于 1 - Skewness，当前平均角度质量约为: {1-sk_avg:.4f})*")
    
    return ortho_qualities, skewnesses

def evaluate_mesh_quality(points_np, prisms_list, return_all=False):
    """
    Vectorized quality evaluation for prism meshes.
    The formulas match the scalar implementation above, but the work is done in
    chunks to avoid Python per-cell overhead and excessive temporary memory use.
    """
    print("\n--- Calculating mesh quality (Orthogonal Quality & Skewness) ---")
    start_time = time.time()

    prisms_np = np.asarray(prisms_list, dtype=np.int64)
    chunk_size = 250000
    ortho_chunks = []
    skew_chunks = []
    extra_chunks = {name: [] for name in METRIC_FILES} if return_all else None

    for start in range(0, len(prisms_np), chunk_size):
        end = min(start + chunk_size, len(prisms_np))
        oq_chunk, sk_chunk = _evaluate_mesh_quality_chunk(points_np, prisms_np[start:end])
        ortho_chunks.append(oq_chunk)
        skew_chunks.append(sk_chunk)
        if return_all:
            for name, values in evaluate_prism_quality_chunk(points_np, prisms_np[start:end]).items():
                extra_chunks[name].append(values)

    ortho_qualities = np.concatenate(ortho_chunks) if ortho_chunks else np.array([], dtype=np.float64)
    skewnesses = np.concatenate(skew_chunks) if skew_chunks else np.array([], dtype=np.float64)

    oq_min, oq_max, oq_avg = np.min(ortho_qualities), np.max(ortho_qualities), np.mean(ortho_qualities)
    sk_min, sk_max, sk_avg = np.min(skewnesses), np.max(skewnesses), np.mean(skewnesses)

    print(f"  [Orthogonal Quality] (1 best, 0 worst)")
    print(f"    - Min: {oq_min:.4f}")
    print(f"    - Max: {oq_max:.4f}")
    print(f"    - Avg: {oq_avg:.4f}")

    print(f"  [Equiangle Skewness] (0 best, 1 worst)")
    print(f"    - Min: {sk_min:.4f}")
    print(f"    - Max: {sk_max:.4f}")
    print(f"    - Avg: {sk_avg:.4f}")
    print(f"  *(Angular Quality is approximately 1 - Skewness; current average is {1-sk_avg:.4f})*")
    print(f"  - Quality evaluation time: {time.time() - start_time:.2f} s")

    if return_all:
        metrics = {"orthogonal_quality": ortho_qualities, "skewness": skewnesses}
        metrics.update({name: np.concatenate(chunks) for name, chunks in extra_chunks.items()})
        print_quality_summary({name: metrics[name] for name in METRIC_FILES})
        return metrics
    return ortho_qualities, skewnesses
#============================================================================================

def build_vertex_neighbors_from_faces(faces, num_vertices):
    neighbors = [set() for _ in range(num_vertices)]
    for face in faces:
        a, b, c = [int(v) for v in face]
        neighbors[a].update((b, c))
        neighbors[b].update((a, c))
        neighbors[c].update((a, b))
    return neighbors

def _contact_point_to_numpy(contact):
    point = getattr(contact, "point", contact)
    return np.array([float(point[0]), float(point[1]), float(point[2])], dtype=np.float64)

def build_ignored_face_sets_from_faces(faces, num_vertices, neighbor_ring=1):
    vertex_faces = [set() for _ in range(num_vertices)]
    vertex_neighbors = build_vertex_neighbors_from_faces(faces, num_vertices)

    for face_id, face in enumerate(faces):
        for vertex_id in face:
            vertex_faces[int(vertex_id)].add(face_id)

    ignored = []
    for vertex_id in range(num_vertices):
        visited = {vertex_id}
        frontier = {vertex_id}
        for _ in range(int(neighbor_ring)):
            next_frontier = set()
            for current in frontier:
                next_frontier.update(vertex_neighbors[current])
            next_frontier -= visited
            visited.update(next_frontier)
            frontier = next_frontier

        ignored_faces = set()
        for current in visited:
            ignored_faces.update(vertex_faces[current])
        ignored.append(ignored_faces)

    return ignored

def detect_candidate_front_segment_collision(candidate_mesh, start, end, ignored_faces):
    segment = end - start
    target_dist = float(np.linalg.norm(segment))
    if target_dist < 1e-12:
        return None

    direction = segment / target_dist
    ray_start = max(target_dist * 1e-5, 1e-9)
    ray_end = max(target_dist * (1.0 - 1e-4), ray_start * 10.0)
    if ray_end <= ray_start:
        return None

    origins = np.array([start + direction * ray_start], dtype=np.float64)
    directions = np.array([direction], dtype=np.float64)
    locations, _, triangle_ids = candidate_mesh.ray.intersects_location(
        origins,
        directions,
        multiple_hits=True,
    )

    closest = None
    for location, triangle_id in zip(locations, triangle_ids):
        if int(triangle_id) in ignored_faces:
            continue
        hit_dist = float(np.dot(location - start, direction))
        if hit_dist <= ray_start or hit_dist >= ray_end:
            continue
        if closest is None or hit_dist < closest:
            closest = hit_dist

    return closest

def detect_candidate_front_segment_collisions_batch(
    candidate_mesh,
    base_points,
    candidate_points,
    ignored_face_sets,
    active_indices=None,
):
    segments = candidate_points - base_points
    target_dists = np.linalg.norm(segments, axis=1)
    valid = target_dists >= 1e-12

    directions = np.zeros_like(segments, dtype=np.float64)
    directions[valid] = segments[valid] / target_dists[valid, None]

    ray_starts = np.maximum(target_dists * 1e-5, 1e-9)
    ray_ends = np.maximum(target_dists * (1.0 - 1e-4), ray_starts * 10.0)
    valid &= ray_ends > ray_starts

    hit_dists = np.full(len(base_points), np.nan, dtype=np.float64)
    hit_triangle_ids = np.full(len(base_points), -1, dtype=np.int64)
    hit_points = np.full((len(base_points), 3), np.nan, dtype=np.float64)
    if not np.any(valid):
        return hit_dists, hit_triangle_ids, hit_points

    if active_indices is not None:
        active_mask = np.zeros(len(base_points), dtype=bool)
        active_mask[np.asarray(list(active_indices), dtype=np.int64)] = True
        valid &= active_mask
        if not np.any(valid):
            return hit_dists, hit_triangle_ids, hit_points

    valid_indices = np.nonzero(valid)[0]
    batch_size = max(1, int(getattr(MeshConfig, "HI_SHRINK_RAY_BATCH_SIZE", 2048)))

    for batch_start in range(0, len(valid_indices), batch_size):
        batch_indices = valid_indices[batch_start:batch_start + batch_size]
        origins = base_points[batch_indices] + directions[batch_indices] * ray_starts[batch_indices, None]
        ray_dirs = directions[batch_indices]

        locations, ray_ids, triangle_ids = candidate_mesh.ray.intersects_location(
            origins,
            ray_dirs,
            multiple_hits=True,
        )

        for location, ray_id, triangle_id in zip(locations, ray_ids, triangle_ids):
            vertex_id = int(batch_indices[int(ray_id)])
            if int(triangle_id) in ignored_face_sets[vertex_id]:
                continue

            hit_dist = float(np.dot(location - base_points[vertex_id], directions[vertex_id]))
            if hit_dist <= ray_starts[vertex_id] or hit_dist >= ray_ends[vertex_id]:
                continue

            if np.isnan(hit_dists[vertex_id]) or hit_dist < hit_dists[vertex_id]:
                hit_dists[vertex_id] = hit_dist
                hit_triangle_ids[vertex_id] = int(triangle_id)
                hit_points[vertex_id] = location

    return hit_dists, hit_triangle_ids, hit_points

def expand_active_vertices(active_vertices, vertex_neighbors):
    expanded = set(int(v) for v in active_vertices)
    for vertex_id in list(expanded):
        expanded.update(vertex_neighbors[vertex_id])
    return expanded

def append_hi_shrink_debug_csv(records):
    debug_path = getattr(MeshConfig, "HI_SHRINK_DEBUG_CSV", None)
    if not debug_path or not records:
        return

    debug_dir = os.path.dirname(debug_path)
    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)

    fieldnames = [
        "layer",
        "iteration",
        "local_vertex_id",
        "old_global_vertex_id",
        "new_global_vertex_id",
        "hit_triangle_id",
        "current_hi",
        "hit_dist",
        "hit_ratio",
        "new_hi",
        "shrink_ratio",
        "base_x",
        "base_y",
        "base_z",
        "candidate_x",
        "candidate_y",
        "candidate_z",
        "hit_x",
        "hit_y",
        "hit_z",
    ]

    file_exists = os.path.exists(debug_path)
    with open(debug_path, "a", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(records)

def shrink_candidate_front_by_self_intersection(
    base_points,
    candidate_points,
    directions,
    local_faces,
    current_thickness,
    active_indices=None,
    layer_idx=None,
    iteration_idx=None,
    local_old_indices=None,
    local_new_indices=None,
):
    if len(local_faces) == 0:
        return candidate_points, directions, 0, set()

    candidate_mesh = trimesh.Trimesh(
        vertices=candidate_points,
        faces=local_faces,
        process=False,
    )
    ignored_face_sets = build_ignored_face_sets_from_faces(local_faces, len(candidate_points), neighbor_ring=1)
    adjusted = candidate_points.copy()
    local_hi = np.linalg.norm(adjusted - base_points, axis=1)
    min_hi = max(float(current_thickness) * float(MeshConfig.HI_SHRINK_MIN_RATIO), 1e-12)
    safety = float(MeshConfig.HI_SHRINK_SAFETY_FACTOR)
    changed = 0

    hit_dists, hit_triangle_ids, hit_points = detect_candidate_front_segment_collisions_batch(
        candidate_mesh,
        base_points,
        candidate_points,
        ignored_face_sets,
        active_indices=active_indices,
    )

    changed_vertices = set()
    debug_records = []
    for vertex_id, hit_dist in enumerate(hit_dists):
        if np.isnan(hit_dist):
            continue

        current_dist = float(local_hi[vertex_id])
        if current_dist < 1e-12:
            continue

        new_hi = max(min_hi, safety * hit_dist)
        if new_hi >= current_dist - 1e-12:
            continue

        direction = directions[vertex_id]
        direction_norm = np.linalg.norm(direction)
        if direction_norm < 1e-12:
            base_point = base_points[vertex_id]
            candidate_point = candidate_points[vertex_id]
            direction = (candidate_point - base_point) / current_dist
        else:
            direction = direction / direction_norm

        adjusted[vertex_id] = base_points[vertex_id] + direction * new_hi
        changed += 1
        changed_vertices.add(vertex_id)
        if layer_idx is not None and iteration_idx is not None:
            hit_point = hit_points[vertex_id]
            debug_records.append({
                "layer": int(layer_idx) + 1,
                "iteration": int(iteration_idx) + 1,
                "local_vertex_id": int(vertex_id),
                "old_global_vertex_id": int(local_old_indices[vertex_id]) if local_old_indices is not None else -1,
                "new_global_vertex_id": int(local_new_indices[vertex_id]) if local_new_indices is not None else -1,
                "hit_triangle_id": int(hit_triangle_ids[vertex_id]),
                "current_hi": current_dist,
                "hit_dist": float(hit_dist),
                "hit_ratio": float(hit_dist / current_dist) if current_dist > 1e-12 else np.nan,
                "new_hi": float(new_hi),
                "shrink_ratio": float(new_hi / current_dist) if current_dist > 1e-12 else np.nan,
                "base_x": float(base_points[vertex_id][0]),
                "base_y": float(base_points[vertex_id][1]),
                "base_z": float(base_points[vertex_id][2]),
                "candidate_x": float(candidate_points[vertex_id][0]),
                "candidate_y": float(candidate_points[vertex_id][1]),
                "candidate_z": float(candidate_points[vertex_id][2]),
                "hit_x": float(hit_point[0]),
                "hit_y": float(hit_point[1]),
                "hit_z": float(hit_point[2]),
            })

    append_hi_shrink_debug_csv(debug_records)

    new_dirs = adjusted - base_points
    norms = np.linalg.norm(new_dirs, axis=1, keepdims=True)
    fallback = norms[:, 0] < 1e-12
    norms[fallback] = 1.0
    new_dirs = new_dirs / norms
    new_dirs[fallback] = directions[fallback]
    return adjusted, new_dirs, changed, changed_vertices

def shrink_candidate_front_by_contacts(base_points, candidate_points, directions, contact_data, current_thickness):
    if not contact_data:
        return candidate_points, directions, 0

    adjusted = candidate_points.copy()
    local_hi = np.linalg.norm(adjusted - base_points, axis=1)
    min_hi = max(float(current_thickness) * float(MeshConfig.HI_SHRINK_MIN_RATIO), 1e-12)
    safety = float(MeshConfig.HI_SHRINK_SAFETY_FACTOR)
    changed = set()

    for contact in contact_data:
        hit_point = _contact_point_to_numpy(contact)
        nearest = int(np.argmin(np.linalg.norm(adjusted - hit_point, axis=1)))
        direction = directions[nearest]
        direction_norm = np.linalg.norm(direction)
        if direction_norm < 1e-12:
            continue
        direction = direction / direction_norm
        hit_dist = float(np.dot(hit_point - base_points[nearest], direction))
        if hit_dist <= 1e-12:
            continue
        new_hi = max(min_hi, safety * hit_dist)
        if new_hi >= local_hi[nearest] - 1e-12:
            continue
        adjusted[nearest] = base_points[nearest] + direction * new_hi
        local_hi[nearest] = new_hi
        changed.add(nearest)

    new_dirs = adjusted - base_points
    norms = np.linalg.norm(new_dirs, axis=1, keepdims=True)
    fallback = norms[:, 0] < 1e-12
    norms[fallback] = 1.0
    new_dirs = new_dirs / norms
    new_dirs[fallback] = directions[fallback]
    return adjusted, new_dirs, len(changed)

def smooth_candidate_front_after_hi(base_points, candidate_points, directions, local_faces):
    if not MeshConfig.ENABLE_HI_SHRINK_NORMAL_SMOOTHING:
        return candidate_points, directions

    neighbors = build_vertex_neighbors_from_faces(local_faces, len(candidate_points))
    smoothed = candidate_points.copy()
    original_hi = np.linalg.norm(candidate_points - base_points, axis=1)
    factor = float(MeshConfig.HI_SMOOTHING_FACTOR)

    for _ in range(int(MeshConfig.HI_SMOOTHING_ITERS)):
        updated = smoothed.copy()
        for vertex_id, nbrs in enumerate(neighbors):
            if not nbrs:
                continue
            avg = np.mean(smoothed[list(nbrs)], axis=0)
            updated[vertex_id] = (1.0 - factor) * smoothed[vertex_id] + factor * avg

        if not MeshConfig.HI_SMOOTHING_CAN_CHANGE_HI:
            vectors = updated - base_points
            lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
            fallback = lengths[:, 0] < 1e-12
            lengths[fallback] = 1.0
            new_dirs = vectors / lengths
            new_dirs[fallback] = directions[fallback]
            updated = base_points + new_dirs * original_hi[:, None]

        smoothed = updated

    new_dirs = smoothed - base_points
    norms = np.linalg.norm(new_dirs, axis=1, keepdims=True)
    fallback = norms[:, 0] < 1e-12
    norms[fallback] = 1.0
    new_dirs = new_dirs / norms
    new_dirs[fallback] = directions[fallback]
    return smoothed, new_dirs

def generate_advancing_front_prism_mesh(model, base_mesh, inner_vertex_normals, *,
                                        targets=None, feature_mask=None, concave_alpha=None):
    """
    Generates a multi-layer prism mesh using an advancing front method,
    with dynamic layer control and advanced quality checks.
    """
    print("--- 按原始壁面顶点追踪参考法向，逐层生成网格 ---")

    all_points = list(base_mesh.vertices)
    wall_distance = WallDistance(base_mesh)
    # Global IDs change on each front. Each new point inherits its original wall ID.
    source_by_id = {i: i for i in range(len(all_points))}
    layer_stats = []
    # 【新增】用于记录每个点的生长方向向量，初始点的向量设为对应的法向量或0
    all_vectors = [np.zeros(3) for _ in range(len(all_points))]
    
    generated_prisms = []
    
    # Preserve the component orientations determined from the input WEDGE pairs.
    
    # Initialize the advancing front and the max layer controls
    #outer_boundary_faces = {tuple(sorted(face)) for face in base_mesh.faces}
    outer_boundary_faces = {tuple(face) for face in base_mesh.faces}
    face_max_layers = {face: MeshConfig.NUM_LAYERS for face in outer_boundary_faces}

    current_thickness = MeshConfig.FIRST_LAYER_THICKNESS

    # ====================================================================
    # [新增] 初始化 Trimesh 动态碰撞管理器 (用于全局防穿模检测)
    # ====================================================================
    if False:
        collision_manager = trimesh.collision.CollisionManager()
        # 将最内层的基准物面加入碰撞管理器，作为绝对不可逾越的“静态障碍物”
        collision_manager.add_object('base_mesh', base_mesh)
        historical_fronts = []  # 用于记录历史前沿，防止网格回旋穿模
        collision_enabled = bool(MeshConfig.ENABLE_COLLISION_HI_SHRINK)
        print("  - [Init] Trimesh 碰撞管理器初始化成功 (FCL backend active).")
    if False:
        print("  - [警告] 未检测到 python-fcl，碰撞检测不可用！请运行 pip install python-fcl")
        collision_enabled = False
    # ====================================================================

    collision_enabled = bool(MeshConfig.ENABLE_COLLISION_HI_SHRINK)
    if collision_enabled:
        print("  - [Init] Current-layer self-intersection hi shrink is enabled.")

    for layer_idx in range(MeshConfig.NUM_LAYERS):
        if not outer_boundary_faces:
            print(f"  - 前沿已消失，在第 {layer_idx + 1} 层提前终止。")
            break

        print(f"  - 推进第 {layer_idx + 1}/{MeshConfig.NUM_LAYERS} 层... (前沿面数: {len(outer_boundary_faces)})")

        # # ... (前面的代码不变) ...
        boundary_point_indices = sorted(list(set(idx for face in outer_boundary_faces for idx in face)))
        boundary_points_coords = np.array([all_points[i] for i in boundary_point_indices])
        
        # 1. 原始预测方向
        origins = np.array([source_by_id[i] for i in boundary_point_indices])
        distance = (np.zeros(len(origins), dtype=np.float32) if layer_idx == 0
                    else wall_distance(boundary_points_coords))
        direction_vecs, field_debug = evaluate_pinn_field_3d(
            model, boundary_points_coords, inner_vertex_normals[origins], distance
        )
        print(
            "    - Field debug: "
            f"|net| mean={field_debug['network_norm'].mean():.4e}, "
            f"min={field_debug['network_norm'].min():.4e}, "
            f"max={field_debug['network_norm'].max():.4e}, "
            f"ratio mean={field_debug['effective_ratio'].mean():.4e}, "
            f"min={field_debug['effective_ratio'].min():.4e}, "
            f"max={field_debug['effective_ratio'].max():.4e}"
        )
        # 先做一次归一化
        direction_vecs = direction_vecs / (np.linalg.norm(direction_vecs, axis=1)[:, None] + 1e-9)
        
        # Compare directions before optional postprocessing. The target is a
        # reference chord, not a known ground truth for every intermediate layer.
        if targets is not None:
            dot = np.einsum("ij,ij->i", direction_vecs, targets[origins])
            angle = np.rad2deg(np.arccos(np.clip(dot, -1, 1)))
            groups = [("all", slice(None)), ("feature", feature_mask[origins])]
            if concave_alpha is not None:
                a = concave_alpha[origins]
                groups.extend([("concave_core", a == 1), ("concave_transition", (a > 0) & (a < 1))])
            for name, subset in groups:
                if angle[subset].size:
                    layer_stats.append([layer_idx + 1, name, angle[subset].size,
                                        np.median(field_debug["effective_ratio"][subset]),
                                        np.median(angle[subset]), np.percentile(angle[subset], 95)])

        ENABLE_SMOOTHING = False
# === 可选的平滑操作 ===
        if ENABLE_SMOOTHING:
            # === 方向向量拉普拉斯平滑 (Laplacian Smoothing) ===
            # 目的：防止相邻向量交叉（剪刀差），解决第4-5层出现的打结问题
            global_to_local = {g_idx: l_idx for l_idx, g_idx in enumerate(boundary_point_indices)}
            local_faces = []
            for face in outer_boundary_faces:
                local_faces.append([global_to_local[idx] for idx in face])
            
            front_mesh = trimesh.Trimesh(vertices=boundary_points_coords, faces=local_faces, process=False)
            
            smooth_iters = 2
            smooth_factor = 0.5 # 0.0=不平滑, 1.0=完全平均
            smoothed_dirs = direction_vecs.copy()
            neighbors = front_mesh.vertex_neighbors
            
            for _ in range(smooth_iters):
                temp_dirs = smoothed_dirs.copy()
                for i in range(len(boundary_points_coords)):
                    n_indices = neighbors[i]
                    if len(n_indices) > 0:
                        avg_neighbor_dir = np.mean(temp_dirs[n_indices], axis=0)
                        new_dir = (1 - smooth_factor) * temp_dirs[i] + smooth_factor * avg_neighbor_dir
                        smoothed_dirs[i] = new_dir / (np.linalg.norm(new_dir) + 1e-9)
            
            # 用平滑后的方向覆盖原始方向
            direction_vecs = smoothed_dirs
        # ========================================================
        
        # 【记录】建立 global_idx 到当前层平滑后向量的映射，方便后面同步到 all_vectors
        idx_to_smoothed_vec = {g_idx: vec for g_idx, vec in zip(boundary_point_indices, direction_vecs)}

        # Map old point indices to their new coordinates
        new_points_coords = boundary_points_coords + direction_vecs * current_thickness
        old_idx_to_new_coords = {old_idx: new_coord for old_idx, new_coord in zip(boundary_point_indices, new_points_coords)}

        valid_prisms_this_layer = []
        newly_stopped_faces = set()
        faces_to_process = list(outer_boundary_faces)
        
        # --- Check each face on the front for growth ---
        for base_face in faces_to_process:
            # 1. Check if the face has reached its maximum allowed layer
            if layer_idx >= face_max_layers[base_face]:
                continue # Skip growth for this face

            p0_idx, p1_idx, p2_idx = base_face
            p0, p1, p2 = all_points[p0_idx], all_points[p1_idx], all_points[p2_idx]
            p3_new, p4_new, p5_new = old_idx_to_new_coords[p0_idx], old_idx_to_new_coords[p1_idx], old_idx_to_new_coords[p2_idx]

            # 2. Perform both validity and quality checks
            tolerance_ratio=0.1 #表示允许 10% 的雅可比容差容纳马鞍面扭曲
            is_valid,error_info = is_prism_valid_twostage(p0, p1, p2, p3_new, p4_new, p5_new, tolerance_ratio)
            
            # 【注意】我们删除了 check_prism_top_face_quality，因为它对 PINN 场过于严苛且不科学
            
            #相交检测debug用
            is_valid = True

            if is_valid:
                valid_prisms_this_layer.append({
                    'base_indices': base_face,
                    'new_coords': (p3_new, p4_new, p5_new)
                })
            else:
                # If check fails, this face stops growing
                newly_stopped_faces.add(base_face)

                # 【新增】打印或收集错误日志
                # 为了防止控制台被刷屏，你可以加上限制：只在某几层打印，或者写入文件
                print(f"\n[Debug] 面 {base_face} 停止生长:")
                
                print(f"  - 顶点 ID: p0_idx={p0_idx}, p1_idx={p1_idx}, p2_idx={p2_idx}")
                print(f"      p0 = [{p0[0]:.6f}, {p0[1]:.6f}, {p0[2]:.6f}]")
                print(f"      p1 = [{p1[0]:.6f}, {p1[1]:.6f}, {p1[2]:.6f}]")
                print(f"      p2 = [{p2[0]:.6f}, {p2[1]:.6f}, {p2[2]:.6f}]")

                print(error_info)
#======================================对应老版本质量检测====================================
            # is_valid = is_prism_valid(p0, p1, p2, p3_new, p4_new, p5_new)
            # # is_quality_ok = check_prism_top_face_quality(p0, p1, p2, p3_new, p4_new, p5_new)

            # if is_valid :
            #     valid_prisms_this_layer.append({
            #         'base_indices': base_face,
            #         'new_coords': (p3_new, p4_new, p5_new)
            #     })
            # else:
            #     # If either check fails, this face stops growing
            #     newly_stopped_faces.add(base_face)
            #     print(f"\n[拦截警告] 发现非法三棱柱 (体积为负或严重退化)!")
            #     print(f"  - 顶点 ID: p0_idx={p0_idx}, p1_idx={p1_idx}, p2_idx={p2_idx}")
            #     print(f"      p0 = [{p0[0]:.6f}, {p0[1]:.6f}, {p0[2]:.6f}]")
            #     print(f"      p1 = [{p1[0]:.6f}, {p1[1]:.6f}, {p1[2]:.6f}]")
            #     print(f"      p2 = [{p2[0]:.6f}, {p2[1]:.6f}, {p2[2]:.6f}]")

            #     print(f"      p3 = [{p3_new[0]:.6f}, {p3_new[1]:.6f}, {p3_new[2]:.6f}]")
            #     print(f"      p4 = [{p4_new[0]:.6f}, {p4_new[1]:.6f}, {p4_new[2]:.6f}]")
            #     print(f"      p5 = [{p5_new[0]:.6f}, {p5_new[1]:.6f}, {p5_new[2]:.6f}]")
#==========================================================================================

        if newly_stopped_faces:
            print(f"    - {len(newly_stopped_faces)} 个面因质量不佳或翻转而停止生长。")
            # --- Propagate stopping condition to neighbors ---
            vertex_to_face_map = defaultdict(set)
            for face in faces_to_process:
                for vertex_idx in face:
                    vertex_to_face_map[vertex_idx].add(face)

            for stopped_face in newly_stopped_faces:
                for vertex_idx in stopped_face:
                    # Find all neighbors sharing this vertex
                    for neighbor_face in vertex_to_face_map[vertex_idx]:
                        if neighbor_face != stopped_face:
                            # Update neighbor's max layer to ensure smooth transition
                            new_max = layer_idx + 2
                            face_max_layers[neighbor_face] = min(face_max_layers[neighbor_face], new_max)

        if not valid_prisms_this_layer:
            print("  - 警告: 本层没有生成任何有效的候选三棱柱，终止推进。")
            break

        # --- 使用临时变量构建下一层前沿，为相交检测做准备 ---
        old_idx_to_new_idx_map = {}
        next_outer_boundary_faces = set()
        next_face_max_layers = {}

        # 临时存储新生成的点和拓扑，一旦发生全局相交，就丢弃它们
        temp_all_points = list(all_points)
        temp_all_vectors = list(all_vectors) # 【新增】同步临时向量列表
        temp_generated_prisms = []

        for prism_info in valid_prisms_this_layer:
            base_p_indices = prism_info['base_indices']
            new_p_indices = [0, 0, 0]
            
            for i in range(3):
                old_idx = base_p_indices[i]
                if old_idx not in old_idx_to_new_idx_map:
                    old_idx_to_new_idx_map[old_idx] = len(temp_all_points)
                    temp_all_points.append(prism_info['new_coords'][i])
                    # 【记录】将产生该新点的生长方向存入对应的向量列表位置
                    temp_all_vectors.append(idx_to_smoothed_vec[old_idx])
                new_p_indices[i] = old_idx_to_new_idx_map[old_idx]
            
            temp_generated_prisms.append(tuple(base_p_indices) + tuple(new_p_indices))
            
            #new_face = tuple(sorted(new_p_indices))
            new_face = tuple(new_p_indices)
            next_outer_boundary_faces.add(new_face)
            # The new face inherits the max layer property from its base face
            next_face_max_layers[new_face] = face_max_layers[base_p_indices]

        is_collision = False
       
        if False and collision_enabled:
            try:
                # 1. 提取当前这一层即将生成的新前沿表面网格
                # process=True 极其重要，自动清理未引用的旧顶点，只保留纯净外壳
                new_front_mesh = trimesh.Trimesh(
                    vertices=np.array(temp_all_points), 
                    faces=list(next_outer_boundary_faces), 
                    process=True 
                )
                
                # 2. 全局穿模检测：新前沿是否撞上了基准面或之前的固化层
                # in_collision_single 会在内部利用 FCL / 甚至 Embree 做极速的面-面求交
                collision_result = collision_manager.in_collision_single(new_front_mesh, return_names=True, return_data = True)

                is_hit = collision_result[0]
                
                if is_hit:
                    hit_names = collision_result[1]
                    contact_data = collision_result[2] # 包含所有碰撞点信息的列表
                    
                    print(f"\n=======================================================")
                    print(f"  -> [穿模拦截] 第 {layer_idx + 1} 层 (层厚 {current_thickness:.6f}) 发生严重穿透！")
                    print(f"  -> [碰撞对象]: {hit_names}")
                    
                    # 提取并打印出具体的碰撞 3D 坐标！
                    print(f"  -> [碰撞坐标 (选取前3个)]:")
                    for i, contact in enumerate(contact_data[:3]):
                        pt = contact.point
                        print(f"       点 {i+1}: X={pt[0]:.6f}, Y={pt[1]:.6f}, Z={pt[2]:.6f}")
                    print(f"=======================================================\n")
                    
                    is_collision = True
                
                # 3. 动态更新碰撞环境 (解决推进过程中的“回旋穿插”与“打结”)
                if not is_collision:
                    # 将当前合法的前沿保存到历史记录中
                    historical_fronts.append(new_front_mesh)
                    
                    # 核心技巧：不能将上一层 (layer-1) 加入碰撞器，因为物理上共享顶点会误报。
                    # 但我们将 上上一层 (layer-2) 加入碰撞器！
                    # 这样一旦网格发生局部卷曲或大范围折叠，必定会撞上 layer-2 并被拦截！
                    if layer_idx >= 2:
                        safe_old_front = historical_fronts[layer_idx - 2]
                        collision_manager.add_object(f'front_layer_{layer_idx-2}', safe_old_front)
                        
            except Exception as e:
                print(f"    - Trimesh 相交检测异常跳过: {e}")

        # 触发拦截
        if collision_enabled:
            try:
                local_old_indices = list(old_idx_to_new_idx_map.keys())
                local_new_indices = [old_idx_to_new_idx_map[idx] for idx in local_old_indices]
                local_new_to_local = {new_idx: local_idx for local_idx, new_idx in enumerate(local_new_indices)}
                local_faces = [
                    [local_new_to_local[idx] for idx in face]
                    for face in next_outer_boundary_faces
                    if all(idx in local_new_to_local for idx in face)
                ]
                local_vertex_neighbors = build_vertex_neighbors_from_faces(local_faces, len(local_new_indices))
                active_vertices = None
                is_collision = True

                for hi_iter in range(int(MeshConfig.HI_SHRINK_MAX_ITERATIONS)):
                    base_points_local = np.array([all_points[idx] for idx in local_old_indices], dtype=np.float64)
                    candidate_points_local = np.array([temp_all_points[idx] for idx in local_new_indices], dtype=np.float64)
                    directions_local = np.array([temp_all_vectors[idx] for idx in local_new_indices], dtype=np.float64)

                    candidate_points_local, directions_local, changed_count, changed_vertices = shrink_candidate_front_by_self_intersection(
                        base_points_local,
                        candidate_points_local,
                        directions_local,
                        local_faces,
                        current_thickness,
                        active_indices=active_vertices if getattr(MeshConfig, "HI_SHRINK_USE_ACTIVE_SET", True) else None,
                        layer_idx=layer_idx,
                        iteration_idx=hi_iter,
                        local_old_indices=local_old_indices,
                        local_new_indices=local_new_indices,
                    )

                    if changed_count == 0:
                        is_collision = False
                        print(f"  -> [Self-Intersection] Layer {layer_idx + 1}: no current-layer segment hits.")
                        break

                    candidate_points_local, directions_local = smooth_candidate_front_after_hi(
                        base_points_local,
                        candidate_points_local,
                        directions_local,
                        local_faces,
                    )

                    for local_idx, new_idx in enumerate(local_new_indices):
                        temp_all_points[new_idx] = candidate_points_local[local_idx]
                        temp_all_vectors[new_idx] = directions_local[local_idx]

                    active_vertices = changed_vertices
                    if MeshConfig.ENABLE_HI_SHRINK_NORMAL_SMOOTHING:
                        active_vertices = expand_active_vertices(active_vertices, local_vertex_neighbors)

                    print(
                        f"  -> [Self-Intersection] Iter {hi_iter + 1}: "
                        f"reduced local hi for {changed_count} vertices; "
                        f"next active rays = {len(active_vertices)}."
                    )

                if is_collision:
                    base_points_local = np.array([all_points[idx] for idx in local_old_indices], dtype=np.float64)
                    candidate_points_local = np.array([temp_all_points[idx] for idx in local_new_indices], dtype=np.float64)
                    directions_local = np.array([temp_all_vectors[idx] for idx in local_new_indices], dtype=np.float64)
                    _, _, remaining_hits, _ = shrink_candidate_front_by_self_intersection(
                        base_points_local,
                        candidate_points_local,
                        directions_local,
                        local_faces,
                        current_thickness,
                    )
                    if remaining_hits == 0:
                        is_collision = False
                        print("  -> [Self-Intersection] Final recheck passed; continue advancing.")

                if is_collision:
                    print(
                        "  -> [Self-Intersection] Max iterations reached; "
                        "remaining hits are kept and advancing continues."
                    )
                    is_collision = False

            except Exception as e:
                print(f"    - Current-layer self-intersection check failed, skip hi shrink: {e}")
                is_collision = False

        if is_collision:
            print(f"  -> [操作] 取消该层生成并提前中断。最终停留在第 {layer_idx} 层。")
            break

        # === 相交检测通过，正式将临时变量应用到全局网格中 ===
        source_by_id = {new: source_by_id[old] for old, new in old_idx_to_new_idx_map.items()}
        all_points = temp_all_points
        all_vectors = temp_all_vectors # 【新增】同步更新全局向量列表
        generated_prisms.extend(temp_generated_prisms)
        outer_boundary_faces = next_outer_boundary_faces
        face_max_layers = next_face_max_layers
        
        current_thickness *= MeshConfig.GROWTH_RATE

    if layer_stats:
        with open("layer_direction.csv", "w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["layer", "group", "vertices", "ratio_median",
                             "angle_to_guide_median_deg", "angle_to_guide_p95_deg"])
            writer.writerows(layer_stats)
    return np.array(all_points), generated_prisms, np.array(all_vectors), outer_boundary_faces

# --- END OF MODIFICATION ---

def save_mesh_as_vtk(points_np, prisms_list, vectors_np, base_faces, output_filename):
    print(f"\n--- 正在将生成的网格及向量场保存到 {output_filename} ---")
    grid = vtk.vtkUnstructuredGrid()
    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(numpy_to_vtk(points_np, deep=True))
    grid.SetPoints(vtk_points)

    # 【新增】创建一个数组来保存标签 (Patch_ID)
    patch_ids = vtk.vtkIntArray()
    patch_ids.SetName("Patch_ID")

    # ==========================================
    # 1. 首先写入物面 (2D 三角形)，并打上 Wall 标签 (ID = 1)
    # ==========================================
    # for face in base_faces:
    #     tri = vtk.vtkTriangle()
    #     tri.GetPointIds().SetId(0, face[0])
    #     tri.GetPointIds().SetId(1, face[1])
    #     tri.GetPointIds().SetId(2, face[2])
    #     grid.InsertNextCell(tri.GetCellType(), tri.GetPointIds())
    #     patch_ids.InsertNextValue(1)  # 1 代表 Wall (物理边界)

    # ==========================================
    # 2. 接着写入体网格 (3D 三棱柱)，打上 Fluid 标签 (ID = 0)
    # ==========================================
    for prism_indices in prisms_list:
        prism = vtk.vtkWedge()
        p_ids = prism.GetPointIds()
        # 写入三棱柱的 6 个顶点
        for i in range(6): 
            p_ids.SetId(i, prism_indices[i])
        grid.InsertNextCell(prism.GetCellType(), p_ids)
        patch_ids.InsertNextValue(0)  # 0 代表 Fluid (流体域内部)

    # 将生长方向向量保存为 PointData
    # vtk_vectors = numpy_to_vtk(vectors_np, deep=True)
    # vtk_vectors.SetName("GrowthDirections")
    # grid.GetPointData().SetVectors(vtk_vectors)
        
    # 【新增】将标签数组应用到网格的单元数据 (CellData) 中
    # grid.GetCellData().AddArray(patch_ids)
    # grid.GetCellData().SetActiveScalars("Patch_ID")  # 默认使用该标签着色

    writer = vtk.vtkUnstructuredGridWriter()
    writer.SetFileName(output_filename)
    writer.SetInputData(grid)
    writer.Write()
    print(f"  - 保存成功！网格包含 {grid.GetNumberOfPoints()} 个点和 {grid.GetNumberOfCells()} 个单元 (包含物面和流体域)。")

def save_surface_as_vtk(points_np, faces_list, output_filename):
    """
    专门用于保存最外层的前沿面网格为 VTK 格式
    """
    print(f"--- 正在保存最外层表面至 {output_filename} ---")
    grid = vtk.vtkPolyData()
    
    # 设置顶点
    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(numpy_to_vtk(points_np, deep=True))
    grid.SetPoints(vtk_points)

    # 设置面 (三角形)
    vtk_cells = vtk.vtkCellArray()
    for f in faces_list:
        triangle = vtk.vtkTriangle()
        triangle.GetPointIds().SetId(0, f[0])
        triangle.GetPointIds().SetId(1, f[1])
        triangle.GetPointIds().SetId(2, f[2])
        vtk_cells.InsertNextCell(triangle)
    
    grid.SetPolys(vtk_cells)

    # 写入文件
    writer = vtk.vtkPolyDataWriter()
    writer.SetFileName(output_filename)
    writer.SetInputData(grid)
    writer.Write()
    print(f"  - 表面保存成功！包含 {len(faces_list)} 个三角面片。")

# --- Main Execution ---
if __name__ == "__main__":
    print(f"Using device: {General.DEVICE}")

    # 1. [修改] 动态路径选择逻辑
    if PINNConfig.MODEL_TYPE == "HashGrid":
        print("[System] 模式: HashGrid (Instant NGP)")
        model_save_path = Files.MODEL_SAVE_HASH
        geo_save_path = Files.GEOMETRY_SAVE_HASH
        mesh_save_path = Files.FINAL_PRISM_MESH_HASH
        print(f"此次使用参数为HASH_RES={PINNConfig.HASH_MAX_RES}")
    else:
        print("[System] 模式: MLP (Baseline)")
        model_save_path = Files.MODEL_SAVE
        geo_save_path = Files.GEOMETRY_SAVE
        mesh_save_path = Files.FINAL_PRISM_MESH
    
    try:
        # 1. Load pretrained model and geometry
        print(f"--- 正在加载预训练模型和几何数据 ---")
        data = np.load(geo_save_path, allow_pickle=False)
        if 'direction_version' not in data or int(data['direction_version']) != 6 or int(data['target_layers']) != MeshConfig.NUM_LAYERS:
            raise ValueError("V9 requires matching target layers and optimized_v9 geometry.")
        base_surface_mesh = trimesh.Trimesh(vertices=data['inner_vertices'], faces=data['inner_faces'], process=False)
        reference = data['reference_directions']
        center, scale = data['center'], data['scale']
        print(f"  - 从 '{geo_save_path}' 加载几何数据成功。")
        
        # 3. [修改] 初始化模型结构
        if PINNConfig.MODEL_TYPE == "HashGrid":
            # 注意: SmoothHashPINN 需要场景边界 bounds_min/max
            # 由于生成代码没有重新读取外边界，我们使用内边界加一个较大的余量来估算
            # 确保 HashGrid 的空间覆盖了整个可能的网格生成区域
            # (在归一化空间中，Mesh 通常位于 [-0.5, 0.5] 或 [-1, 1] 附近)
            print("  - [Init] 初始化 SmoothHashPINN...")
            b_min = data['inner_vertices'].min(0) - 2.0
            b_max = data['inner_vertices'].max(0) + 2.0
            model = SmoothHashPINN(b_min, b_max, PINNConfig).to(General.DEVICE)
        else:
            print("  - [Init] 初始化标准 PINN...")
            raise ValueError("Use --variant baseline for MLP")

        model.load_state_dict(torch.load(model_save_path, map_location=General.DEVICE))
        model.eval()
        print(f"  - 从 '{model_save_path}' 加载模型权重成功。")

        # 2. Generate prism mesh
        # 【修改】接收新增的向量返回值
        all_points_np, generated_prisms, all_vectors_np, last_front_faces = generate_advancing_front_prism_mesh(
            model=model,
            base_mesh=base_surface_mesh,
            inner_vertex_normals=reference, concave_alpha=data['concave_alpha'],
            targets=data['target_directions'], feature_mask=data['feature_mask']
        )

    # 3. Save final mesh
        if generated_prisms:
            all_points_original_scale = all_points_np
            
            save_mesh_as_vtk(
                points_np=all_points_original_scale,
                prisms_list=generated_prisms,
                vectors_np=all_vectors_np,
                base_faces=base_surface_mesh.faces,  # <--- 【新增】：将物理基础面传给保存函数
                output_filename=mesh_save_path
            )
            
            # === [新增部分] 保存最外层边界的面网格 ===
            print(f"\n--- 正在提取并保存最外层边界层表面 ---")
            
            outer_surface_path = mesh_save_path.replace('.vtk', '_outer_surface.vtk')
            save_surface_as_vtk(
                points_np=all_points_np,
                faces_list=list(last_front_faces),
                output_filename=outer_surface_path
            )
            print(f"  - 最外层表面已保存至: {outer_surface_path}")

            metrics = evaluate_mesh_quality(all_points_np, generated_prisms, return_all=True)
            # 【修改点】不要在这里画图了，直接把数据存下来！
            np.save("ortho_qualities.npy", metrics["orthogonal_quality"])
            np.save("skewnesses.npy", metrics["skewness"])
            for name, filename in METRIC_FILES.items():
                np.save(filename, metrics[name])
            summary = {"cell_count": len(generated_prisms),
                       "inverted_cell_count": int(np.count_nonzero(metrics["inverted"])),
                       "metrics": {}}
            for name, values in metrics.items():
                if name == "inverted":
                    continue
                finite = values[np.isfinite(values)]
                summary["metrics"][name] = {
                    "nonfinite_count": int(values.size - finite.size),
                    "min": float(finite.min()) if finite.size else None,
                    "mean": float(finite.mean()) if finite.size else None,
                    "max": float(finite.max()) if finite.size else None,
                }
            with open("mesh_quality_summary.json", "w", encoding="utf-8") as stream:
                json.dump(summary, stream, indent=2, allow_nan=False)
            print("  - 质量数据已成功保存为 .npy 文件！")
            steps = MeshConfig.FIRST_LAYER_THICKNESS * MeshConfig.GROWTH_RATE**np.arange(MeshConfig.NUM_LAYERS)
            report_layers(all_points_np, generated_prisms, metrics["inverted"],
                          data, MeshConfig.FIRST_LAYER_THICKNESS * np.sum(MeshConfig.GROWTH_RATE**np.arange(MeshConfig.REFERENCE_LAYERS)), "concave_check.csv")
            report_fans(all_points_np, generated_prisms, metrics["inverted"],
                        data, steps, Path(mesh_save_path).parent)
        else:
            print("\n错误: 未能生成任何三棱柱单元，不保存文件。")

        print(f"\n成功! 网格生成完毕，已保存到: '{mesh_save_path}'")

    except FileNotFoundError:
        raise
    except Exception as e:
        import traceback
        print(f"\n发生意外错误: {e}")
        traceback.print_exc()
        raise
