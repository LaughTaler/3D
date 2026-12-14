import json
import os
import time
import csv
import sys
from pathlib import Path

import numpy as np
import trimesh
import vtk
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prism_quality import METRIC_FILES, evaluate_prism_quality_chunk, print_quality_summary


# =============================================================================
# User configuration
# =============================================================================
CONFIG = {
    # Input VTK surface mesh. Unstructured inputs are accepted; their surface is
    # extracted and triangulated first.
    "input_file": "E:/ProjectCode/codePY/mesh_model_train/3d/finalvtk/Plane001_update_cf_rmbox.pls.vtk",

    # Outputs are written in this folder by default.
    "output_prism_mesh": "normal_advancing_prism_mesh.vtk",
    "output_outer_surface": "normal_advancing_prism_mesh_outer_surface.vtk",
    "ortho_quality_output": "ortho_qualities.npy",
    "skewness_output": "skewnesses.npy",
    "extra_quality_outputs": METRIC_FILES,
    "normalization_output": "normal_advancing_scale.json",

    # Normalize by axis-aligned bounding-box center and diagonal before
    # advancing. The growth parameters below are interpreted in normalized
    # coordinates.
    "normalize_by_bbox": True,

    # Same advancing-front style controls as generate_mesh_3d.py.
    "num_layers": 25,
    "first_layer_thickness": 0.00005,
    "growth_rate": 1.15,

    # Normal computation follows preprocess.py: area-weighted vertex normals,
    # optionally smoothed by neighbor averaging.
    "smooth_iters": 3,
    "flip_normals": False,

    # Prism validity check. generate_mesh_3d.py currently computes this check
    # but effectively lets all candidates pass; keep this False to match that
    # behavior. Set True if you want invalid prisms to stop growing.
    "enforce_prism_validity": False,
    "validity_tolerance_ratio": 0.10,

    # Save VTK as binary.
    "binary_output": True,

    # Optional current-layer self-intersection hi correction. Disabled by
    # default so the original normal-advancing behavior is preserved.
    "enable_collision_hi_shrink": True,
    "enable_hi_shrink_normal_smoothing": False,
    "hi_smoothing_can_change_hi": False,
    "hi_shrink_max_iterations": 4,
    "hi_shrink_safety_factor": 0.85,
    "hi_shrink_min_ratio": 0.05,
    "hi_smoothing_iters": 1,
    "hi_smoothing_factor": 0.20,
    "hi_shrink_ray_batch_size": 512,
    "hi_shrink_use_active_set": True,
    "hi_shrink_ignore_neighbor_ring": 1,
    "hi_shrink_debug_csv": "normal_advancing_hi_shrink_debug.csv",
}
# =============================================================================


def resolve_output_path(path):
    if os.path.isabs(path):
        return path
    return os.path.join(os.path.dirname(__file__), path)


def normalize_points_by_bbox(points):
    bbox_min = points.min(axis=0)
    bbox_max = points.max(axis=0)
    center = 0.5 * (bbox_min + bbox_max)
    scale = float(np.linalg.norm(bbox_max - bbox_min))
    if scale < 1e-12:
        raise ValueError("Input surface has near-zero bounding-box diagonal.")

    normalized = (points - center) / scale
    print("Bounding-box normalization:")
    print(f"  bbox_min: {bbox_min.tolist()}")
    print(f"  bbox_max: {bbox_max.tolist()}")
    print(f"  center:   {center.tolist()}")
    print(f"  scale:    {scale:.12g}")
    return normalized, center, scale


def save_normalization_metadata(path, center, scale):
    metadata = {
        "center": [float(v) for v in center],
        "scale": float(scale),
        "restore_formula": "original = normalized * scale + center",
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved normalization metadata: {path}")


def load_vtk_surface(filepath):
    if not os.path.exists(filepath):
        raise FileNotFoundError(filepath)

    print(f"Reading input: {filepath}")
    reader = vtk.vtkDataSetReader()
    reader.SetFileName(filepath)
    reader.Update()

    geometry_filter = vtk.vtkGeometryFilter()
    geometry_filter.SetInputData(reader.GetOutput())
    geometry_filter.Update()

    triangle_filter = vtk.vtkTriangleFilter()
    triangle_filter.SetInputData(geometry_filter.GetOutput())
    triangle_filter.Update()

    clean_filter = vtk.vtkCleanPolyData()
    clean_filter.SetInputData(triangle_filter.GetOutput())
    clean_filter.Update()

    return clean_filter.GetOutput()


def get_triangles_from_polydata(polydata):
    cells = vtk_to_numpy(polydata.GetPolys().GetData())
    try:
        return cells.reshape(-1, 4)[:, 1:].astype(np.int64)
    except ValueError:
        triangles = []
        idx = 0
        while idx < len(cells):
            n = int(cells[idx])
            if n == 3:
                triangles.append(cells[idx + 1: idx + 4])
            idx += n + 1
        return np.asarray(triangles, dtype=np.int64)


def compute_area_weighted_normals(points, triangles, flip=False):
    print("Computing area-weighted vertex normals...")
    normals = np.zeros_like(points, dtype=np.float64)

    p0 = points[triangles[:, 0]]
    p1 = points[triangles[:, 1]]
    p2 = points[triangles[:, 2]]
    face_weighted_normals = np.cross(p1 - p0, p2 - p0)

    np.add.at(normals, triangles[:, 0], face_weighted_normals)
    np.add.at(normals, triangles[:, 1], face_weighted_normals)
    np.add.at(normals, triangles[:, 2], face_weighted_normals)

    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    normals /= norms

    if flip:
        normals *= -1.0
    return normals


def smooth_vertex_normals(normals, triangles, iterations):
    if iterations <= 0:
        return normals

    print(f"Smoothing vertex normals: iterations={iterations}")
    smoothed = normals.copy()
    for i in range(iterations):
        neighbor_sum = np.zeros_like(smoothed)

        np.add.at(neighbor_sum, triangles[:, 0], smoothed[triangles[:, 1]])
        np.add.at(neighbor_sum, triangles[:, 0], smoothed[triangles[:, 2]])
        np.add.at(neighbor_sum, triangles[:, 1], smoothed[triangles[:, 0]])
        np.add.at(neighbor_sum, triangles[:, 1], smoothed[triangles[:, 2]])
        np.add.at(neighbor_sum, triangles[:, 2], smoothed[triangles[:, 0]])
        np.add.at(neighbor_sum, triangles[:, 2], smoothed[triangles[:, 1]])

        smoothed = smoothed + 0.5 * neighbor_sum
        norms = np.linalg.norm(smoothed, axis=1, keepdims=True)
        norms[norms < 1e-12] = 1.0
        smoothed /= norms
        print(f"  finished smoothing pass {i + 1}")
    return smoothed


def check_tet_volume(p0, p1, p2, p3):
    return float(np.dot(p3 - p0, np.cross(p1 - p0, p2 - p0)))


def is_prism_valid_twostage(p0, p1, p2, p3, p4, p5, tolerance_ratio=0.10):
    base_normal = np.cross(p1 - p0, p2 - p0)
    top_normal = np.cross(p4 - p3, p5 - p3)
    n_base = base_normal / (np.linalg.norm(base_normal) + 1e-15)
    n_top = top_normal / (np.linalg.norm(top_normal) + 1e-15)
    dot_prod = float(np.dot(n_base, n_top))
    if dot_prod < -0.05:
        return False, f"macro top/base flip, dot={dot_prod:.6g}"

    vol1 = check_tet_volume(p0, p1, p2, p5)
    vol2 = check_tet_volume(p0, p1, p5, p4)
    vol3 = check_tet_volume(p0, p4, p5, p3)
    total_vol = vol1 + vol2 + vol3
    tol = abs(total_vol) * tolerance_ratio

    if total_vol < -1e-15:
        return False, f"negative total prism volume, total={total_vol:.6e}"

    if vol1 < -tol or vol2 < -tol or vol3 < -tol:
        return False, (
            f"local tetra volume failure, "
            f"vol1={vol1:.6e}, vol2={vol2:.6e}, vol3={vol3:.6e}, tol={tol:.6e}"
        )

    return True, None


def build_vertex_neighbors_from_faces(faces, num_vertices):
    neighbors = [set() for _ in range(num_vertices)]
    for face in faces:
        a, b, c = [int(v) for v in face]
        neighbors[a].update((b, c))
        neighbors[b].update((a, c))
        neighbors[c].update((a, b))
    return neighbors


def build_ignored_face_sets_from_faces(faces, num_vertices, neighbor_ring):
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


def detect_candidate_front_segment_collisions_batch(
    candidate_mesh,
    base_points,
    candidate_points,
    ignored_face_sets,
    cfg,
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
    batch_size = max(1, int(cfg.get("hi_shrink_ray_batch_size", 512)))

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


def append_hi_shrink_debug_csv(records, cfg):
    debug_path = cfg.get("hi_shrink_debug_csv")
    if not debug_path or not records:
        return

    debug_path = resolve_output_path(debug_path)
    debug_dir = os.path.dirname(debug_path)
    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)

    fieldnames = [
        "layer", "iteration", "local_vertex_id", "old_global_vertex_id",
        "new_global_vertex_id", "hit_triangle_id", "current_hi", "hit_dist",
        "hit_ratio", "new_hi", "shrink_ratio", "base_x", "base_y", "base_z",
        "candidate_x", "candidate_y", "candidate_z", "hit_x", "hit_y", "hit_z",
    ]
    file_exists = os.path.exists(debug_path)
    with open(debug_path, "a", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(records)


def expand_active_vertices(active_vertices, vertex_neighbors):
    expanded = set(int(v) for v in active_vertices)
    for vertex_id in list(expanded):
        expanded.update(vertex_neighbors[vertex_id])
    return expanded


def smooth_candidate_front_after_hi(base_points, candidate_points, directions, local_faces, cfg):
    if not cfg.get("enable_hi_shrink_normal_smoothing", False):
        return candidate_points, directions

    neighbors = build_vertex_neighbors_from_faces(local_faces, len(candidate_points))
    smoothed = candidate_points.copy()
    original_hi = np.linalg.norm(candidate_points - base_points, axis=1)
    factor = float(cfg.get("hi_smoothing_factor", 0.20))

    for _ in range(int(cfg.get("hi_smoothing_iters", 1))):
        updated = smoothed.copy()
        for vertex_id, nbrs in enumerate(neighbors):
            if not nbrs:
                continue
            avg = np.mean(smoothed[list(nbrs)], axis=0)
            updated[vertex_id] = (1.0 - factor) * smoothed[vertex_id] + factor * avg

        if not cfg.get("hi_smoothing_can_change_hi", False):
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


def shrink_candidate_front_by_self_intersection(
    base_points,
    candidate_points,
    directions,
    local_faces,
    current_thickness,
    cfg,
    active_indices=None,
    layer_idx=None,
    iteration_idx=None,
    local_old_indices=None,
    local_new_indices=None,
):
    if len(local_faces) == 0:
        return candidate_points, directions, 0, set()

    candidate_mesh = trimesh.Trimesh(vertices=candidate_points, faces=local_faces, process=False)
    ignored_face_sets = build_ignored_face_sets_from_faces(
        local_faces,
        len(candidate_points),
        int(cfg.get("hi_shrink_ignore_neighbor_ring", 1)),
    )
    adjusted = candidate_points.copy()
    local_hi = np.linalg.norm(adjusted - base_points, axis=1)
    min_hi = max(float(current_thickness) * float(cfg.get("hi_shrink_min_ratio", 0.05)), 1e-12)
    safety = float(cfg.get("hi_shrink_safety_factor", 0.85))

    hit_dists, hit_triangle_ids, hit_points = detect_candidate_front_segment_collisions_batch(
        candidate_mesh,
        base_points,
        candidate_points,
        ignored_face_sets,
        cfg,
        active_indices=active_indices,
    )

    changed = 0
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
            direction = (candidate_points[vertex_id] - base_points[vertex_id]) / current_dist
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

    append_hi_shrink_debug_csv(debug_records, cfg)

    new_dirs = adjusted - base_points
    norms = np.linalg.norm(new_dirs, axis=1, keepdims=True)
    fallback = norms[:, 0] < 1e-12
    norms[fallback] = 1.0
    new_dirs = new_dirs / norms
    new_dirs[fallback] = directions[fallback]
    return adjusted, new_dirs, changed, changed_vertices


def generate_advancing_front_prism_mesh(points, faces, vertex_normals, cfg):
    print("--- Generating prism mesh with normal advancing-front method ---")
    start_time = time.time()

    all_points = [p.copy() for p in points]
    all_vectors = [v.copy() for v in vertex_normals]
    generated_prisms = []

    outer_boundary_faces = {tuple(face) for face in faces}
    face_max_layers = {face: int(cfg["num_layers"]) for face in outer_boundary_faces}
    current_thickness = float(cfg["first_layer_thickness"])

    for layer_idx in range(int(cfg["num_layers"])):
        if not outer_boundary_faces:
            print(f"  - front disappeared before layer {layer_idx + 1}")
            break

        print(
            f"  - advancing layer {layer_idx + 1}/{cfg['num_layers']} "
            f"(front faces: {len(outer_boundary_faces)}, thickness: {current_thickness:.9g})"
        )

        boundary_point_indices = sorted({idx for face in outer_boundary_faces for idx in face})
        old_idx_to_new_coord = {}
        for idx in boundary_point_indices:
            direction = np.asarray(all_vectors[idx], dtype=np.float64)
            direction_norm = np.linalg.norm(direction)
            if direction_norm < 1e-12:
                direction = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            else:
                direction = direction / direction_norm
            old_idx_to_new_coord[idx] = np.asarray(all_points[idx]) + direction * current_thickness

        valid_prisms_this_layer = []
        stopped_faces = set()
        for face in list(outer_boundary_faces):
            if layer_idx >= face_max_layers[face]:
                continue

            p0_idx, p1_idx, p2_idx = face
            p0, p1, p2 = all_points[p0_idx], all_points[p1_idx], all_points[p2_idx]
            p3 = old_idx_to_new_coord[p0_idx]
            p4 = old_idx_to_new_coord[p1_idx]
            p5 = old_idx_to_new_coord[p2_idx]

            is_valid, err = is_prism_valid_twostage(
                p0, p1, p2, p3, p4, p5, float(cfg["validity_tolerance_ratio"])
            )
            if is_valid or not cfg["enforce_prism_validity"]:
                valid_prisms_this_layer.append((face, (p3, p4, p5)))
            else:
                stopped_faces.add(face)
                print(f"    - stopped face {face}: {err}")

        if stopped_faces:
            print(f"    - stopped faces this layer: {len(stopped_faces)}")
            vertex_to_faces = {}
            for face in outer_boundary_faces:
                for idx in face:
                    vertex_to_faces.setdefault(idx, set()).add(face)
            for stopped_face in stopped_faces:
                for idx in stopped_face:
                    for neighbor in vertex_to_faces.get(idx, ()):
                        if neighbor != stopped_face:
                            face_max_layers[neighbor] = min(face_max_layers[neighbor], layer_idx + 2)

        if not valid_prisms_this_layer:
            print("  - no valid prisms generated in this layer, stopping")
            break

        old_idx_to_new_idx = {}
        next_outer_boundary_faces = set()
        next_face_max_layers = {}
        temp_all_points = list(all_points)
        temp_all_vectors = list(all_vectors)
        temp_generated_prisms = []

        for face, new_coords in valid_prisms_this_layer:
            new_indices = [0, 0, 0]
            for local_i, old_idx in enumerate(face):
                if old_idx not in old_idx_to_new_idx:
                    old_idx_to_new_idx[old_idx] = len(temp_all_points)
                    temp_all_points.append(new_coords[local_i].copy())
                    temp_all_vectors.append(np.asarray(all_vectors[old_idx]).copy())
                new_indices[local_i] = old_idx_to_new_idx[old_idx]

            temp_generated_prisms.append(tuple(face) + tuple(new_indices))
            new_face = tuple(new_indices)
            next_outer_boundary_faces.add(new_face)
            next_face_max_layers[new_face] = face_max_layers[face]

        if cfg.get("enable_collision_hi_shrink", False):
            try:
                local_old_indices = list(old_idx_to_new_idx.keys())
                local_new_indices = [old_idx_to_new_idx[idx] for idx in local_old_indices]
                local_new_to_local = {new_idx: local_idx for local_idx, new_idx in enumerate(local_new_indices)}
                local_faces = [
                    [local_new_to_local[idx] for idx in face]
                    for face in next_outer_boundary_faces
                    if all(idx in local_new_to_local for idx in face)
                ]
                local_vertex_neighbors = build_vertex_neighbors_from_faces(local_faces, len(local_new_indices))
                active_vertices = None
                has_remaining_hits = True

                for hi_iter in range(int(cfg.get("hi_shrink_max_iterations", 4))):
                    base_points_local = np.array([all_points[idx] for idx in local_old_indices], dtype=np.float64)
                    candidate_points_local = np.array(
                        [temp_all_points[idx] for idx in local_new_indices],
                        dtype=np.float64,
                    )
                    directions_local = np.array(
                        [temp_all_vectors[idx] for idx in local_new_indices],
                        dtype=np.float64,
                    )

                    candidate_points_local, directions_local, changed_count, changed_vertices = (
                        shrink_candidate_front_by_self_intersection(
                            base_points_local,
                            candidate_points_local,
                            directions_local,
                            local_faces,
                            current_thickness,
                            cfg,
                            active_indices=active_vertices if cfg.get("hi_shrink_use_active_set", True) else None,
                            layer_idx=layer_idx,
                            iteration_idx=hi_iter,
                            local_old_indices=local_old_indices,
                            local_new_indices=local_new_indices,
                        )
                    )

                    if changed_count == 0:
                        has_remaining_hits = False
                        print(f"  -> [Self-Intersection] Layer {layer_idx + 1}: no current-layer segment hits.")
                        break

                    candidate_points_local, directions_local = smooth_candidate_front_after_hi(
                        base_points_local,
                        candidate_points_local,
                        directions_local,
                        local_faces,
                        cfg,
                    )

                    for local_idx, new_idx in enumerate(local_new_indices):
                        temp_all_points[new_idx] = candidate_points_local[local_idx]
                        temp_all_vectors[new_idx] = directions_local[local_idx]

                    active_vertices = changed_vertices
                    if cfg.get("enable_hi_shrink_normal_smoothing", False):
                        active_vertices = expand_active_vertices(active_vertices, local_vertex_neighbors)

                    print(
                        f"  -> [Self-Intersection] Iter {hi_iter + 1}: "
                        f"reduced local hi for {changed_count} vertices; "
                        f"next active rays = {len(active_vertices)}."
                    )

                if has_remaining_hits:
                    base_points_local = np.array([all_points[idx] for idx in local_old_indices], dtype=np.float64)
                    candidate_points_local = np.array(
                        [temp_all_points[idx] for idx in local_new_indices],
                        dtype=np.float64,
                    )
                    directions_local = np.array(
                        [temp_all_vectors[idx] for idx in local_new_indices],
                        dtype=np.float64,
                    )
                    _, _, remaining_hits, _ = shrink_candidate_front_by_self_intersection(
                        base_points_local,
                        candidate_points_local,
                        directions_local,
                        local_faces,
                        current_thickness,
                        cfg,
                    )
                    if remaining_hits == 0:
                        print("  -> [Self-Intersection] Final recheck passed; continue advancing.")
                    else:
                        print(
                            "  -> [Self-Intersection] Max iterations reached; "
                            "remaining hits are kept and advancing continues."
                        )

            except Exception as exc:
                print(f"    - Current-layer self-intersection check failed, skip hi shrink: {exc}")

        all_points = temp_all_points
        all_vectors = temp_all_vectors
        generated_prisms.extend(temp_generated_prisms)
        outer_boundary_faces = next_outer_boundary_faces
        face_max_layers = next_face_max_layers
        current_thickness *= float(cfg["growth_rate"])

    print(
        f"--- Generation finished: {len(all_points)} points, "
        f"{len(generated_prisms)} prisms, time {time.time() - start_time:.2f}s ---"
    )
    return np.asarray(all_points), generated_prisms, np.asarray(all_vectors), outer_boundary_faces


def _safe_norm_batch(v):
    return np.linalg.norm(v, axis=1)


def _compute_angle_batch(v1, v2):
    n1 = _safe_norm_batch(v1)
    n2 = _safe_norm_batch(v2)
    valid = (n1 > 1e-12) & (n2 > 1e-12)
    out = np.zeros(len(v1), dtype=np.float64)
    cos_theta = np.zeros(len(v1), dtype=np.float64)
    cos_theta[valid] = np.einsum("ij,ij->i", v1[valid], v2[valid]) / (n1[valid] * n2[valid])
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    out[valid] = np.degrees(np.arccos(cos_theta[valid]))
    return out


def _triangle_skewness_batch(p_a, p_b, p_c):
    a1 = _compute_angle_batch(p_b - p_a, p_c - p_a)
    a2 = _compute_angle_batch(p_a - p_b, p_c - p_b)
    a3 = _compute_angle_batch(p_a - p_c, p_b - p_c)
    min_a = np.minimum(np.minimum(a1, a2), a3)
    max_a = np.maximum(np.maximum(a1, a2), a3)
    return np.maximum((max_a - 60.0) / 120.0, (60.0 - min_a) / 60.0)


def _quad_skewness_batch(p_a, p_b, p_c, p_d):
    diag1 = p_c - p_a
    diag2 = p_d - p_b
    n_face = np.cross(diag1, diag2)
    n_norm = _safe_norm_batch(n_face)
    skewness = np.ones(len(p_a), dtype=np.float64)
    valid_face = n_norm >= 1e-12
    if not np.any(valid_face):
        return skewness

    n_unit = np.zeros_like(n_face)
    n_unit[valid_face] = n_face[valid_face] / n_norm[valid_face, None]

    pts = (p_a, p_b, p_c, p_d)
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

        angle_deg = np.zeros(len(p_a), dtype=np.float64)
        if np.any(valid):
            v1_unit = v1[valid] / norm_v1[valid, None]
            v2_unit = v2[valid] / norm_v2[valid, None]
            det = np.einsum("ij,ij->i", np.cross(v1_unit, v2_unit), n_unit[valid])
            dot = np.einsum("ij,ij->i", v1_unit, v2_unit)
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

    n_base = np.cross(p1 - p0, p2 - p0)
    n_base_norm = _safe_norm_batch(n_base)
    ortho_q = np.zeros(len(prisms_np), dtype=np.float64)
    valid_base = n_base_norm > 1e-12
    if np.any(valid_base):
        n_unit = n_base[valid_base] / n_base_norm[valid_base, None]
        e0 = p3[valid_base] - p0[valid_base]
        e1 = p4[valid_base] - p1[valid_base]
        e2 = p5[valid_base] - p2[valid_base]
        oq0 = np.abs(np.einsum("ij,ij->i", e0, n_unit) / (_safe_norm_batch(e0) + 1e-12))
        oq1 = np.abs(np.einsum("ij,ij->i", e1, n_unit) / (_safe_norm_batch(e1) + 1e-12))
        oq2 = np.abs(np.einsum("ij,ij->i", e2, n_unit) / (_safe_norm_batch(e2) + 1e-12))
        ortho_q[valid_base] = np.minimum(np.minimum(oq0, oq1), oq2)

    s_base = _triangle_skewness_batch(p0, p1, p2)
    s_top = _triangle_skewness_batch(p3, p4, p5)
    s_side1 = _quad_skewness_batch(p0, p1, p4, p3)
    s_side2 = _quad_skewness_batch(p1, p2, p5, p4)
    s_side3 = _quad_skewness_batch(p2, p0, p3, p5)
    skewness = np.maximum.reduce([s_base, s_top, s_side1, s_side2, s_side3])
    return ortho_q, skewness


def evaluate_mesh_quality(points_np, prisms_list, return_all=False):
    print("\n--- Calculating mesh quality (Orthogonal Quality & Skewness) ---")
    start_time = time.time()
    prisms_np = np.asarray(prisms_list, dtype=np.int64)
    if len(prisms_np) == 0:
        print("  - No prisms supplied; quality arrays are empty.")
        if return_all:
            metrics = {"orthogonal_quality": np.array([], dtype=np.float64),
                       "skewness": np.array([], dtype=np.float64)}
            metrics.update(evaluate_prism_quality_chunk(points_np, np.empty((0, 6), dtype=np.int64)))
            return metrics
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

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

    ortho = np.concatenate(ortho_chunks) if ortho_chunks else np.array([], dtype=np.float64)
    skew = np.concatenate(skew_chunks) if skew_chunks else np.array([], dtype=np.float64)
    print("  [Orthogonal Quality] (1 best, 0 worst)")
    print(f"    - Min: {np.min(ortho):.4f}")
    print(f"    - Max: {np.max(ortho):.4f}")
    print(f"    - Avg: {np.mean(ortho):.4f}")
    print("  [Equiangle Skewness] (0 best, 1 worst)")
    print(f"    - Min: {np.min(skew):.4f}")
    print(f"    - Max: {np.max(skew):.4f}")
    print(f"    - Avg: {np.mean(skew):.4f}")
    print(f"  *(Angular Quality is approximately 1 - Skewness; current average is {1 - np.mean(skew):.4f})*")
    print(f"  - Quality evaluation time: {time.time() - start_time:.2f} s")
    if return_all:
        metrics = {"orthogonal_quality": ortho, "skewness": skew}
        metrics.update({name: np.concatenate(chunks) for name, chunks in extra_chunks.items()})
        print_quality_summary({name: metrics[name] for name in METRIC_FILES})
        return metrics
    return ortho, skew


def save_mesh_as_vtk(points_np, prisms_list, vectors_np, output_filename, binary=True):
    print(f"\n--- Saving generated prism mesh to {output_filename} ---")
    grid = vtk.vtkUnstructuredGrid()
    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(numpy_to_vtk(points_np, deep=True))
    grid.SetPoints(vtk_points)

    for prism_indices in prisms_list:
        prism = vtk.vtkWedge()
        p_ids = prism.GetPointIds()
        for i in range(6):
            p_ids.SetId(i, int(prism_indices[i]))
        grid.InsertNextCell(prism.GetCellType(), p_ids)

    vtk_vectors = numpy_to_vtk(vectors_np, deep=True)
    vtk_vectors.SetName("GrowthDirections")
    grid.GetPointData().SetVectors(vtk_vectors)

    writer = vtk.vtkUnstructuredGridWriter()
    writer.SetFileName(output_filename)
    writer.SetInputData(grid)
    if binary:
        writer.SetFileTypeToBinary()
    if writer.Write() != 1:
        raise RuntimeError(f"Failed to write {output_filename}")
    print(f"  - Saved: {grid.GetNumberOfPoints()} points, {grid.GetNumberOfCells()} WEDGE cells")


def save_surface_as_vtk(points_np, faces_list, output_filename, binary=True):
    print(f"--- Saving outer surface to {output_filename} ---")
    grid = vtk.vtkPolyData()
    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(numpy_to_vtk(points_np, deep=True))
    grid.SetPoints(vtk_points)

    vtk_cells = vtk.vtkCellArray()
    for face in faces_list:
        tri = vtk.vtkTriangle()
        tri.GetPointIds().SetId(0, int(face[0]))
        tri.GetPointIds().SetId(1, int(face[1]))
        tri.GetPointIds().SetId(2, int(face[2]))
        vtk_cells.InsertNextCell(tri)
    grid.SetPolys(vtk_cells)

    writer = vtk.vtkPolyDataWriter()
    writer.SetFileName(output_filename)
    writer.SetInputData(grid)
    if binary:
        writer.SetFileTypeToBinary()
    if writer.Write() != 1:
        raise RuntimeError(f"Failed to write {output_filename}")
    print(f"  - Saved outer surface: {len(faces_list)} triangles")


if __name__ == "__main__":
    surface = load_vtk_surface(CONFIG["input_file"])
    base_points = vtk_to_numpy(surface.GetPoints().GetData()).astype(np.float64)
    base_faces = get_triangles_from_polydata(surface)
    print(f"Input vertices: {len(base_points)}")
    print(f"Input triangles: {len(base_faces)}")

    if CONFIG["normalize_by_bbox"]:
        base_points, center, scale = normalize_points_by_bbox(base_points)
        save_normalization_metadata(
            resolve_output_path(CONFIG["normalization_output"]),
            center,
            scale,
        )
    else:
        print("Bounding-box normalization disabled.")

    normals = compute_area_weighted_normals(base_points, base_faces, flip=CONFIG["flip_normals"])
    normals = smooth_vertex_normals(normals, base_faces, int(CONFIG["smooth_iters"]))

    all_points, prisms, all_vectors, last_front_faces = generate_advancing_front_prism_mesh(
        base_points,
        base_faces,
        normals,
        CONFIG,
    )

    output_mesh = resolve_output_path(CONFIG["output_prism_mesh"])
    output_surface = resolve_output_path(CONFIG["output_outer_surface"])
    save_mesh_as_vtk(all_points, prisms, all_vectors, output_mesh, binary=CONFIG["binary_output"])
    save_surface_as_vtk(all_points, list(last_front_faces), output_surface, binary=CONFIG["binary_output"])

    if prisms:
        metrics = evaluate_mesh_quality(all_points, prisms, return_all=True)
        np.save(resolve_output_path(CONFIG["ortho_quality_output"]), metrics["orthogonal_quality"])
        np.save(resolve_output_path(CONFIG["skewness_output"]), metrics["skewness"])
        for name, filename in CONFIG["extra_quality_outputs"].items():
            np.save(resolve_output_path(filename), metrics[name])
        print("  - Saved quality arrays.")
    else:
        print("No prisms generated; quality arrays were not saved.")
