import os

import numpy as np
import meshlib.mrmeshpy as mr

try:
    import pyvista as pv
except ImportError:
    pv = None


# =============================================================================
# User configuration
# =============================================================================
CONFIG = {
    # Input triangular surface mesh. MeshLib detects the format by extension.
    # Common choices: .stl, .obj, .ply, .off, .ctm, .mrmesh.
    "input_surface": "E:/ProjectCode/codePY/mesh_model_train/train_data/Plane001_update_cf_rmbox.pls.vtk",

    # Output VTK UnstructuredGrid. The file is written as legacy ASCII VTK and
    # contains only VTK_WEDGE cells.
    "output_wedge_vtk": "pl001_xit.vtk",

    # Optional debug exports.
    "save_offset_surface": True,
    "offset_surface_output": "offset_surface_debug.stl",
    "save_offset_surface_vtk": True,
    "offset_surface_vtk_output": "offset_surface_debug.vtk",

    # Offset distance used by MeshLib to create the reference iso-surface.
    "thickness": 0.011*5691,

    # Adaptive collision shrink after initial offset projection. Each iteration
    # rebuilds the current outer surface from current outer points and original
    # faces, then checks each growth segment inner_i -> outer_i. If the segment
    # hits a non-local outer face before its target point, only that point is
    # shrunk; other points keep their current distance.
    "enable_adaptive_collision_shrink": True,
    "max_collision_iterations": 8,
    "collision_safety_factor": 0.85,
    "min_local_thickness_ratio": 0.05,
    "ignore_neighbor_ring": 1,
    "collision_ray_start_factor": 1e-5,
    "collision_target_eps_factor": 1e-4,
    "enable_height_jump_smoothing": True,
    # absolute: allowed jump is max_neighbor_height_jump
    # edge_length: allowed jump is max_height_gradient * edge length
    "height_jump_mode": "absolute",
    "max_neighbor_height_jump": 5.0,
    "max_height_gradient": 0.5,
    "collision_log_csv": "adaptive_collision_points.csv",
    "save_collision_points_vtk": True,
    "collision_points_vtk_output": "adaptive_collision_points.vtk",

    # After one hi-shrink loop changes local thicknesses, smooth the current
    # outer layer before the next collision loop. This smoothing is allowed to
    # change hi; the following collision loop will correct any new conflicts.
    "smooth_outer_after_hi_loop": True,
    "hi_loop_outer_smooth_iters": 1,
    "hi_loop_outer_smooth_factor": 0.20,

    # If True, reverse area-weighted input vertex normals before ray projection.
    # Use this if most rays miss because the input face orientation is inward.
    "flip_normals": False,

    # Smooth normals before ray projection. This changes growth directions.
    "pre_offset_smooth_normals": False,
    "pre_normal_smooth_iters": 3,
    "pre_normal_smooth_factor": 0.5,

    # Smooth final outer points after projection and adaptive shrink.
    # The smoothing is constrained: after each smoothing pass, each outer point
    # is projected back to the current local thickness around its inner point,
    # and the height-jump limiter is applied again.
    "post_offset_smooth_outer": True,
    "post_outer_smooth_iters": 2,
    "post_outer_smooth_factor": 0.25,
    "post_preserve_local_thickness": True,

    # MeshLib offset settings.
    # If voxel_size is None, the script calls mr.suggestVoxelSize().
    "voxel_size": None,
    "target_voxels": 5_000_000,
    "sign_detection_mode": "HoleWindingRule",
    "offset_mode": "Standard",

    # Ray projection settings.
    # ray_end_factor=3 means each ray searches intersections up to 3*thickness.
    "ray_start_factor": 1e-5,
    "ray_end_factor": 3.0,

    # Fallback closest projection from x + thickness*n to the offset surface.
    # The fallback is accepted only if its distance from the expected point is
    # below fallback_max_dist_ratio * thickness and its direction is not too far
    # from the original normal.
    "use_closest_projection_fallback": True,
    "fallback_max_dist_ratio": 0.75,
    "fallback_min_normal_dot": 0.25,

    # Final fallback if both ray projection and closest projection fail.
    # Keeping this True makes the script always produce a WEDGE mesh, but the
    # printed statistics will report how many raw-normal fallback points exist.
    "allow_raw_normal_fallback": True,

    # WEDGE quality report threshold. This does not delete cells; it only reports
    # how many generated prisms have small or negative signed volume.
    "min_prism_volume": 1e-12,
}
# =============================================================================


SIGN_DETECTION_MODES = {
    "Unsigned": mr.SignDetectionMode.Unsigned,
    "OpenVDB": mr.SignDetectionMode.OpenVDB,
    "ProjectionNormal": mr.SignDetectionMode.ProjectionNormal,
    "WindingRule": mr.SignDetectionMode.WindingRule,
    "HoleWindingRule": mr.SignDetectionMode.HoleWindingRule,
}

OFFSET_MODES = {
    "Smooth": mr.GeneralOffsetParametersMode.Smooth,
    "Standard": mr.GeneralOffsetParametersMode.Standard,
    "Sharpening": mr.GeneralOffsetParametersMode.Sharpening,
}


def vec3_to_np(v):
    return np.array([v.x, v.y, v.z], dtype=np.float64)


def np_to_vec3(p):
    return mr.Vector3f(float(p[0]), float(p[1]), float(p[2]))


def normalize_vectors(vectors):
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    lengths[lengths < 1e-12] = 1.0
    return vectors / lengths


def mesh_to_numpy(mesh):
    topology = mesh.topology
    points_obj = mesh.points

    num_points = points_obj.size()
    points = np.empty((num_points, 3), dtype=np.float64)
    for i in range(num_points):
        points[i] = vec3_to_np(points_obj[mr.VertId(i)])

    triangles = []
    for tri in topology.getAllTriVerts():
        triangles.append([int(tri[0]), int(tri[1]), int(tri[2])])

    if not triangles:
        raise ValueError("Input mesh has no triangular faces.")

    return points, np.asarray(triangles, dtype=np.int64)


def numpy_to_meshlib_mesh(points, faces):
    vert_coords = mr.VertCoords(len(points))
    for i, point in enumerate(points):
        vert_coords[mr.VertId(i)] = np_to_vec3(point)

    triangulation = mr.Triangulation(len(faces))
    for i, face in enumerate(faces):
        tri = mr.ThreeVertIds(
            mr.VertId(int(face[0])),
            mr.VertId(int(face[1])),
            mr.VertId(int(face[2])),
        )
        triangulation[mr.FaceId(i)] = tri

    return mr.Mesh.fromTriangles(vert_coords, triangulation)


def build_ignored_face_sets(faces, num_vertices, ring_count):
    vertex_faces = [set() for _ in range(num_vertices)]
    vertex_neighbors = [set() for _ in range(num_vertices)]

    for face_id, (a, b, c) in enumerate(faces):
        face = (int(a), int(b), int(c))
        for v in face:
            vertex_faces[v].add(face_id)
        vertex_neighbors[face[0]].update((face[1], face[2]))
        vertex_neighbors[face[1]].update((face[0], face[2]))
        vertex_neighbors[face[2]].update((face[0], face[1]))

    ignored = []
    for vertex_id in range(num_vertices):
        vertices_to_ignore = {vertex_id}
        frontier = {vertex_id}
        for _ in range(max(0, int(ring_count))):
            next_frontier = set()
            for v in frontier:
                next_frontier.update(vertex_neighbors[v])
            next_frontier -= vertices_to_ignore
            vertices_to_ignore.update(next_frontier)
            frontier = next_frontier

        faces_to_ignore = set()
        for v in vertices_to_ignore:
            faces_to_ignore.update(vertex_faces[v])
        ignored.append(faces_to_ignore)

    return ignored


def build_vertex_neighbors(faces, num_vertices):
    neighbors = [set() for _ in range(num_vertices)]
    for a, b, c in faces:
        a, b, c = int(a), int(b), int(c)
        neighbors[a].update((b, c))
        neighbors[b].update((a, c))
        neighbors[c].update((a, b))
    return neighbors


def smooth_vectors_on_surface(vectors, faces, iterations, factor):
    if iterations <= 0 or factor <= 0:
        return vectors

    neighbors = build_vertex_neighbors(faces, len(vectors))
    smoothed = vectors.astype(np.float64, copy=True)

    for _ in range(int(iterations)):
        updated = smoothed.copy()
        for vertex_id, nbrs in enumerate(neighbors):
            if not nbrs:
                continue
            avg = np.mean(smoothed[list(nbrs)], axis=0)
            updated[vertex_id] = (1.0 - factor) * smoothed[vertex_id] + factor * avg
        smoothed = normalize_vectors(updated)

    return smoothed


def allowed_height_jump(points, a, b, cfg):
    mode = cfg["height_jump_mode"]
    if mode == "absolute":
        return float(cfg["max_neighbor_height_jump"])
    if mode == "edge_length":
        edge_len = float(np.linalg.norm(points[int(a)] - points[int(b)]))
        return float(cfg["max_height_gradient"]) * edge_len
    raise ValueError(f"Unsupported height_jump_mode: {mode}")


def propagate_height_jump_limits(thicknesses, seed_vertices, vertex_neighbors, points, cfg):
    if not cfg["enable_height_jump_smoothing"]:
        return thicknesses

    limited = thicknesses.copy()
    queue = list(seed_vertices)
    in_queue = np.zeros(len(limited), dtype=bool)
    for idx in queue:
        in_queue[int(idx)] = True

    while queue:
        current = int(queue.pop(0))
        in_queue[current] = False
        current_h = float(limited[current])

        for neighbor in vertex_neighbors[current]:
            neighbor = int(neighbor)
            jump = allowed_height_jump(points, current, neighbor, cfg)
            max_allowed = current_h + jump
            if limited[neighbor] <= max_allowed + 1e-12:
                continue

            limited[neighbor] = max_allowed
            if not in_queue[neighbor]:
                queue.append(neighbor)
                in_queue[neighbor] = True

    return limited


def smooth_outer_points_constrained(inner_points, outer_points, faces, cfg):
    if not cfg["post_offset_smooth_outer"]:
        return outer_points

    neighbors = build_vertex_neighbors(faces, len(inner_points))
    smoothed_outer = outer_points.astype(np.float64, copy=True)
    local_thicknesses = np.linalg.norm(smoothed_outer - inner_points, axis=1)
    factor = float(cfg["post_outer_smooth_factor"])

    for iteration in range(int(cfg["post_outer_smooth_iters"])):
        candidate = smoothed_outer.copy()
        for vertex_id, nbrs in enumerate(neighbors):
            if not nbrs:
                continue
            avg = np.mean(smoothed_outer[list(nbrs)], axis=0)
            candidate[vertex_id] = (1.0 - factor) * smoothed_outer[vertex_id] + factor * avg

        if cfg["post_preserve_local_thickness"]:
            vectors = candidate - inner_points
            lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
            fallback = lengths[:, 0] < 1e-12
            lengths[fallback] = 1.0
            directions = vectors / lengths

            old_vectors = smoothed_outer - inner_points
            old_lengths = np.linalg.norm(old_vectors, axis=1, keepdims=True)
            old_lengths[old_lengths < 1e-12] = 1.0
            directions[fallback] = old_vectors[fallback] / old_lengths[fallback]

            candidate = inner_points + directions * local_thicknesses[:, None]
        else:
            local_thicknesses = np.linalg.norm(candidate - inner_points, axis=1)
            limited = propagate_height_jump_limits(
                local_thicknesses,
                np.arange(len(local_thicknesses)),
                neighbors,
                inner_points,
                cfg,
            )
            vectors = candidate - inner_points
            lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
            lengths[lengths < 1e-12] = 1.0
            candidate = inner_points + vectors / lengths * limited[:, None]
            local_thicknesses = limited

        smoothed_outer = candidate
        print(f"Post-offset constrained outer smoothing pass {iteration + 1} finished")

    return smoothed_outer


def smooth_outer_after_hi_loop(outer_points, faces, cfg):
    if not cfg["smooth_outer_after_hi_loop"]:
        return outer_points

    neighbors = build_vertex_neighbors(faces, len(outer_points))
    smoothed = outer_points.astype(np.float64, copy=True)
    factor = float(cfg["hi_loop_outer_smooth_factor"])

    for _ in range(int(cfg["hi_loop_outer_smooth_iters"])):
        updated = smoothed.copy()
        for vertex_id, nbrs in enumerate(neighbors):
            if not nbrs:
                continue
            avg = np.mean(smoothed[list(nbrs)], axis=0)
            updated[vertex_id] = (1.0 - factor) * smoothed[vertex_id] + factor * avg
        smoothed = updated

    return smoothed


def load_vtk_surface_with_pyvista(path):
    if pv is None:
        raise ImportError(
            "VTK surface input requires pyvista and vtk. "
            "Install them with: python -m pip install pyvista vtk"
        )

    grid = pv.read(path)
    if not isinstance(grid, pv.PolyData):
        grid = grid.extract_surface()

    if not grid.is_all_triangles:
        grid = grid.triangulate()

    grid = grid.clean()

    points = np.asarray(grid.points, dtype=np.float64)
    faces = np.asarray(grid.faces.reshape(-1, 4)[:, 1:], dtype=np.int64)

    if len(points) == 0 or len(faces) == 0:
        raise ValueError(f"VTK surface has no usable triangles: {path}")

    return numpy_to_meshlib_mesh(points, faces)


def load_surface_mesh(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".vtk":
        return load_vtk_surface_with_pyvista(path)
    return mr.loadMesh(path)


def compute_area_weighted_vertex_normals(points, faces, flip=False):
    normals = np.zeros_like(points, dtype=np.float64)

    p0 = points[faces[:, 0]]
    p1 = points[faces[:, 1]]
    p2 = points[faces[:, 2]]
    face_normals = np.cross(p1 - p0, p2 - p0)

    np.add.at(normals, faces[:, 0], face_normals)
    np.add.at(normals, faces[:, 1], face_normals)
    np.add.at(normals, faces[:, 2], face_normals)

    normals = normalize_vectors(normals)
    if flip:
        normals *= -1.0
    return normals


def build_offset_surface(mesh, thickness, cfg):
    mesh_part = mr.MeshPart(mesh)
    params = mr.GeneralOffsetParameters()
    params.signDetectionMode = SIGN_DETECTION_MODES[cfg["sign_detection_mode"]]
    params.mode = OFFSET_MODES[cfg["offset_mode"]]

    if cfg["voxel_size"] is None:
        params.voxelSize = mr.suggestVoxelSize(mesh_part, float(cfg["target_voxels"]))
    else:
        params.voxelSize = float(cfg["voxel_size"])

    print(f"MeshLib offset voxelSize: {params.voxelSize:g}")
    return mr.generalOffsetMesh(mesh_part, float(thickness), params)


def ray_project_point(offset_mesh_part, point, normal, thickness, cfg):
    line = mr.Line3f(np_to_vec3(point), np_to_vec3(normal))
    ray_start = max(float(thickness) * float(cfg["ray_start_factor"]), 1e-9)
    ray_end = max(float(thickness) * float(cfg["ray_end_factor"]), ray_start * 10.0)

    hit = mr.rayMeshIntersect(
        offset_mesh_part,
        line,
        rayStart=ray_start,
        rayEnd=ray_end,
        closestIntersect=True,
    )
    if hit:
        return vec3_to_np(hit.proj.point), "ray"

    return None, "miss"


def closest_projection_fallback(offset_mesh_part, point, normal, thickness, cfg):
    expected = point + thickness * normal
    proj = mr.findProjection(np_to_vec3(expected), offset_mesh_part)
    if not proj:
        return None, "closest-miss"

    projected = vec3_to_np(proj.proj.point)
    from_inner = projected - point
    dist = np.linalg.norm(from_inner)
    if dist < 1e-12:
        return None, "closest-zero"

    expected_error = np.linalg.norm(projected - expected)
    if expected_error > abs(thickness) * float(cfg["fallback_max_dist_ratio"]):
        return None, "closest-too-far"

    direction_dot = float(np.dot(from_inner / dist, normal))
    if direction_dot < float(cfg["fallback_min_normal_dot"]):
        return None, "closest-bad-angle"

    return projected, "closest"


def project_outer_vertices(offset_mesh, points, normals, thickness, cfg):
    offset_mesh_part = mr.MeshPart(offset_mesh)

    outer = np.empty_like(points)
    labels = []

    for i, (point, normal) in enumerate(zip(points, normals)):
        projected, label = ray_project_point(offset_mesh_part, point, normal, thickness, cfg)

        if projected is None and cfg["use_closest_projection_fallback"]:
            projected, label = closest_projection_fallback(
                offset_mesh_part,
                point,
                normal,
                thickness,
                cfg,
            )

        if projected is None:
            if not cfg["allow_raw_normal_fallback"]:
                raise RuntimeError(f"Projection failed for vertex {i}: {label}")
            projected = point + thickness * normal
            label = "raw-normal"

        outer[i] = projected
        labels.append(label)

    return outer, labels


def detect_segment_collision(current_outer_mesh_part, start, end, ignored_faces, cfg):
    segment = end - start
    target_dist = float(np.linalg.norm(segment))
    if target_dist < 1e-12:
        return None

    direction = segment / target_dist
    ray_start = max(target_dist * float(cfg["collision_ray_start_factor"]), 1e-9)
    ray_end = max(target_dist * (1.0 - float(cfg["collision_target_eps_factor"])), ray_start * 10.0)
    if ray_end <= ray_start:
        return None

    def valid_face(face_id):
        return int(face_id) not in ignored_faces

    line = mr.Line3f(np_to_vec3(start), np_to_vec3(direction))
    hit = mr.rayMeshIntersect(
        current_outer_mesh_part,
        line,
        rayStart=ray_start,
        rayEnd=ray_end,
        closestIntersect=True,
        validFaces=valid_face,
    )
    if not hit:
        return None

    hit_dist = float(hit.distanceAlongLine)
    if hit_dist <= ray_start or hit_dist >= ray_end:
        return None

    return hit_dist


def adapt_outer_points_against_self_intersection(inner_points, outer_points, faces, cfg):
    if not cfg["enable_adaptive_collision_shrink"]:
        zeros = np.zeros(len(inner_points), dtype=np.int32)
        return outer_points, zeros, np.full(len(inner_points), np.nan, dtype=np.float64)

    adapted_outer = outer_points.copy()
    collision_counts = np.zeros(len(inner_points), dtype=np.int32)
    last_hit_distances = np.full(len(inner_points), np.nan, dtype=np.float64)
    ignored_faces = build_ignored_face_sets(
        faces,
        len(inner_points),
        int(cfg["ignore_neighbor_ring"]),
    )
    vertex_neighbors = build_vertex_neighbors(faces, len(inner_points))
    min_thickness = abs(float(cfg["thickness"])) * float(cfg["min_local_thickness_ratio"])
    safety = float(cfg["collision_safety_factor"])

    for iteration in range(int(cfg["max_collision_iterations"])):
        current_outer_mesh = numpy_to_meshlib_mesh(adapted_outer, faces)
        current_outer_part = mr.MeshPart(current_outer_mesh)
        current_thicknesses = np.linalg.norm(adapted_outer - inner_points, axis=1)
        target_thicknesses = current_thicknesses.copy()
        seed_vertices = []
        direct_changed = 0
        changed = 0

        for vertex_id, (inner, outer) in enumerate(zip(inner_points, adapted_outer)):
            hit_dist = detect_segment_collision(
                current_outer_part,
                inner,
                outer,
                ignored_faces[vertex_id],
                cfg,
            )
            if hit_dist is None:
                continue

            growth = outer - inner
            current_dist = float(np.linalg.norm(growth))
            if current_dist < 1e-12:
                continue

            new_dist = max(min_thickness, safety * hit_dist)
            if new_dist >= current_dist - 1e-9:
                continue

            target_thicknesses[vertex_id] = min(target_thicknesses[vertex_id], new_dist)
            seed_vertices.append(vertex_id)
            last_hit_distances[vertex_id] = hit_dist
            direct_changed += 1

        target_thicknesses = propagate_height_jump_limits(
            target_thicknesses,
            seed_vertices,
            vertex_neighbors,
            inner_points,
            cfg,
        )

        for vertex_id, target_dist in enumerate(target_thicknesses):
            inner = inner_points[vertex_id]
            outer = adapted_outer[vertex_id]
            growth = outer - inner
            current_dist = float(np.linalg.norm(growth))
            if current_dist < 1e-12:
                continue
            new_dist = max(min_thickness, min(float(target_dist), current_dist))
            if new_dist >= current_dist - 1e-9:
                continue
            adapted_outer[vertex_id] = inner + growth / current_dist * new_dist
            collision_counts[vertex_id] += 1
            changed += 1

        print(
            f"Adaptive collision iteration {iteration + 1}: "
            f"direct hits = {direct_changed}, shrunk points incl. neighbors = {changed}"
        )
        if changed == 0:
            break

        before_smooth = adapted_outer.copy()
        adapted_outer = smooth_outer_after_hi_loop(adapted_outer, faces, cfg)
        if cfg["smooth_outer_after_hi_loop"]:
            max_move = float(np.max(np.linalg.norm(adapted_outer - before_smooth, axis=1)))
            print(
                f"  hi-loop outer smoothing applied: "
                f"iters = {cfg['hi_loop_outer_smooth_iters']}, "
                f"factor = {cfg['hi_loop_outer_smooth_factor']}, "
                f"max point move = {max_move:.6g}"
            )

    print(f"Adaptive collision changed vertices: {np.count_nonzero(collision_counts)}")
    return adapted_outer, collision_counts, last_hit_distances


def prism_signed_volume(p0, p1, p2, p3, p4, p5):
    def tet6(a, b, c, d):
        return float(np.dot(d - a, np.cross(b - a, c - a)))

    # One standard tetrahedral decomposition of a triangular prism.
    return (
        tet6(p0, p1, p2, p5)
        + tet6(p0, p1, p5, p4)
        + tet6(p0, p4, p5, p3)
    ) / 6.0


def build_wedges(faces, num_inner_points):
    wedges = np.empty((len(faces), 6), dtype=np.int64)
    wedges[:, 0:3] = faces
    wedges[:, 3:6] = faces + num_inner_points
    return wedges


def write_legacy_vtk_wedges(path, points, wedges, labels=None, local_thicknesses=None, collision_counts=None):
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write("MeshLib offset-projection WEDGE boundary layer\n")
        f.write("ASCII\n")
        f.write("DATASET UNSTRUCTURED_GRID\n")
        f.write(f"POINTS {len(points)} float\n")
        for p in points:
            f.write(f"{p[0]:.9g} {p[1]:.9g} {p[2]:.9g}\n")

        f.write(f"CELLS {len(wedges)} {len(wedges) * 7}\n")
        for w in wedges:
            f.write(f"6 {w[0]} {w[1]} {w[2]} {w[3]} {w[4]} {w[5]}\n")

        f.write(f"CELL_TYPES {len(wedges)}\n")
        for _ in wedges:
            f.write("13\n")

        if labels is not None or local_thicknesses is not None or collision_counts is not None:
            f.write(f"POINT_DATA {len(points)}\n")

        if labels is not None:
            # Store per-point projection method for outer points:
            # 0=inner point, 1=ray, 2=closest, 3=raw-normal, -1=other/failure label.
            label_to_code = {"ray": 1, "closest": 2, "raw-normal": 3}
            codes = np.zeros(len(points), dtype=np.int32)
            n_inner = len(labels)
            outer_codes = [label_to_code.get(label, -1) for label in labels]
            codes[n_inner:] = outer_codes

            f.write("SCALARS projection_method int 1\n")
            f.write("LOOKUP_TABLE default\n")
            for code in codes:
                f.write(f"{int(code)}\n")

        if local_thicknesses is not None:
            values = np.hstack([local_thicknesses, local_thicknesses])
            f.write("SCALARS local_thickness float 1\n")
            f.write("LOOKUP_TABLE default\n")
            for value in values:
                f.write(f"{float(value):.9g}\n")

        if collision_counts is not None:
            values = np.hstack([collision_counts, collision_counts])
            f.write("SCALARS collision_shrink_count int 1\n")
            f.write("LOOKUP_TABLE default\n")
            for value in values:
                f.write(f"{int(value)}\n")


def write_legacy_vtk_surface(path, points, faces):
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write("MeshLib generated offset iso-surface\n")
        f.write("ASCII\n")
        f.write("DATASET POLYDATA\n")
        f.write(f"POINTS {len(points)} float\n")
        for p in points:
            f.write(f"{p[0]:.9g} {p[1]:.9g} {p[2]:.9g}\n")

        f.write(f"POLYGONS {len(faces)} {len(faces) * 4}\n")
        for a, b, c in faces:
            f.write(f"3 {a} {b} {c}\n")


def write_collision_points_vtk(path, points, local_thicknesses, collision_counts, hit_distances):
    selected = np.nonzero(collision_counts > 0)[0]
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write("Adaptive collision shrink points\n")
        f.write("ASCII\n")
        f.write("DATASET POLYDATA\n")
        f.write(f"POINTS {len(selected)} float\n")
        for idx in selected:
            p = points[idx]
            f.write(f"{p[0]:.9g} {p[1]:.9g} {p[2]:.9g}\n")

        f.write(f"VERTICES {len(selected)} {len(selected) * 2}\n")
        for i in range(len(selected)):
            f.write(f"1 {i}\n")

        f.write(f"POINT_DATA {len(selected)}\n")
        f.write("SCALARS original_vertex_id int 1\n")
        f.write("LOOKUP_TABLE default\n")
        for idx in selected:
            f.write(f"{int(idx)}\n")

        f.write("SCALARS local_thickness float 1\n")
        f.write("LOOKUP_TABLE default\n")
        for idx in selected:
            f.write(f"{float(local_thicknesses[idx]):.9g}\n")

        f.write("SCALARS collision_shrink_count int 1\n")
        f.write("LOOKUP_TABLE default\n")
        for idx in selected:
            f.write(f"{int(collision_counts[idx])}\n")

        f.write("SCALARS last_hit_distance float 1\n")
        f.write("LOOKUP_TABLE default\n")
        for idx in selected:
            value = hit_distances[idx]
            f.write(f"{float(value) if np.isfinite(value) else -1.0:.9g}\n")


def write_collision_log_csv(path, local_thicknesses, collision_counts, hit_distances):
    selected = np.nonzero(collision_counts > 0)[0]
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write("vertex_id,local_thickness,collision_shrink_count,last_hit_distance\n")
        for idx in selected:
            hit = hit_distances[idx]
            hit_text = f"{float(hit):.9g}" if np.isfinite(hit) else ""
            f.write(
                f"{int(idx)},{float(local_thicknesses[idx]):.9g},"
                f"{int(collision_counts[idx])},{hit_text}\n"
            )


def report_projection_labels(labels):
    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1

    print("Projection method counts:")
    for label in sorted(counts):
        print(f"  {label}: {counts[label]}")


def report_prism_quality(points, wedges, min_volume):
    bad = 0
    min_seen = None

    for w in wedges:
        p = points[w]
        volume = prism_signed_volume(*p)
        min_seen = volume if min_seen is None else min(min_seen, volume)
        if volume <= min_volume:
            bad += 1

    print(f"Prism min signed volume: {min_seen:.9g}")
    print(f"Prisms with volume <= {min_volume:g}: {bad}/{len(wedges)}")


def run(cfg):
    if not os.path.exists(cfg["input_surface"]):
        raise FileNotFoundError(cfg["input_surface"])

    print(f"Loading input surface: {cfg['input_surface']}")
    inner_mesh = load_surface_mesh(cfg["input_surface"])
    inner_points, inner_faces = mesh_to_numpy(inner_mesh)
    print(f"Input vertices: {len(inner_points)}")
    print(f"Input triangles: {len(inner_faces)}")

    normals = compute_area_weighted_vertex_normals(
        inner_points,
        inner_faces,
        flip=cfg["flip_normals"],
    )
    if cfg["pre_offset_smooth_normals"]:
        print(
            "Smoothing pre-offset growth normals: "
            f"iters={cfg['pre_normal_smooth_iters']}, factor={cfg['pre_normal_smooth_factor']}"
        )
        normals = smooth_vectors_on_surface(
            normals,
            inner_faces,
            int(cfg["pre_normal_smooth_iters"]),
            float(cfg["pre_normal_smooth_factor"]),
        )

    print("Building MeshLib offset reference surface...")
    offset_mesh = build_offset_surface(inner_mesh, cfg["thickness"], cfg)

    if cfg["save_offset_surface"]:
        print(f"Saving offset debug surface: {cfg['offset_surface_output']}")
        mr.saveMesh(offset_mesh, cfg["offset_surface_output"])

    if cfg["save_offset_surface_vtk"]:
        offset_points, offset_faces = mesh_to_numpy(offset_mesh)
        print(f"Saving offset debug VTK surface: {cfg['offset_surface_vtk_output']}")
        write_legacy_vtk_surface(
            cfg["offset_surface_vtk_output"],
            offset_points,
            offset_faces,
        )

    print("Projecting inner vertices onto the offset surface...")
    outer_points, labels = project_outer_vertices(
        offset_mesh,
        inner_points,
        normals,
        float(cfg["thickness"]),
        cfg,
    )
    report_projection_labels(labels)

    outer_points, collision_counts, hit_distances = adapt_outer_points_against_self_intersection(
        inner_points,
        outer_points,
        inner_faces,
        cfg,
    )
    outer_points = smooth_outer_points_constrained(
        inner_points,
        outer_points,
        inner_faces,
        cfg,
    )
    local_thicknesses = np.linalg.norm(outer_points - inner_points, axis=1)

    if cfg["collision_log_csv"]:
        print(f"Writing collision CSV: {cfg['collision_log_csv']}")
        write_collision_log_csv(
            cfg["collision_log_csv"],
            local_thicknesses,
            collision_counts,
            hit_distances,
        )

    if cfg["save_collision_points_vtk"]:
        print(f"Writing collision points VTK: {cfg['collision_points_vtk_output']}")
        write_collision_points_vtk(
            cfg["collision_points_vtk_output"],
            inner_points,
            local_thicknesses,
            collision_counts,
            hit_distances,
        )

    all_points = np.vstack([inner_points, outer_points])
    wedges = build_wedges(inner_faces, len(inner_points))

    report_prism_quality(all_points, wedges, float(cfg["min_prism_volume"]))

    print(f"Writing WEDGE VTK: {cfg['output_wedge_vtk']}")
    write_legacy_vtk_wedges(
        cfg["output_wedge_vtk"],
        all_points,
        wedges,
        labels,
        local_thicknesses,
        collision_counts,
    )
    print("Done.")


if __name__ == "__main__":
    run(CONFIG)
