"""Prepare dense water Gaussians over floor Gaussians.

This script is intentionally geometry-only. It estimates a floor plane from
the trained Gaussian centers, selects the Gaussians that belong to that plane,
and lays a dense water grid slightly above them.

Outputs:
  - floor_gaussians_preview.ply: selected floor Gaussian centers, green.
  - water_gaussians_preview.ply: generated water centers, blue.
  - water_gaussians_3dgs.ply: loadable GaussianModel-format PLY.
  - water_gaussians.npz: arrays for the procedural water renderer.
  - water_gaussians_meta.json: plane, basis, counts, and parameters.
"""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

from scene.colmap_loader import (
    qvec2rotmat,
    read_extrinsics_binary,
    read_extrinsics_text,
)


SH_C0 = 0.28209479177387814


def sigmoid_inverse(x):
    x = np.clip(x, 1.0e-6, 1.0 - 1.0e-6)
    return np.log(x / (1.0 - x))


def normalize(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    if n < 1.0e-12:
        raise ValueError("zero-length vector")
    return v / n


def read_cfg_arg(model_path, name, default=None):
    cfg_path = Path(model_path) / "cfg_args"
    if not cfg_path.exists():
        return default
    text = cfg_path.read_text()
    namespace = eval(text, {"Namespace": argparse.Namespace})
    return getattr(namespace, name, default)


def find_point_cloud(model_path, iteration):
    pc_root = Path(model_path) / "point_cloud"
    if iteration == -1:
        iterations = []
        for path in pc_root.glob("iteration_*"):
            try:
                iterations.append(int(path.name.split("_")[-1]))
            except ValueError:
                pass
        if not iterations:
            raise FileNotFoundError(f"No iteration_* directories in {pc_root}")
        iteration = max(iterations)
    path = pc_root / f"iteration_{iteration}" / "point_cloud.ply"
    if not path.exists():
        raise FileNotFoundError(path)
    return path, iteration


def load_gaussian_ply(path):
    ply = PlyData.read(path)
    vertex = ply.elements[0]
    names = [p.name for p in vertex.properties]
    xyz = np.stack([np.asarray(vertex[k], dtype=np.float64) for k in ("x", "y", "z")], axis=1)
    out = {"xyz": xyz, "properties": names}
    if all(f"scale_{i}" in names for i in range(3)):
        out["scales_log"] = np.stack(
            [np.asarray(vertex[f"scale_{i}"], dtype=np.float64) for i in range(3)],
            axis=1,
        )
    if all(f"rot_{i}" in names for i in range(4)):
        out["rotations"] = np.stack(
            [np.asarray(vertex[f"rot_{i}"], dtype=np.float64) for i in range(4)],
            axis=1,
        )
    return out


def camera_centers_and_image_up_from_colmap(source_path):
    source_path = Path(source_path)
    if not source_path:
        return None, None
    sparse = source_path / "sparse"
    image_bin = sparse / "images.bin"
    image_txt = sparse / "images.txt"
    try:
        images = read_extrinsics_binary(str(image_bin))
    except Exception:
        if not image_txt.exists():
            return None, None
        images = read_extrinsics_text(str(image_txt))

    centers = []
    image_ups = []
    for image in images.values():
        r_cw = qvec2rotmat(image.qvec)
        r_wc = r_cw.T
        t = np.asarray(image.tvec, dtype=np.float64)
        center = -r_wc @ t
        centers.append(center)
        image_ups.append(-r_wc[:, 1])
    if not centers:
        return None, None
    image_up = normalize(np.mean(np.stack(image_ups, axis=0), axis=0))
    return np.stack(centers, axis=0), image_up


def camera_centers_from_colmap(source_path):
    centers, _ = camera_centers_and_image_up_from_colmap(source_path)
    return centers


def pca_plane(points):
    center = points.mean(axis=0)
    x = points - center
    cov = (x.T @ x) / max(points.shape[0] - 1, 1)
    values, vectors = np.linalg.eigh(cov)
    order = np.argsort(values)
    normal = normalize(vectors[:, order[0]])
    return normal, center, values[order]


def estimate_up(xyz, camera_centers=None, camera_image_up=None, manual_up=None):
    if manual_up is not None:
        return normalize(manual_up), "manual"
    if camera_image_up is not None:
        return normalize(camera_image_up), "camera_image_up"
    if camera_centers is not None and camera_centers.shape[0] >= 3:
        centered = camera_centers - camera_centers.mean(axis=0, keepdims=True)
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        up = normalize(vh[-1])
        if np.median(camera_centers @ up) < np.median(xyz @ up):
            up = -up
        return up, "camera_pca"
    normal, _, _ = pca_plane(xyz)
    return normal, "global_pca"


def make_basis(normal):
    normal = normalize(normal)
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(ref @ normal)) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    tangent_x = normalize(np.cross(ref, normal))
    tangent_y = normalize(np.cross(normal, tangent_x))
    return tangent_x, tangent_y, normal


def footprint_mask_from_cameras(xy, camera_centers, basis, margin):
    if camera_centers is None or camera_centers.shape[0] == 0:
        return np.ones(xy.shape[0], dtype=bool)
    tx, ty, _ = basis
    cam_xy = np.stack([camera_centers @ tx, camera_centers @ ty], axis=1)
    return (
        (xy[:, 0] >= cam_xy[:, 0].min() - margin)
        & (xy[:, 0] <= cam_xy[:, 0].max() + margin)
        & (xy[:, 1] >= cam_xy[:, 1].min() - margin)
        & (xy[:, 1] <= cam_xy[:, 1].max() + margin)
    )


def fit_floor_plane_trimmed(
    xyz,
    up_hint,
    camera_centers=None,
    floor_percentile=25.0,
    height_band=0.25,
    distance_threshold=0.08,
    camera_footprint_margin=2.0,
    iterations=4,
):
    tx, ty, up_hint = make_basis(up_hint)
    xy_hint = np.stack([xyz @ tx, xyz @ ty], axis=1)
    footprint = footprint_mask_from_cameras(
        xy_hint, camera_centers, (tx, ty, up_hint), camera_footprint_margin
    )
    if footprint.sum() < 100:
        footprint[:] = True

    height = xyz @ up_hint
    source_height = height[footprint]
    level = float(np.percentile(source_height, floor_percentile))
    initial = footprint & (np.abs(height - level) <= height_band)
    if initial.sum() < 200:
        residual = np.abs(height - level)
        cutoff = np.percentile(residual[footprint], 10.0)
        initial = footprint & (residual <= cutoff)

    selected = initial.copy()
    normal = up_hint.copy()
    point = xyz[selected].mean(axis=0)
    for _ in range(iterations):
        if selected.sum() < 20:
            break
        normal, point, _ = pca_plane(xyz[selected])
        if normal @ up_hint < 0:
            normal = -normal
        dist = (xyz - point) @ normal
        selected = footprint & (np.abs(dist) <= distance_threshold)
        if selected.sum() < 200:
            selected = footprint & (np.abs(dist) <= distance_threshold * 2.0)

    dist = (xyz - point) @ normal
    floor_mask = footprint & (np.abs(dist) <= distance_threshold)
    if floor_mask.sum() < 200:
        floor_mask = footprint & (np.abs(dist) <= distance_threshold * 2.0)
    tx, ty, normal = make_basis(normal)
    return {
        "normal": normal,
        "point": point,
        "tangent_x": tx,
        "tangent_y": ty,
        "floor_mask": floor_mask,
        "initial_mask": initial,
        "footprint_mask": footprint,
        "distance": dist,
        "up_hint": up_hint,
        "height_level": level,
    }


def dilate_mask(mask, radius):
    if radius <= 0:
        return mask
    padded = np.pad(mask, radius, mode="constant", constant_values=False)
    out = np.zeros_like(mask, dtype=bool)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy <= radius * radius:
                out |= padded[
                    radius + dy : radius + dy + mask.shape[0],
                    radius + dx : radius + dx + mask.shape[1],
                ]
    return out


def interpolate_floor_heights(
    query_xy,
    floor_xy,
    floor_heights,
    mode,
    knn,
    chunk_size,
):
    if mode == "plane":
        return None

    try:
        from scipy.spatial import cKDTree
    except ImportError as exc:
        raise RuntimeError(
            f"--water_height_mode {mode} requires scipy. "
            "Install scipy or use --water_height_mode plane."
        ) from exc

    query_xy = np.asarray(query_xy, dtype=np.float64)
    floor_xy = np.asarray(floor_xy, dtype=np.float64)
    floor_heights = np.asarray(floor_heights, dtype=np.float64)
    tree = cKDTree(floor_xy)
    out = np.empty(query_xy.shape[0], dtype=np.float64)

    if mode == "nearest":
        k = 1
    else:
        k = max(1, min(int(knn), floor_xy.shape[0]))

    for start in range(0, query_xy.shape[0], chunk_size):
        end = min(start + chunk_size, query_xy.shape[0])
        distances, indices = tree.query(query_xy[start:end], k=k)
        if k == 1:
            out[start:end] = floor_heights[indices]
        else:
            distances = np.maximum(distances, 1.0e-6)
            weights = 1.0 / (distances * distances)
            out[start:end] = (
                weights * floor_heights[indices]
            ).sum(axis=1) / weights.sum(axis=1)
    return out


def make_water_arrays(
    positions,
    plane_xy,
    normal,
    tangent_x,
    tangent_y,
    spacing,
    radius,
    radius_scale,
    opacity,
    thickness,
    bbox,
    grid_shape,
    occupancy_radius=None,
    bbox_padding=0.0,
    height_mode="plane",
    height_knn=0,
    placement_mode="grid",
):
    if radius is None:
        radius = radius_scale * spacing

    n = positions.shape[0]
    scales = np.full((n, 3), [radius, radius, thickness], dtype=np.float32)
    rotations = np.tile(
        rotation_to_quaternion(np.stack([tangent_x, tangent_y, normal], axis=1)),
        (n, 1),
    )
    opacities = np.full((n, 1), opacity, dtype=np.float32)
    colors = np.full((n, 3), [0.72, 0.86, 1.0], dtype=np.float32)
    normals = np.tile(normal.astype(np.float32), (n, 1))
    return {
        "positions": positions.astype(np.float32),
        "plane_xy": plane_xy.astype(np.float32),
        "scales": scales.astype(np.float32),
        "rotations": rotations.astype(np.float32),
        "opacities": opacities.astype(np.float32),
        "colors": colors.astype(np.float32),
        "normals_world": normals.astype(np.float32),
        "bbox": [float(v) for v in bbox],
        "grid_shape": [int(v) for v in grid_shape],
        "spacing": float(spacing),
        "radius": float(radius),
        "occupancy_radius": None if occupancy_radius is None else float(occupancy_radius),
        "bbox_padding": float(bbox_padding),
        "water_height_mode": height_mode,
        "water_height_knn": int(height_knn),
        "placement_mode": placement_mode,
    }


def build_water_on_floor_gaussians(
    floor_xyz,
    plane,
    spacing,
    water_offset,
    radius,
    radius_scale,
    opacity,
    thickness,
):
    normal = plane["normal"]
    tx = plane["tangent_x"]
    ty = plane["tangent_y"]
    xy = np.stack([floor_xyz @ tx, floor_xyz @ ty], axis=1)
    x_min, y_min = xy.min(axis=0)
    x_max, y_max = xy.max(axis=0)
    positions = floor_xyz + water_offset * normal[None]
    return make_water_arrays(
        positions=positions,
        plane_xy=xy,
        normal=normal,
        tangent_x=tx,
        tangent_y=ty,
        spacing=spacing,
        radius=radius,
        radius_scale=radius_scale,
        opacity=opacity,
        thickness=thickness,
        bbox=[x_min, y_min, x_max, y_max],
        grid_shape=[0, 0],
        height_mode="floor_gaussian",
        height_knn=1,
        placement_mode="floor",
    )


def build_water_grid(
    floor_xyz,
    plane,
    spacing,
    water_offset,
    radius,
    radius_scale,
    opacity,
    thickness,
    occupancy_dilate,
    occupancy_radius,
    fill_rectangle,
    max_points,
    bbox_padding,
    water_height_mode,
    water_height_knn,
    water_height_chunk,
):
    normal = plane["normal"]
    point = plane["point"]
    tx = plane["tangent_x"]
    ty = plane["tangent_y"]
    xy = np.stack([floor_xyz @ tx, floor_xyz @ ty], axis=1)
    floor_heights = floor_xyz @ normal
    x_min, y_min = xy.min(axis=0)
    x_max, y_max = xy.max(axis=0)
    if bbox_padding > 0.0:
        x_min -= bbox_padding
        y_min -= bbox_padding
        x_max += bbox_padding
        y_max += bbox_padding

    nx = max(1, int(math.ceil((x_max - x_min) / spacing)))
    ny = max(1, int(math.ceil((y_max - y_min) / spacing)))
    actual_spacing = float(spacing)
    if nx * ny > max_points:
        scale = math.sqrt((nx * ny) / float(max_points))
        actual_spacing *= scale
        nx = max(1, int(math.ceil((x_max - x_min) / actual_spacing)))
        ny = max(1, int(math.ceil((y_max - y_min) / actual_spacing)))

    xs = x_min + (np.arange(nx, dtype=np.float64) + 0.5) * actual_spacing
    ys = y_min + (np.arange(ny, dtype=np.float64) + 0.5) * actual_spacing
    xx, yy = np.meshgrid(xs, ys)

    if fill_rectangle:
        wet = np.ones((ny, nx), dtype=bool)
    elif occupancy_radius is not None and occupancy_radius > 0.0:
        try:
            from scipy.spatial import cKDTree
        except ImportError as exc:
            raise RuntimeError(
                "--occupancy_radius requires scipy. Install scipy or use "
                "--occupancy_dilate instead."
            ) from exc

        grid_xy = np.stack([xx.reshape(-1), yy.reshape(-1)], axis=1)
        tree = cKDTree(xy)
        distances, _ = tree.query(
            grid_xy,
            k=1,
            distance_upper_bound=float(occupancy_radius),
        )
        wet = (distances <= float(occupancy_radius)).reshape(ny, nx)
    else:
        occ = np.zeros((ny, nx), dtype=bool)
        ci = np.floor((xy[:, 0] - x_min) / actual_spacing).astype(np.int64)
        cj = np.floor((xy[:, 1] - y_min) / actual_spacing).astype(np.int64)
        valid = (ci >= 0) & (ci < nx) & (cj >= 0) & (cj < ny)
        occ[cj[valid], ci[valid]] = True
        wet = dilate_mask(occ, occupancy_dilate)

    water_xy = np.stack([xx[wet], yy[wet]], axis=1)
    plane_origin_dot = float(point @ normal)
    water_heights = interpolate_floor_heights(
        water_xy,
        xy,
        floor_heights,
        mode=water_height_mode,
        knn=water_height_knn,
        chunk_size=water_height_chunk,
    )
    if water_heights is None:
        water_heights = np.full(water_xy.shape[0], plane_origin_dot, dtype=np.float64)
    positions = (
        water_xy[:, 0:1] * tx[None]
        + water_xy[:, 1:2] * ty[None]
        + (water_heights[:, None] + water_offset) * normal[None]
    )
    return make_water_arrays(
        positions=positions,
        plane_xy=water_xy,
        normal=normal,
        tangent_x=tx,
        tangent_y=ty,
        spacing=actual_spacing,
        radius=radius,
        radius_scale=radius_scale,
        opacity=opacity,
        thickness=thickness,
        bbox=[x_min, y_min, x_max, y_max],
        grid_shape=[ny, nx],
        occupancy_radius=occupancy_radius,
        bbox_padding=bbox_padding,
        height_mode=water_height_mode,
        height_knn=water_height_knn,
        placement_mode="grid",
    )


def rotation_to_quaternion(matrix):
    m = np.asarray(matrix, dtype=np.float64)
    trace = np.trace(m)
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    else:
        idx = int(np.argmax(np.diag(m)))
        if idx == 0:
            s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
            qw = (m[2, 1] - m[1, 2]) / s
            qx = 0.25 * s
            qy = (m[0, 1] + m[1, 0]) / s
            qz = (m[0, 2] + m[2, 0]) / s
        elif idx == 1:
            s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
            qw = (m[0, 2] - m[2, 0]) / s
            qx = (m[0, 1] + m[1, 0]) / s
            qy = 0.25 * s
            qz = (m[1, 2] + m[2, 1]) / s
        else:
            s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
            qw = (m[1, 0] - m[0, 1]) / s
            qx = (m[0, 2] + m[2, 0]) / s
            qy = (m[1, 2] + m[2, 1]) / s
            qz = 0.25 * s
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    if q[0] < 0:
        q = -q
    return normalize(q).astype(np.float32)


def write_preview_ply(path, positions, color):
    positions = np.asarray(positions, dtype=np.float32)
    colors = np.tile(np.asarray(color, dtype=np.uint8), (positions.shape[0], 1))
    dtype = [
        ("x", "f4"),
        ("y", "f4"),
        ("z", "f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
    ]
    data = np.empty(positions.shape[0], dtype=dtype)
    data["x"], data["y"], data["z"] = positions[:, 0], positions[:, 1], positions[:, 2]
    data["red"], data["green"], data["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]
    PlyData([PlyElement.describe(data, "vertex")]).write(path)


def write_3dgs_ply(path, water, sh_degree):
    xyz = water["positions"].astype(np.float32)
    n = xyz.shape[0]
    normals = np.zeros_like(xyz, dtype=np.float32)
    colors = water["colors"].astype(np.float32)
    f_dc = ((colors - 0.5) / SH_C0).astype(np.float32)
    rest_count = 3 * ((sh_degree + 1) ** 2 - 1)
    f_rest = np.zeros((n, rest_count), dtype=np.float32)
    opacity = sigmoid_inverse(water["opacities"].reshape(-1)).astype(np.float32)[:, None]
    scales = np.log(np.clip(water["scales"], 1.0e-6, None)).astype(np.float32)
    rotations = water["rotations"].astype(np.float32)

    names = ["x", "y", "z", "nx", "ny", "nz"]
    names += [f"f_dc_{i}" for i in range(3)]
    names += [f"f_rest_{i}" for i in range(rest_count)]
    names += ["opacity", "scale_0", "scale_1", "scale_2"]
    names += ["rot_0", "rot_1", "rot_2", "rot_3"]
    dtype = [(name, "f4") for name in names]
    data = np.empty(n, dtype=dtype)
    attrs = np.concatenate(
        [xyz, normals, f_dc, f_rest, opacity, scales, rotations],
        axis=1,
    )
    data[:] = list(map(tuple, attrs))
    PlyData([PlyElement.describe(data, "vertex")]).write(path)


def main():
    parser = argparse.ArgumentParser(description="Fit floor plane and prepare water Gaussians")
    parser.add_argument("-m", "--model_path", required=True)
    parser.add_argument("-s", "--source_path", default=None)
    parser.add_argument("--iteration", type=int, default=-1)
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--sh_degree", type=int, default=None)
    parser.add_argument("--up", nargs=3, type=float, default=None)
    parser.add_argument("--floor_percentile", type=float, default=10.0)
    parser.add_argument("--height_band", type=float, default=0.25)
    parser.add_argument("--distance_threshold", type=float, default=0.08)
    parser.add_argument("--camera_footprint_margin", type=float, default=2.0)
    parser.add_argument("--pca_iterations", type=int, default=4)
    parser.add_argument("--spacing", type=float, default=0.012)
    parser.add_argument("--water_offset", type=float, default=0.02)
    parser.add_argument("--water_radius", type=float, default=0.006)
    parser.add_argument("--water_radius_scale", type=float, default=0.6)
    parser.add_argument("--water_thickness", type=float, default=0.006)
    parser.add_argument("--water_opacity", type=float, default=0.75)
    parser.add_argument("--occupancy_dilate", type=int, default=2)
    parser.add_argument("--occupancy_radius", type=float, default=None)
    parser.add_argument("--fill_rectangle", action="store_true")
    parser.add_argument("--max_points", type=int, default=2000000)
    parser.add_argument("--water_bbox_padding", type=float, default=0.0)
    parser.add_argument("--water_height_mode", choices=["plane", "nearest", "knn"], default="plane")
    parser.add_argument("--water_height_knn", type=int, default=8)
    parser.add_argument("--water_height_chunk", type=int, default=200000)
    parser.add_argument("--placement_mode", choices=["grid", "floor"], default="grid")
    args = parser.parse_args()

    source_path = args.source_path or read_cfg_arg(args.model_path, "source_path", None)
    if source_path:
        source_path = os.path.abspath(source_path)
    sh_degree = args.sh_degree
    if sh_degree is None:
        sh_degree = int(read_cfg_arg(args.model_path, "sh_degree", 3))

    pc_path, iteration = find_point_cloud(args.model_path, args.iteration)
    out_dir = Path(args.out_dir or (Path(args.model_path) / "water_gaussians_pca"))
    out_dir.mkdir(parents=True, exist_ok=True)

    gaussian = load_gaussian_ply(pc_path)
    xyz = gaussian["xyz"]
    camera_centers, camera_image_up = (
        camera_centers_and_image_up_from_colmap(source_path) if source_path else (None, None)
    )
    up_hint, up_source = estimate_up(
        xyz,
        camera_centers=camera_centers,
        camera_image_up=camera_image_up,
        manual_up=args.up,
    )
    plane = fit_floor_plane_trimmed(
        xyz,
        up_hint,
        camera_centers=camera_centers,
        floor_percentile=args.floor_percentile,
        height_band=args.height_band,
        distance_threshold=args.distance_threshold,
        camera_footprint_margin=args.camera_footprint_margin,
        iterations=args.pca_iterations,
    )
    floor_xyz = xyz[plane["floor_mask"]]
    if floor_xyz.shape[0] == 0:
        raise RuntimeError("No floor Gaussians selected; loosen thresholds.")

    if args.placement_mode == "floor":
        water = build_water_on_floor_gaussians(
            floor_xyz,
            plane,
            spacing=args.spacing,
            water_offset=args.water_offset,
            radius=args.water_radius,
            radius_scale=args.water_radius_scale,
            opacity=args.water_opacity,
            thickness=args.water_thickness,
        )
    else:
        water = build_water_grid(
            floor_xyz,
            plane,
            spacing=args.spacing,
            water_offset=args.water_offset,
            radius=args.water_radius,
            radius_scale=args.water_radius_scale,
            opacity=args.water_opacity,
            thickness=args.water_thickness,
            occupancy_dilate=args.occupancy_dilate,
            occupancy_radius=args.occupancy_radius,
            fill_rectangle=args.fill_rectangle,
            max_points=args.max_points,
            bbox_padding=args.water_bbox_padding,
            water_height_mode=args.water_height_mode,
            water_height_knn=args.water_height_knn,
            water_height_chunk=args.water_height_chunk,
        )

    write_preview_ply(out_dir / "floor_gaussians_preview.ply", floor_xyz, [50, 220, 80])
    write_preview_ply(out_dir / "water_gaussians_preview.ply", water["positions"], [80, 170, 255])
    write_3dgs_ply(out_dir / "water_gaussians_3dgs.ply", water, sh_degree)
    np.savez_compressed(
        out_dir / "water_gaussians.npz",
        positions=water["positions"],
        plane_xy=water["plane_xy"],
        scales=water["scales"],
        rotations=water["rotations"],
        opacities=water["opacities"],
        colors=water["colors"],
        normals_world=water["normals_world"],
        plane_normal=plane["normal"].astype(np.float32),
        plane_point=plane["point"].astype(np.float32),
        tangent_x=plane["tangent_x"].astype(np.float32),
        tangent_y=plane["tangent_y"].astype(np.float32),
    )

    distances = np.abs(plane["distance"][plane["floor_mask"]])
    meta = {
        "model_path": os.path.abspath(args.model_path),
        "source_path": source_path,
        "iteration": iteration,
        "point_cloud": str(pc_path),
        "up_source": up_source,
        "up_hint": up_hint.tolist(),
        "plane": {
            "normal": plane["normal"].tolist(),
            "point": plane["point"].tolist(),
            "tangent_x": plane["tangent_x"].tolist(),
            "tangent_y": plane["tangent_y"].tolist(),
            "height_level": float(plane["height_level"]),
            "mean_abs_distance": float(distances.mean()),
            "max_abs_distance": float(distances.max()),
        },
        "counts": {
            "scene_gaussians": int(xyz.shape[0]),
            "footprint_gaussians": int(plane["footprint_mask"].sum()),
            "initial_floor_candidates": int(plane["initial_mask"].sum()),
            "floor_gaussians": int(plane["floor_mask"].sum()),
            "water_gaussians": int(water["positions"].shape[0]),
        },
        "water": {
            "spacing": water["spacing"],
            "radius": water["radius"],
            "thickness": float(args.water_thickness),
            "offset": float(args.water_offset),
            "opacity": float(args.water_opacity),
            "placement_mode": water["placement_mode"],
            "occupancy_radius": water["occupancy_radius"],
            "occupancy_dilate": int(args.occupancy_dilate),
            "bbox_padding": water["bbox_padding"],
            "height_mode": water["water_height_mode"],
            "height_knn": water["water_height_knn"],
            "bbox": water["bbox"],
            "grid_shape": water["grid_shape"],
        },
    }
    (out_dir / "water_gaussians_meta.json").write_text(json.dumps(meta, indent=2))

    print(f"Loaded: {pc_path}")
    print(f"Up source: {up_source}, up={up_hint}")
    print(f"Plane normal: {plane['normal']}")
    print(f"Floor Gaussians: {plane['floor_mask'].sum():,} / {xyz.shape[0]:,}")
    print(f"Water Gaussians: {water['positions'].shape[0]:,}")
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
