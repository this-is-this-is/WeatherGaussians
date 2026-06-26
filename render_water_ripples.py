"""Render procedural shallow water and arbitrary ripple events.

This is intentionally separate from render.py. It does not run the RainyGS
height-map/SWE simulator; instead it creates water Gaussians over likely floor
Gaussians, perturbs their normals with analytic circular waves, and uses
SSR/refraction to determine water pixels.
"""

import argparse
import copy
import json
import math
import os

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, get_combined_args
from utils.graphics_utils import getProjectionMatrix, getWorld2View2
from rendering.procedural_water import (
    RippleEvent,
    apply_ripples,
    apply_ripples_torch,
    base_grid_to_torch,
    build_rain_streak_gaussians_torch,
    build_rain_tracks_torch,
    build_splash_gaussians_torch,
    build_base_water_grid,
    make_water_frame,
)
from utils.general_utils import safe_state


def save_rgb(img_tensor, path):
    img = img_tensor.clamp(0, 1).detach().cpu().permute(1, 2, 0).numpy()
    img = (img * 255).astype(np.uint8)
    Image.fromarray(img).save(path)


def save_gray(img_tensor, path):
    img = img_tensor.detach().float().cpu()
    if img.numel() == 0:
        return
    mn = float(img.min())
    mx = float(img.max())
    img = (img - mn) / (mx - mn + 1.0e-8)
    img = (img.numpy() * 255).astype(np.uint8)
    Image.fromarray(img).save(path)


def save_normal(normal_tensor, path):
    normal = normal_tensor.detach().cpu().permute(1, 2, 0).numpy()
    normal = ((normal + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    Image.fromarray(normal).save(path)


def make_video_preview(frame_dir, out_root, fps, preview_width=900):
    """Create lightweight preview videos from rendered RGB frame PNGs."""
    frame_paths = sorted(
        (
            path for path in os.scandir(frame_dir)
            if path.is_file() and path.name.lower().endswith(".png")
        ),
        key=lambda path: path.name,
    )
    if not frame_paths:
        print(f"Video preview skipped: no frames in {frame_dir}")
        return {}

    out_dir = os.path.join(out_root, "video_preview")
    os.makedirs(out_dir, exist_ok=True)
    prefix = f"{os.path.basename(out_root)}_{os.path.basename(frame_dir)}"
    pil_frames = []
    for entry in frame_paths:
        im = Image.open(entry.path).convert("RGB")
        width, height = im.size
        target_width = int(preview_width)
        if target_width > 0 and width > target_width:
            target_height = int(round(height * target_width / width))
            im = im.resize((target_width, target_height), Image.Resampling.LANCZOS)
        pil_frames.append(im)

    duration_ms = int(round(1000.0 / max(float(fps), 1.0e-6)))
    outputs = {}

    gif_path = os.path.join(out_dir, f"{prefix}.gif")
    pil_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    outputs["gif"] = gif_path

    apng_path = os.path.join(out_dir, f"{prefix}.png")
    pil_frames[0].save(
        apng_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
    )
    outputs["apng"] = apng_path

    try:
        import cv2

        mp4_path = os.path.join(out_dir, f"{prefix}_mp4v.mp4")
        arr = np.asarray(pil_frames[0])
        height, width = arr.shape[:2]
        writer = cv2.VideoWriter(
            mp4_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(fps),
            (width, height),
        )
        if writer.isOpened():
            for im in pil_frames:
                frame = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
                writer.write(frame)
            writer.release()
            outputs["mp4"] = mp4_path
        else:
            print("MP4 preview skipped: OpenCV VideoWriter did not open")
    except Exception as exc:
        print(f"MP4 preview skipped: {exc}")

    sheet_count = min(8, len(pil_frames))
    idxs = np.linspace(0, len(pil_frames) - 1, sheet_count).round().astype(int)
    thumbs = []
    for idx in idxs:
        im = pil_frames[int(idx)]
        thumb_w = min(225, im.width)
        thumb_h = int(round(im.height * thumb_w / im.width))
        thumbs.append(im.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS))
    sheet = Image.new(
        "RGB",
        (sum(im.width for im in thumbs), max(im.height for im in thumbs)),
        "white",
    )
    x = 0
    for im in thumbs:
        sheet.paste(im, (x, 0))
        x += im.width
    sheet_path = os.path.join(out_dir, f"{prefix}_contact_sheet.png")
    sheet.save(sheet_path)
    outputs["sheet"] = sheet_path

    print("Video preview outputs:")
    for kind, path in outputs.items():
        print(f"  {kind}: {path}")
    return outputs


def next_numbered_output_dir(model_path, prefix="test"):
    """Return the first non-existing model_path/prefixN directory."""
    idx = 1
    while True:
        candidate = os.path.join(model_path, f"{prefix}{idx}")
        if not os.path.exists(candidate):
            return candidate
        idx += 1


def load_water_npz_base_grid(path, color=None, opacity_scale=1.0):
    data = np.load(path)
    base_positions = data["positions"].astype(np.float32)
    if "plane_normal" in data.files:
        up = data["plane_normal"].astype(np.float64)
        up = up / (np.linalg.norm(up) + 1.0e-12)
    elif "normals_world" in data.files and data["normals_world"].shape[0] > 0:
        up = data["normals_world"].astype(np.float64).mean(axis=0)
        up = up / (np.linalg.norm(up) + 1.0e-12)
    else:
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    if "tangent_x" in data.files and "tangent_y" in data.files:
        tx = data["tangent_x"].astype(np.float64)
        ty = data["tangent_y"].astype(np.float64)
        tx = tx / (np.linalg.norm(tx) + 1.0e-12)
        ty = ty / (np.linalg.norm(ty) + 1.0e-12)
    else:
        tx, ty, up = make_water_frame(up)

    if "plane_xy" in data.files:
        plane_xy = data["plane_xy"].astype(np.float32)
    else:
        plane_xy = np.stack([base_positions @ tx, base_positions @ ty], axis=1).astype(np.float32)

    scales = data["scales"].astype(np.float32)
    rotations = data["rotations"].astype(np.float32)
    opacities = data["opacities"].astype(np.float32)
    opacities = np.clip(opacities * float(opacity_scale), 0.0, 0.99)
    colors = data["colors"].astype(np.float32)
    if color is not None:
        colors[:] = np.asarray(color, dtype=np.float32)[None]

    bbox = (
        float(plane_xy[:, 0].min()),
        float(plane_xy[:, 1].min()),
        float(plane_xy[:, 0].max()),
        float(plane_xy[:, 1].max()),
    )
    spacing = estimate_grid_spacing(plane_xy)
    water_surface_level = float(np.median(base_positions.astype(np.float64) @ up))

    return {
        "base_positions": base_positions,
        "plane_xy": plane_xy,
        "scales": scales,
        "rotations": rotations,
        "opacities": opacities,
        "colors": colors,
        "tangent_x": tx.astype(np.float32),
        "tangent_y": ty.astype(np.float32),
        "up": up.astype(np.float32),
        "water_level": water_surface_level,
        "water_surface_level": water_surface_level,
        "spacing": spacing,
        "bbox": bbox,
        "grid_shape": (0, 0),
        "candidate_count": int(base_positions.shape[0]),
        "footprint_count": int(base_positions.shape[0]),
        "auto_up": False,
        "point_count": int(base_positions.shape[0]),
        "source_npz": os.path.abspath(path),
    }


def estimate_grid_spacing(plane_xy):
    if plane_xy.shape[0] < 2:
        return 0.0
    xs = np.unique(np.round(plane_xy[:, 0].astype(np.float64), 6))
    ys = np.unique(np.round(plane_xy[:, 1].astype(np.float64), 6))
    diffs = []
    for values in (xs, ys):
        if values.shape[0] > 1:
            delta = np.diff(values)
            delta = delta[delta > 1.0e-6]
            if delta.shape[0] > 0:
                diffs.append(float(np.median(delta)))
    if diffs:
        return float(min(diffs))
    sample = plane_xy[: min(20000, plane_xy.shape[0])].astype(np.float64)
    center = sample.mean(axis=0, keepdims=True)
    distances = np.linalg.norm(sample - center, axis=1)
    return float(np.median(distances))


def build_height_occluders(gaussians, base_grid, min_height):
    normal = torch.tensor(base_grid["up"], dtype=torch.float32, device="cuda")
    normal = torch.nn.functional.normalize(normal, dim=0)
    water_level = torch.median(gaussians.get_xyz.new_tensor(base_grid["base_positions"]) @ normal)
    scene_height = gaussians.get_xyz @ normal - water_level
    mask = scene_height >= float(min_height)
    count = int(mask.sum())
    empty3 = torch.empty((0, 3), dtype=torch.float32, device="cuda")
    if count == 0:
        return {
            "positions": empty3,
            "opacities": torch.empty((0, 1), dtype=torch.float32, device="cuda"),
            "colors": empty3,
            "scales": empty3,
            "rotations": torch.empty((0, 4), dtype=torch.float32, device="cuda"),
            "normals_world": empty3,
            "count": 0,
            "water_level": float(water_level),
        }

    return {
        "positions": gaussians.get_xyz[mask].detach().contiguous(),
        "opacities": gaussians.get_opacity[mask].detach().contiguous(),
        "colors": torch.zeros((count, 3), dtype=torch.float32, device="cuda"),
        "scales": gaussians.get_scaling[mask].detach().contiguous(),
        "rotations": gaussians.get_rotation[mask].detach().contiguous(),
        "normals_world": gaussians.get_smallest_axis()[mask].detach().contiguous(),
        "count": count,
        "water_level": float(water_level),
    }


def event_from_values(values):
    x, y, start, amp, wavelength, speed, width, decay = [float(v) for v in values]
    return RippleEvent(
        center=(x, y),
        start=start,
        amplitude=amp,
        wavelength=wavelength,
        speed=speed,
        width=width,
        decay=decay,
    )


def world_event_from_values(values, base_grid):
    x, y, z, start, amp, wavelength, speed, width, decay = [float(v) for v in values]
    point = np.array([x, y, z], dtype=np.float64)
    tx = base_grid["tangent_x"].astype(np.float64)
    ty = base_grid["tangent_y"].astype(np.float64)
    center = (float(point @ tx), float(point @ ty))
    return RippleEvent(center, start, amp, wavelength, speed, width, decay)


def random_between(rng, lo, hi):
    lo = float(lo)
    hi = float(hi)
    if hi < lo:
        lo, hi = hi, lo
    if abs(hi - lo) < 1.0e-12:
        return lo
    return float(rng.uniform(lo, hi))


def build_random_events(args, base_grid, visible_mask=None):
    active_count = max(int(args.random_ripple_active_count), 0)
    finite_count = max(int(args.random_ripple_count), 0)
    if (active_count == 0 and finite_count == 0) or base_grid["point_count"] <= 0:
        return []

    xy_all = base_grid["plane_xy"].astype(np.float64)
    if visible_mask is not None and np.any(visible_mask):
        candidates = xy_all[visible_mask]
    else:
        candidates = xy_all
    if candidates.shape[0] == 0:
        return []

    rng = np.random.default_rng(int(args.random_ripple_seed))
    duration = max((int(args.num_frames) - 1) / max(float(args.fps), 1.0e-6), 0.0)
    lifetime = max(float(args.random_ripple_lifetime), 1.0e-6)
    if active_count > 0:
        count = max(active_count, int(math.ceil(active_count * (duration + lifetime) / lifetime)))
        starts = np.sort(rng.uniform(-lifetime, duration, size=count))
        centers = [
            candidates[int(rng.integers(0, candidates.shape[0]))].astype(np.float64)
            for _ in range(count)
        ]
    else:
        count = finite_count
        start_min = float(args.random_ripple_start_min)
        start_max = float(args.random_ripple_start_max)
        if start_max < start_min:
            start_max = max(start_min, duration * 0.75)
        starts = None

        min_distance = max(float(args.random_ripple_min_distance), 0.0)
        centers = []
        max_attempts = max(1000, count * 100)
        for _ in range(max_attempts):
            if len(centers) >= count:
                break
            center = candidates[int(rng.integers(0, candidates.shape[0]))]
            if min_distance > 0.0 and centers:
                dist = np.linalg.norm(np.asarray(centers) - center[None], axis=1)
                if np.any(dist < min_distance):
                    continue
            centers.append(center.astype(np.float64))

        while len(centers) < count:
            centers.append(candidates[int(rng.integers(0, candidates.shape[0]))].astype(np.float64))

    events = []
    for idx, center in enumerate(centers):
        start = float(starts[idx]) if starts is not None else random_between(rng, start_min, start_max)
        events.append(
            RippleEvent(
                center=(float(center[0]), float(center[1])),
                start=start,
                amplitude=random_between(
                    rng,
                    args.random_ripple_amplitude_min,
                    args.random_ripple_amplitude_max,
                ),
                wavelength=random_between(
                    rng,
                    args.random_ripple_wavelength_min,
                    args.random_ripple_wavelength_max,
                ),
                speed=random_between(
                    rng,
                    args.random_ripple_speed_min,
                    args.random_ripple_speed_max,
                ),
                width=random_between(
                    rng,
                    args.random_ripple_width_min,
                    args.random_ripple_width_max,
                ),
                decay=random_between(
                    rng,
                    args.random_ripple_decay_min,
                    args.random_ripple_decay_max,
                ),
                lifetime=lifetime if active_count > 0 else 0.0,
            )
        )
    return events


def build_events(args, base_grid, visible_mask=None):
    events = []
    for values in args.ripple_event or []:
        events.append(event_from_values(values))
    for values in args.ripple_event_world or []:
        events.append(world_event_from_values(values, base_grid))
    events.extend(build_random_events(args, base_grid, visible_mask=visible_mask))
    if args.ripple_center is not None:
        x, y = [float(v) for v in args.ripple_center]
        events.append(
            RippleEvent(
                center=(x, y),
                start=args.ripple_start,
                amplitude=args.ripple_amplitude,
                wavelength=args.ripple_wavelength,
                speed=args.ripple_speed,
                width=args.ripple_width,
                decay=args.ripple_decay,
            )
        )
    if args.ripple_center_world is not None:
        x, y, z = [float(v) for v in args.ripple_center_world]
        events.append(
            world_event_from_values(
                [
                    x,
                    y,
                    z,
                    args.ripple_start,
                    args.ripple_amplitude,
                    args.ripple_wavelength,
                    args.ripple_speed,
                    args.ripple_width,
                    args.ripple_decay,
                ],
                base_grid,
            )
        )
    if not events and not args.no_default_ripple and base_grid["point_count"] > 0:
        xy = base_grid["plane_xy"]
        center = tuple(np.median(xy, axis=0).astype(float).tolist())
        events.append(
            RippleEvent(
                center=center,
                start=0.0,
                amplitude=args.ripple_amplitude,
                wavelength=args.ripple_wavelength,
                speed=args.ripple_speed,
                width=args.ripple_width,
                decay=args.ripple_decay,
            )
        )
    return events


def event_to_json(event):
    return {
        "center": [float(event.center[0]), float(event.center[1])],
        "start": float(event.start),
        "amplitude": float(event.amplitude),
        "wavelength": float(event.wavelength),
        "speed": float(event.speed),
        "width": float(event.width),
        "decay": float(event.decay),
        "lifetime": float(getattr(event, "lifetime", 0.0)),
    }


def project_visible_count(base_grid, cam):
    pts = base_grid["base_positions"].astype(np.float64)
    if pts.shape[0] == 0:
        return 0
    view = cam.world_view_transform.detach().cpu().numpy()
    pts_cam = pts @ view[:3, :3] + view[3, :3]
    z = pts_cam[:, 2]
    valid = z > 1.0e-3
    if not np.any(valid):
        return 0
    u = pts_cam[:, 0] / np.maximum(z, 1.0e-6) * cam.Fx + cam.Cx
    v = pts_cam[:, 1] / np.maximum(z, 1.0e-6) * cam.Fy + cam.Cy
    onscreen = (
        valid
        & (u >= 0.0)
        & (u < float(cam.image_width))
        & (v >= 0.0)
        & (v < float(cam.image_height))
    )
    return int(onscreen.sum())


def project_visible_mask(base_grid, cams, screen_roi=None):
    pts = base_grid["base_positions"].astype(np.float64)
    visible = np.zeros((pts.shape[0],), dtype=bool)
    if pts.shape[0] == 0:
        return visible
    roi = None
    if screen_roi is not None:
        roi = [float(v) for v in screen_roi]
        if len(roi) != 4:
            roi = None
    for cam in cams:
        view = cam.world_view_transform.detach().cpu().numpy()
        pts_cam = pts @ view[:3, :3] + view[3, :3]
        z = pts_cam[:, 2]
        valid = z > 1.0e-3
        if not np.any(valid):
            continue
        u = pts_cam[:, 0] / np.maximum(z, 1.0e-6) * cam.Fx + cam.Cx
        v = pts_cam[:, 1] / np.maximum(z, 1.0e-6) * cam.Fy + cam.Cy
        onscreen = (
            valid
            & (u >= 0.0)
            & (u < float(cam.image_width))
            & (v >= 0.0)
            & (v < float(cam.image_height))
        )
        if roi is not None:
            xmin, ymin, xmax, ymax = roi
            if xmax < xmin:
                xmin, xmax = xmax, xmin
            if ymax < ymin:
                ymin, ymax = ymax, ymin
            u_norm = u / max(float(cam.image_width), 1.0)
            v_norm = v / max(float(cam.image_height), 1.0)
            onscreen &= (
                (u_norm >= xmin)
                & (u_norm <= xmax)
                & (v_norm >= ymin)
                & (v_norm <= ymax)
            )
        visible |= onscreen
    return visible


def plane_bbox_from_mask(base_grid, mask=None, fallback_bbox=None):
    if mask is not None and np.any(mask):
        xy = base_grid["plane_xy"].astype(np.float64)[mask]
        return (
            float(xy[:, 0].min()),
            float(xy[:, 1].min()),
            float(xy[:, 0].max()),
            float(xy[:, 1].max()),
        )
    if fallback_bbox is not None:
        return tuple(float(v) for v in fallback_bbox)
    return tuple(float(v) for v in base_grid["bbox"])


def normalize_np(vec, fallback=None):
    vec = np.asarray(vec, dtype=np.float64)
    norm = np.linalg.norm(vec)
    if norm < 1.0e-9:
        if fallback is None:
            fallback = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        return normalize_np(fallback)
    return vec / norm


def camera_axes_world(cam):
    w2c_rot = np.asarray(cam.R, dtype=np.float64).T
    right = normalize_np(w2c_rot[0], fallback=[1.0, 0.0, 0.0])
    down = normalize_np(w2c_rot[1], fallback=[0.0, -1.0, 0.0])
    forward = normalize_np(w2c_rot[2], fallback=[0.0, 0.0, 1.0])
    return right, down, forward


def estimate_motion_pivot(cam, base_grid, pivot_world=None, pivot_height=0.6):
    if pivot_world is not None:
        return np.asarray(pivot_world, dtype=np.float64)

    up = normalize_np(base_grid["up"])
    center = cam.camera_center.detach().cpu().numpy().astype(np.float64)
    _, _, forward = camera_axes_world(cam)
    water_level = float(base_grid["water_surface_level"])
    denom = float(np.dot(forward, up))
    if abs(denom) > 1.0e-5:
        t = (water_level - float(np.dot(center, up))) / denom
        if t > 0.0:
            return center + t * forward + up * float(pivot_height)

    positions = base_grid["base_positions"]
    if torch.is_tensor(positions):
        positions = positions.detach().cpu().numpy()
    pivot = np.median(np.asarray(positions, dtype=np.float64), axis=0)
    return pivot + up * float(pivot_height)


def make_look_at_camera(cam, center_world, target_world, up_hint):
    center = np.asarray(center_world, dtype=np.float64)
    target = np.asarray(target_world, dtype=np.float64)
    up_hint = normalize_np(up_hint)

    forward = normalize_np(target - center, fallback=camera_axes_world(cam)[2])
    right = np.cross(up_hint, forward)
    if np.linalg.norm(right) < 1.0e-7:
        right = camera_axes_world(cam)[0]
    right = normalize_np(right, fallback=camera_axes_world(cam)[0])
    cam_up = normalize_np(np.cross(forward, right), fallback=up_hint)

    # COLMAP camera coordinates use +z forward and +y downward.
    w2c_rot = np.stack([right, -cam_up, forward], axis=0)
    w2c_t = -w2c_rot @ center

    out = copy.copy(cam)
    out.R = w2c_rot.T.astype(np.float32)
    out.T = w2c_t.astype(np.float32)
    out.world_view_transform = torch.tensor(
        getWorld2View2(out.R, out.T, out.trans, out.scale),
        dtype=torch.float32,
        device=cam.world_view_transform.device,
    ).transpose(0, 1)
    out.projection_matrix = getProjectionMatrix(
        znear=out.znear,
        zfar=out.zfar,
        fovX=out.FoVx,
        fovY=out.FoVy,
    ).transpose(0, 1).to(device=out.world_view_transform.device)
    out.full_proj_transform = (
        out.world_view_transform.unsqueeze(0)
        .bmm(out.projection_matrix.unsqueeze(0))
        .squeeze(0)
    )
    out.camera_center = out.world_view_transform.inverse()[3, :3]
    return out


def make_motion_camera(cam, base_grid, args, frame_idx, frame_count):
    if args.camera_motion == "none":
        return cam

    up = normalize_np(base_grid["up"])
    base_center = cam.camera_center.detach().cpu().numpy().astype(np.float64)
    right, _, forward = camera_axes_world(cam)
    pivot = estimate_motion_pivot(
        cam,
        base_grid,
        pivot_world=args.camera_motion_pivot_world,
        pivot_height=args.camera_motion_pivot_height,
    )
    progress = 0.0 if frame_count <= 1 else float(frame_idx) / float(frame_count - 1)
    if not args.camera_motion_linear:
        progress = progress * progress * (3.0 - 2.0 * progress)

    center = (
        base_center
        + right * float(args.camera_motion_side) * progress
        + up * float(args.camera_motion_up) * progress
        + forward * float(args.camera_motion_forward) * progress
    )
    return make_look_at_camera(cam, center, pivot, up)


def rebuild_visible_water_grid(args, scene_xyz, camera_positions, base_grid, probe_cams):
    """Fallback for scenes where global floor heuristics put water off-screen."""
    best_grid = base_grid
    best_count = sum(project_visible_count(base_grid, cam) for cam in probe_cams)
    if best_count > 0:
        print(f"Water projection check: {best_count:,} points visible in selected view(s)")
        return base_grid

    up = base_grid["up"]
    qz_scene = scene_xyz @ up
    qz_cam = camera_positions @ up
    level_min = float(np.percentile(qz_scene, 25.0))
    level_max = float(np.percentile(qz_cam, 80.0))
    if level_max < level_min:
        level_min, level_max = level_max, level_min
    if abs(level_max - level_min) < 1.0e-4:
        level_max = level_min + 1.0

    levels = np.linspace(level_min, level_max, 15)
    for level in levels:
        trial = build_base_water_grid(
            scene_xyz,
            up=up,
            camera_positions=camera_positions,
            water_level=float(level),
            level_percentile=args.water_level_percentile,
            surface_band=args.surface_band,
            spacing=args.water_spacing,
            bbox=base_grid["bbox"],
            bbox_margin=0.0,
            camera_footprint_margin=args.camera_footprint_margin,
            use_camera_footprint=not args.no_camera_footprint,
            water_depth=args.water_depth,
            radius=args.water_radius,
            radius_scale=args.water_radius_scale,
            opacity=args.water_opacity,
            occupancy_dilate=args.occupancy_dilate,
            full_rectangle=True,
            max_points=args.max_water_points,
        )
        count = sum(project_visible_count(trial, cam) for cam in probe_cams)
        if count > best_count:
            best_count = count
            best_grid = trial

    if best_grid is not base_grid:
        print(
            "Water projection check: original grid was off-screen; "
            f"using visible fallback level={best_grid['water_level']:.4f}, "
            f"points={best_grid['point_count']:,}, projected={best_count:,}"
        )
    else:
        print("Water projection check: warning, no visible water points found")
    return best_grid


def ensure_optional_args(args):
    """Restore None defaults dropped by get_combined_args cfg merging."""
    defaults = {
        "water_up": None,
        "water_level": None,
        "water_bbox": None,
        "water_npz": "",
        "water_color": None,
        "water_radius": None,
        "ripple_center": None,
        "ripple_center_world": None,
        "ripple_event": None,
        "ripple_event_world": None,
        "random_ripple_count": 0,
        "random_ripple_active_count": 0,
        "random_ripple_lifetime": 2.0,
        "ripple_lifetime_fade": 0.25,
        "random_ripple_seed": 0,
        "random_ripple_anywhere": False,
        "random_ripple_screen_roi": None,
        "random_ripple_min_distance": 0.35,
        "random_ripple_start_min": 0.0,
        "random_ripple_start_max": -1.0,
        "random_ripple_amplitude_min": 0.006,
        "random_ripple_amplitude_max": 0.018,
        "random_ripple_wavelength_min": 0.14,
        "random_ripple_wavelength_max": 0.26,
        "random_ripple_speed_min": 0.45,
        "random_ripple_speed_max": 0.80,
        "random_ripple_width_min": 0.030,
        "random_ripple_width_max": 0.055,
        "random_ripple_decay_min": 0.40,
        "random_ripple_decay_max": 0.80,
        "cpu_ripples": False,
        "no_video": False,
        "preview_width": 900,
        "no_splash": False,
        "splash_lifetime": 0.22,
        "splash_opacity": 0.27,
        "splash_scale": 0.045,
        "splash_scale_jitter": 0.45,
        "splash_thickness": 0.006,
        "splash_height": 0.012,
        "splash_color": [0.97, 0.97, 1.0],
        "splash_alpha_threshold": 0.01,
        "splash_depth_tolerance": 0.03,
        "splash_blend_strength": 0.8,
        "no_rain": False,
        "rain_count": 3000,
        "rain_seed": 7,
        "rain_anywhere": False,
        "rain_screen_roi": None,
        "rain_area_margin": 1.5,
        "rain_spawn_height": 3.0,
        "rain_fall_distance": 4.2,
        "rain_speed": 7.5,
        "rain_speed_jitter": 0.25,
        "rain_wind": [0.35, 0.05],
        "rain_radius_mean": 0.003,
        "rain_radius_max": 0.006,
        "rain_streak_radius": 0.006,
        "rain_width_scale": 1.0,
        "rain_streak_length_scale": 1.0,
        "rain_max_streak_length": 0.25,
        "rain_shutter_time": 0.025,
        "rain_opacity": 0.18,
        "rain_color": [0.78, 0.78, 0.78],
        "rain_edge_fade": 0.08,
        "rain_alpha_threshold": 0.005,
        "rain_depth_tolerance": 0.02,
        "rain_blend_strength": 1.0,
        "no_rain_brightness_adjust": False,
        "rain_target_brightness": 0.85,
        "camera_motion": "none",
        "camera_motion_side": 0.7,
        "camera_motion_up": 0.35,
        "camera_motion_forward": 0.0,
        "camera_motion_pivot_world": None,
        "camera_motion_pivot_height": 0.65,
        "camera_motion_linear": False,
        "no_render_cache": False,
    }
    for key, value in defaults.items():
        if not hasattr(args, key):
            setattr(args, key, value)


def main():
    parser = argparse.ArgumentParser(description="Procedural water Gaussian ripple renderer")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--view_set", default="train", choices=["train", "test"])
    parser.add_argument("--view_indices", nargs="+", default=[0], type=int)
    parser.add_argument("--num_frames", default=24, type=int)
    parser.add_argument("--fps", default=24.0, type=float)
    parser.add_argument("--output_dir", default="", type=str)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--cpu_ripples", action="store_true",
                        help="use the older NumPy ripple updater instead of the CUDA torch updater")
    parser.add_argument("--no_video", action="store_true",
                        help="do not create GIF/APNG/MP4 previews after rendering")
    parser.add_argument("--preview_width", default=900, type=int,
                        help="width used for generated video previews; <=0 keeps original size")
    parser.add_argument("--no_render_cache", action="store_true",
                        help="disable fixed-camera scene/depth/occluder caching")
    parser.add_argument("--camera_motion", default="none", choices=["none", "side_up"],
                        help="render a virtual moving camera path from each selected view")
    parser.add_argument("--camera_motion_side", default=0.7, type=float,
                        help="world-space side movement amount for --camera_motion side_up")
    parser.add_argument("--camera_motion_up", default=0.35, type=float,
                        help="world-space upward movement amount for --camera_motion side_up")
    parser.add_argument("--camera_motion_forward", default=0.0, type=float,
                        help="world-space forward dolly amount along the starting camera forward axis")
    parser.add_argument("--camera_motion_pivot_world", nargs=3, default=None, type=float,
                        help="explicit look-at pivot in world coordinates; defaults to center-ray water hit plus height")
    parser.add_argument("--camera_motion_pivot_height", default=0.65, type=float,
                        help="height above water plane for the auto look-at pivot")
    parser.add_argument("--camera_motion_linear", action="store_true",
                        help="use linear camera motion instead of smoothstep easing")

    parser.add_argument("--water_npz", default="", type=str,
                        help="prepared water_gaussians.npz; if set, reuse these Gaussians instead of rebuilding the grid")
    parser.add_argument("--water_color", nargs=3, default=None, type=float)
    parser.add_argument("--water_opacity_scale", default=1.0, type=float)
    parser.add_argument("--water_up", nargs=3, default=None, type=float,
                        help="world-space water up vector; omitted means auto-estimate from camera trajectory")
    parser.add_argument("--water_level", default=None, type=float)
    parser.add_argument("--water_level_percentile", default=25.0, type=float)
    parser.add_argument("--surface_band", default=0.08, type=float)
    parser.add_argument("--water_bbox", nargs=4, default=None, type=float,
                        help="water-plane bbox: xmin ymin xmax ymax")
    parser.add_argument("--water_bbox_margin", default=0.0, type=float)
    parser.add_argument("--camera_footprint_margin", default=2.0, type=float)
    parser.add_argument("--no_camera_footprint", action="store_true")
    parser.add_argument("--water_spacing", default=0.025, type=float)
    parser.add_argument("--max_water_points", default=300000, type=int)
    parser.add_argument("--water_depth", default=0.02, type=float)
    parser.add_argument("--water_opacity", default=0.7, type=float)
    parser.add_argument("--water_radius", default=None, type=float)
    parser.add_argument("--water_radius_scale", default=0.55, type=float)
    parser.add_argument("--occupancy_dilate", default=2, type=int)
    parser.add_argument("--full_water_rectangle", action="store_true")

    parser.add_argument("--ripple_center", nargs=2, default=None, type=float,
                        help="single ripple center in water-plane coordinates")
    parser.add_argument("--ripple_center_world", nargs=3, default=None, type=float,
                        help="single ripple center in world coordinates")
    parser.add_argument("--ripple_event", nargs=8, action="append", default=None, type=float,
                        metavar=("X", "Y", "T0", "AMP", "LAMBDA", "SPEED", "WIDTH", "DECAY"))
    parser.add_argument("--ripple_event_world", nargs=9, action="append", default=None, type=float,
                        metavar=("X", "Y", "Z", "T0", "AMP", "LAMBDA", "SPEED", "WIDTH", "DECAY"))
    parser.add_argument("--random_ripple_count", default=0, type=int,
                        help="spawn this many ripple events at random water Gaussian positions")
    parser.add_argument("--random_ripple_active_count", default=0, type=int,
                        help="target number of random ripple events alive at any time")
    parser.add_argument("--random_ripple_lifetime", default=2.0, type=float,
                        help="lifetime in seconds for continuous random ripple events")
    parser.add_argument("--ripple_lifetime_fade", default=0.25, type=float,
                        help="fade-out duration in seconds before a lifetime-limited ripple dies")
    parser.add_argument("--random_ripple_seed", default=0, type=int)
    parser.add_argument("--random_ripple_anywhere", action="store_true",
                        help="sample random ripple centers from all water Gaussians instead of selected-view visible ones")
    parser.add_argument("--random_ripple_screen_roi", nargs=4, default=None, type=float,
                        metavar=("XMIN", "YMIN", "XMAX", "YMAX"),
                        help="optional normalized screen ROI for visible random ripple centers")
    parser.add_argument("--random_ripple_min_distance", default=0.35, type=float)
    parser.add_argument("--random_ripple_start_min", default=0.0, type=float)
    parser.add_argument("--random_ripple_start_max", default=-1.0, type=float,
                        help="negative value means 75 percent of the rendered clip duration")
    parser.add_argument("--random_ripple_amplitude_min", default=0.006, type=float)
    parser.add_argument("--random_ripple_amplitude_max", default=0.018, type=float)
    parser.add_argument("--random_ripple_wavelength_min", default=0.14, type=float)
    parser.add_argument("--random_ripple_wavelength_max", default=0.26, type=float)
    parser.add_argument("--random_ripple_speed_min", default=0.45, type=float)
    parser.add_argument("--random_ripple_speed_max", default=0.80, type=float)
    parser.add_argument("--random_ripple_width_min", default=0.030, type=float)
    parser.add_argument("--random_ripple_width_max", default=0.055, type=float)
    parser.add_argument("--random_ripple_decay_min", default=0.40, type=float)
    parser.add_argument("--random_ripple_decay_max", default=0.80, type=float)
    parser.add_argument("--no_default_ripple", action="store_true")
    parser.add_argument("--ripple_start", default=0.0, type=float)
    parser.add_argument("--ripple_amplitude", default=0.012, type=float)
    parser.add_argument("--ripple_wavelength", default=0.18, type=float)
    parser.add_argument("--ripple_speed", default=0.45, type=float)
    parser.add_argument("--ripple_width", default=0.08, type=float)
    parser.add_argument("--ripple_decay", default=0.7, type=float)
    parser.add_argument("--normal_strength", default=1.0, type=float)
    parser.add_argument("--position_strength", default=0.2, type=float)
    parser.add_argument("--max_displacement", default=0.03, type=float)
    parser.add_argument("--radius_noise_strength", default=0.0, type=float,
                        help="distance-domain warp strength for breaking circular ripple symmetry")
    parser.add_argument("--radius_noise_scale", default=0.75, type=float,
                        help="spatial scale of the ripple radius warp in water-plane units")
    parser.add_argument("--radius_noise_speed", default=0.2, type=float,
                        help="temporal speed of the ripple radius warp")
    parser.add_argument("--micro_ripple_amplitude", default=0.0, type=float,
                        help="normal-only small wave amplitude added across the water surface")
    parser.add_argument("--micro_ripple_wavelength", default=0.09, type=float)
    parser.add_argument("--micro_ripple_speed", default=0.35, type=float)
    parser.add_argument("--micro_ripple_octaves", default=3, type=int)

    parser.add_argument("--no_splash", action="store_true",
                        help="disable short-lived splash Gaussians at ripple impact points")
    parser.add_argument("--splash_lifetime", default=0.22, type=float)
    parser.add_argument("--splash_opacity", default=0.27, type=float)
    parser.add_argument("--splash_scale", default=0.045, type=float)
    parser.add_argument("--splash_scale_jitter", default=0.45, type=float)
    parser.add_argument("--splash_thickness", default=0.006, type=float)
    parser.add_argument("--splash_height", default=0.012, type=float)
    parser.add_argument("--splash_color", nargs=3, default=[0.97, 0.97, 1.0], type=float)
    parser.add_argument("--splash_alpha_threshold", default=0.01, type=float)
    parser.add_argument("--splash_depth_tolerance", default=0.03, type=float)
    parser.add_argument("--splash_blend_strength", default=0.8, type=float)

    parser.add_argument("--no_rain", action="store_true",
                        help="disable independent falling raindrop streak Gaussians")
    parser.add_argument("--rain_count", default=3000, type=int,
                        help="number of persistent falling raindrop tracks")
    parser.add_argument("--rain_seed", default=7, type=int)
    parser.add_argument("--rain_anywhere", action="store_true",
                        help="sample rain across the full water bbox instead of selected-view visible bbox")
    parser.add_argument("--rain_screen_roi", nargs=4, default=None, type=float,
                        metavar=("XMIN", "YMIN", "XMAX", "YMAX"),
                        help="optional normalized screen ROI for visible rain sampling")
    parser.add_argument("--rain_area_margin", default=1.5, type=float)
    parser.add_argument("--rain_spawn_height", default=3.0, type=float)
    parser.add_argument("--rain_fall_distance", default=4.2, type=float)
    parser.add_argument("--rain_speed", default=7.5, type=float)
    parser.add_argument("--rain_speed_jitter", default=0.25, type=float)
    parser.add_argument("--rain_wind", nargs=2, default=[0.35, 0.05], type=float,
                        help="raindrop drift in water-plane tangent coordinates per second")
    parser.add_argument("--rain_radius_mean", default=0.003, type=float)
    parser.add_argument("--rain_radius_max", default=0.006, type=float)
    parser.add_argument("--rain_streak_radius", default=0.006, type=float)
    parser.add_argument("--rain_width_scale", default=1.0, type=float)
    parser.add_argument("--rain_streak_length_scale", default=1.0, type=float)
    parser.add_argument("--rain_max_streak_length", default=0.25, type=float)
    parser.add_argument("--rain_shutter_time", default=0.025, type=float)
    parser.add_argument("--rain_opacity", default=0.18, type=float)
    parser.add_argument("--rain_color", nargs=3, default=[0.78, 0.78, 0.78], type=float)
    parser.add_argument("--rain_edge_fade", default=0.08, type=float)
    parser.add_argument("--rain_alpha_threshold", default=0.005, type=float)
    parser.add_argument("--rain_depth_tolerance", default=0.02, type=float)
    parser.add_argument("--rain_blend_strength", default=1.0, type=float)
    parser.add_argument("--no_rain_brightness_adjust", action="store_true")
    parser.add_argument("--rain_target_brightness", default=0.85, type=float)

    parser.add_argument("--no_ssr", action="store_true")
    parser.add_argument("--alpha_threshold", default=0.05, type=float)
    parser.add_argument("--occlusion_tolerance", default=0.08, type=float)
    parser.add_argument("--blend_strength", default=1.0, type=float)
    parser.add_argument("--water_tint_strength", default=0.0, type=float)
    parser.add_argument("--water_tint_color", nargs=3, default=[0.2, 0.62, 1.0], type=float)
    parser.add_argument("--F0", default=0.02, type=float)
    parser.add_argument("--shininess", default=96.0, type=float)
    parser.add_argument("--k_scale", default=30.0, type=float)
    parser.add_argument("--ssr_steps", default=48, type=int)
    parser.add_argument("--ssr_step", default=0.12, type=float)
    parser.add_argument("--ssr_tol", default=0.08, type=float)
    parser.add_argument("--sky_color", nargs=3, default=[0.55, 0.66, 0.85], type=float)
    parser.add_argument("--sun_dir", nargs=3, default=[-0.3, -0.6, -1.0], type=float)
    parser.add_argument("--occlusion_mode", default="scene", choices=["scene", "height"])
    parser.add_argument("--occluder_min_height", default=0.25, type=float)
    parser.add_argument("--debug_maps", action="store_true")

    parser.set_defaults(
        source_path="bicycle",
        model_path="output/bicycle_dsine_fixed",
        iteration=30000,
        view_indices=[38],
        num_frames=120,
        fps=12.0,
        water_npz="output/bicycle_dsine_fixed/water/water_gaussians.npz",
        no_default_ripple=True,
        random_ripple_active_count=220,
        random_ripple_lifetime=2.0,
        ripple_lifetime_fade=0.35,
        random_ripple_seed=42,
        random_ripple_min_distance=0.50,
        random_ripple_amplitude_min=0.007,
        random_ripple_amplitude_max=0.018,
        random_ripple_wavelength_min=0.16,
        random_ripple_wavelength_max=0.28,
        random_ripple_speed_min=0.45,
        random_ripple_speed_max=0.80,
        random_ripple_width_min=0.035,
        random_ripple_width_max=0.055,
        random_ripple_decay_min=0.45,
        random_ripple_decay_max=0.85,
        position_strength=0.0,
        normal_strength=2.0,
        max_displacement=0.04,
        radius_noise_strength=0.055,
        radius_noise_scale=0.75,
        radius_noise_speed=0.60,
        micro_ripple_amplitude=0.00025,
        micro_ripple_wavelength=0.18,
        micro_ripple_speed=0.8,
        micro_ripple_octaves=2,
        F0=0.40,
        k_scale=10.0,
        water_tint_strength=0.25,
        water_tint_color=[0.18, 0.48, 0.72],
        blend_strength=1.0,
        occlusion_mode="height",
        occluder_min_height=0.25,
        alpha_threshold=0.02,
        occlusion_tolerance=0.05,
        ssr_steps=64,
        ssr_step=0.12,
        ssr_tol=0.08,
    )

    args = get_combined_args(parser)
    ensure_optional_args(args)
    safe_state(args.quiet)

    from rendering.water_compose import (
        build_occlusion_cache,
        build_scene_cache,
        render_water_effect,
    )
    from scene import Scene
    from scene.gaussian_model import GaussianModel

    dataset = model.extract(args)
    pipe = pipeline.extract(args)
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
        scene_xyz = gaussians.get_xyz.detach().cpu().numpy()
        train_cams = scene.getTrainCameras()
        camera_positions = np.stack([
            cam.camera_center.detach().cpu().numpy() for cam in train_cams
        ], axis=0)
        water_npz = args.water_npz
        if water_npz and not os.path.isabs(water_npz):
            water_npz = os.path.join(os.getcwd(), water_npz)
        if water_npz:
            base_grid = load_water_npz_base_grid(
                water_npz,
                color=args.water_color,
                opacity_scale=args.water_opacity_scale,
            )
        else:
            base_grid = build_base_water_grid(
                scene_xyz,
                up=args.water_up,
                camera_positions=camera_positions,
                water_level=args.water_level,
                level_percentile=args.water_level_percentile,
                surface_band=args.surface_band,
                spacing=args.water_spacing,
                bbox=args.water_bbox,
                bbox_margin=args.water_bbox_margin,
                camera_footprint_margin=args.camera_footprint_margin,
                use_camera_footprint=not args.no_camera_footprint,
                water_depth=args.water_depth,
                radius=args.water_radius,
                radius_scale=args.water_radius_scale,
                opacity=args.water_opacity,
                occupancy_dilate=args.occupancy_dilate,
                full_rectangle=args.full_water_rectangle,
                max_points=args.max_water_points,
            )
        cams = scene.getTrainCameras() if args.view_set == "train" else scene.getTestCameras()
        probe_cams = [cams[int(idx)] for idx in args.view_indices if int(idx) < len(cams)]
        if not probe_cams:
            raise RuntimeError("No valid view_indices were selected.")
        if water_npz:
            visible_count = sum(project_visible_count(base_grid, cam) for cam in probe_cams)
            print(f"Water projection check: {visible_count:,} points visible in selected view(s)")
        else:
            base_grid = rebuild_visible_water_grid(
                args,
                scene_xyz,
                camera_positions,
                base_grid,
                probe_cams,
            )
        random_visible_mask = None
        has_random_ripples = (
            int(args.random_ripple_count) > 0
            or int(args.random_ripple_active_count) > 0
        )
        if has_random_ripples and not args.random_ripple_anywhere:
            random_visible_mask = project_visible_mask(
                base_grid,
                probe_cams,
                screen_roi=args.random_ripple_screen_roi,
            )
            print(
                "Random ripple candidates in selected view(s): "
                f"{int(random_visible_mask.sum()):,}"
            )
        events = build_events(args, base_grid, visible_mask=random_visible_mask)
        rain_visible_mask = None
        rain_candidate_count = 0
        if (not args.no_rain) and int(args.rain_count) > 0:
            if not args.rain_anywhere:
                rain_visible_mask = project_visible_mask(
                    base_grid,
                    probe_cams,
                    screen_roi=args.rain_screen_roi,
                )
                rain_candidate_count = int(rain_visible_mask.sum())
                print(
                    "Rain track candidates in selected view(s): "
                    f"{rain_candidate_count:,}"
                )
            else:
                rain_candidate_count = int(base_grid["point_count"])
        rain_area_bbox = plane_bbox_from_mask(
            base_grid,
            mask=rain_visible_mask,
            fallback_bbox=base_grid["bbox"],
        )
        occluders = None
        if args.occlusion_mode == "height":
            occluders = build_height_occluders(gaussians, base_grid, args.occluder_min_height)
            print(
                f"Height occluders: {occluders['count']:,} scene Gaussians "
                f"(min_height={args.occluder_min_height}, water_level={occluders['water_level']:.4f})"
            )

        if args.output_dir:
            out_root = args.output_dir
        else:
            out_root = next_numbered_output_dir(dataset.model_path, prefix="test")
            print(f"Auto output_dir: {out_root}")
        os.makedirs(out_root, exist_ok=True)
        meta = {
            "water": {
                "point_count": int(base_grid["point_count"]),
                "candidate_count": int(base_grid["candidate_count"]),
                "water_level": float(base_grid["water_level"]),
                "water_surface_level": float(base_grid["water_surface_level"]),
                "spacing": float(base_grid["spacing"]),
                "bbox": [float(v) for v in base_grid["bbox"]],
                "grid_shape": [int(v) for v in base_grid["grid_shape"]],
                "footprint_count": int(base_grid["footprint_count"]),
                "auto_up": bool(base_grid["auto_up"]),
                "up": [float(v) for v in base_grid["up"]],
                "tangent_x": [float(v) for v in base_grid["tangent_x"]],
                "tangent_y": [float(v) for v in base_grid["tangent_y"]],
                "source_npz": base_grid.get("source_npz", ""),
            },
            "camera_motion": {
                "mode": args.camera_motion,
                "side": float(args.camera_motion_side),
                "up": float(args.camera_motion_up),
                "forward": float(args.camera_motion_forward),
                "pivot_world": (
                    None if args.camera_motion_pivot_world is None
                    else [float(v) for v in args.camera_motion_pivot_world]
                ),
                "pivot_height": float(args.camera_motion_pivot_height),
                "linear": bool(args.camera_motion_linear),
            },
            "render_cache": {
                "enabled": (not bool(args.no_render_cache)) and args.camera_motion == "none",
                "scene": True,
                "occlusion": args.occlusion_mode == "height",
            },
            "events": [event_to_json(event) for event in events],
            "random_ripples": {
                "count": int(args.random_ripple_count),
                "active_count": int(args.random_ripple_active_count),
                "generated_count": int(len([
                    event for event in events
                    if float(getattr(event, "lifetime", 0.0)) > 0.0
                ])),
                "lifetime": float(args.random_ripple_lifetime),
                "lifetime_fade": float(args.ripple_lifetime_fade),
                "seed": int(args.random_ripple_seed),
                "visible_only": not bool(args.random_ripple_anywhere),
                "screen_roi": (
                    None if args.random_ripple_screen_roi is None
                    else [float(v) for v in args.random_ripple_screen_roi]
                ),
                "min_distance": float(args.random_ripple_min_distance),
                "start_range": [
                    float(args.random_ripple_start_min),
                    float(args.random_ripple_start_max),
                ],
                "amplitude_range": [
                    float(args.random_ripple_amplitude_min),
                    float(args.random_ripple_amplitude_max),
                ],
                "wavelength_range": [
                    float(args.random_ripple_wavelength_min),
                    float(args.random_ripple_wavelength_max),
                ],
                "speed_range": [
                    float(args.random_ripple_speed_min),
                    float(args.random_ripple_speed_max),
                ],
                "width_range": [
                    float(args.random_ripple_width_min),
                    float(args.random_ripple_width_max),
                ],
                "decay_range": [
                    float(args.random_ripple_decay_min),
                    float(args.random_ripple_decay_max),
                ],
            },
            "ripple_shape": {
                "radius_noise_strength": float(args.radius_noise_strength),
                "radius_noise_scale": float(args.radius_noise_scale),
                "radius_noise_speed": float(args.radius_noise_speed),
                "micro_ripple_amplitude": float(args.micro_ripple_amplitude),
                "micro_ripple_wavelength": float(args.micro_ripple_wavelength),
                "micro_ripple_speed": float(args.micro_ripple_speed),
                "micro_ripple_octaves": int(args.micro_ripple_octaves),
            },
            "splash": {
                "enabled": not bool(args.no_splash),
                "lifetime": float(args.splash_lifetime),
                "opacity": float(args.splash_opacity),
                "scale": float(args.splash_scale),
                "scale_jitter": float(args.splash_scale_jitter),
                "thickness": float(args.splash_thickness),
                "height": float(args.splash_height),
                "color": [float(v) for v in args.splash_color],
                "alpha_threshold": float(args.splash_alpha_threshold),
                "depth_tolerance": float(args.splash_depth_tolerance),
                "blend_strength": float(args.splash_blend_strength),
            },
            "rain": {
                "enabled": (not bool(args.no_rain)) and int(args.rain_count) > 0,
                "count": int(args.rain_count),
                "seed": int(args.rain_seed),
                "visible_only": not bool(args.rain_anywhere),
                "candidate_count": int(rain_candidate_count),
                "screen_roi": (
                    None if args.rain_screen_roi is None
                    else [float(v) for v in args.rain_screen_roi]
                ),
                "area_bbox": [float(v) for v in rain_area_bbox],
                "area_margin": float(args.rain_area_margin),
                "spawn_height": float(args.rain_spawn_height),
                "fall_distance": float(args.rain_fall_distance),
                "speed": float(args.rain_speed),
                "speed_jitter": float(args.rain_speed_jitter),
                "wind": [float(v) for v in args.rain_wind],
                "radius_mean": float(args.rain_radius_mean),
                "radius_max": float(args.rain_radius_max),
                "streak_radius": float(args.rain_streak_radius),
                "streak_length_scale": float(args.rain_streak_length_scale),
                "max_streak_length": float(args.rain_max_streak_length),
                "shutter_time": float(args.rain_shutter_time),
                "opacity": float(args.rain_opacity),
                "color": [float(v) for v in args.rain_color],
                "blend_strength": float(args.rain_blend_strength),
                "brightness_adjust": not bool(args.no_rain_brightness_adjust),
            },
            "occlusion": {
                "mode": args.occlusion_mode,
                "min_height": float(args.occluder_min_height),
                "occluder_count": 0 if occluders is None else int(occluders["count"]),
            },
        }
        with open(os.path.join(out_root, "water_ripples_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(
            f"Water points: {base_grid['point_count']:,} "
            f"(candidates {base_grid['candidate_count']:,}, spacing {base_grid['spacing']:.5f})"
        )
        print(f"Ripple events: {len(events)}")
        if int(args.random_ripple_active_count) > 0:
            print(
                "Continuous random ripples: "
                f"target_active={int(args.random_ripple_active_count)}, "
                f"lifetime={float(args.random_ripple_lifetime):.3f}s, "
                f"generated={len(events)}"
            )
        if base_grid["point_count"] == 0:
            raise RuntimeError("No water Gaussian points were generated. Try --full_water_rectangle, a larger --surface_band, or --water_bbox.")

        bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
        bg = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
        use_gpu_ripples = (not args.cpu_ripples) and torch.cuda.is_available()
        render_base_grid = base_grid_to_torch(base_grid, device="cuda") if use_gpu_ripples else base_grid
        splash_base_grid = (
            render_base_grid
            if torch.is_tensor(render_base_grid["base_positions"])
            else base_grid_to_torch(base_grid, device="cuda")
        )
        rain_tracks = None
        if (not args.no_rain) and int(args.rain_count) > 0:
            rain_tracks = build_rain_tracks_torch(
                splash_base_grid,
                count=args.rain_count,
                seed=args.rain_seed,
                area_bbox=rain_area_bbox,
                area_margin=args.rain_area_margin,
                spawn_height=args.rain_spawn_height,
                fall_distance=args.rain_fall_distance,
                fall_speed=args.rain_speed,
                speed_jitter=args.rain_speed_jitter,
                wind=tuple(args.rain_wind),
                mean_radius=args.rain_radius_mean,
                max_radius=args.rain_radius_max,
            )
            print(
                "Rain streak tracks: "
                f"{int(rain_tracks['count']):,} "
                f"(visible_only={not bool(args.rain_anywhere)}, "
                f"speed={float(args.rain_speed):.2f}, wind={tuple(float(v) for v in args.rain_wind)})"
            )
        ripple_fn = apply_ripples_torch if use_gpu_ripples else apply_ripples
        print(
            "Ripple update backend: "
            f"{'CUDA torch' if use_gpu_ripples else 'NumPy CPU'}"
        )
        params = {
            "alpha_threshold": args.alpha_threshold,
            "occlusion_tolerance": args.occlusion_tolerance,
            "blend_strength": args.blend_strength,
            "F0": args.F0,
            "shininess": args.shininess,
            "k_scale": args.k_scale,
            "ssr_steps": args.ssr_steps,
            "ssr_step": args.ssr_step,
            "ssr_tol": args.ssr_tol,
            "sky_color": tuple(args.sky_color),
            "tint_strength": args.water_tint_strength,
            "tint_color": tuple(args.water_tint_color),
            "splash_alpha_threshold": args.splash_alpha_threshold,
            "splash_depth_tolerance": args.splash_depth_tolerance,
            "splash_blend_strength": args.splash_blend_strength,
            "rain_alpha_threshold": args.rain_alpha_threshold,
            "rain_depth_tolerance": args.rain_depth_tolerance,
            "rain_blend_strength": args.rain_blend_strength,
            "rain_brightness_adjust": not args.no_rain_brightness_adjust,
            "rain_target_brightness": args.rain_target_brightness,
        }

        dt = 1.0 / max(float(args.fps), 1.0e-6)
        use_render_cache = (not args.no_render_cache) and args.camera_motion == "none"
        if args.camera_motion != "none" and not args.no_render_cache:
            print("Render cache disabled for camera motion: camera pose changes every frame")
        for view_idx in args.view_indices:
            cam = cams[int(view_idx)]
            motion_tag = "" if args.camera_motion == "none" else f"_{args.camera_motion}"
            view_dir = os.path.join(out_root, f"{args.view_set}_{view_idx:03d}_{cam.image_name}{motion_tag}")
            os.makedirs(view_dir, exist_ok=True)
            debug_dir = os.path.join(view_dir, "debug")
            if args.debug_maps:
                os.makedirs(debug_dir, exist_ok=True)
            if args.camera_motion != "none":
                pivot = estimate_motion_pivot(
                    cam,
                    base_grid,
                    pivot_world=args.camera_motion_pivot_world,
                    pivot_height=args.camera_motion_pivot_height,
                )
                print(
                    f"Camera motion for view {view_idx}: mode={args.camera_motion}, "
                    f"side={args.camera_motion_side}, up={args.camera_motion_up}, "
                    f"pivot=({pivot[0]:.3f}, {pivot[1]:.3f}, {pivot[2]:.3f})"
                )
            scene_cache = None
            occlusion_cache = None
            if use_render_cache:
                print(f"Building fixed-camera render cache for view {view_idx}")
                scene_cache = build_scene_cache(cam, gaussians, pipe, bg)
                if occluders is not None:
                    occlusion_cache = build_occlusion_cache(cam, occluders, bg)
                print(
                    "Render cache ready: "
                    f"scene=yes, occlusion={'yes' if occlusion_cache is not None else 'no'}"
                )

            for frame_idx in tqdm(range(args.num_frames), desc=f"view {view_idx}"):
                time_value = frame_idx * dt
                frame_cam = make_motion_camera(cam, base_grid, args, frame_idx, args.num_frames)
                water_gauss = ripple_fn(
                    render_base_grid,
                    events,
                    time_value,
                    normal_strength=args.normal_strength,
                    position_strength=args.position_strength,
                    max_displacement=args.max_displacement,
                    radius_noise_strength=args.radius_noise_strength,
                    radius_noise_scale=args.radius_noise_scale,
                    radius_noise_speed=args.radius_noise_speed,
                    micro_ripple_amplitude=args.micro_ripple_amplitude,
                    micro_ripple_wavelength=args.micro_ripple_wavelength,
                    micro_ripple_speed=args.micro_ripple_speed,
                    micro_ripple_octaves=args.micro_ripple_octaves,
                    ripple_lifetime_fade=args.ripple_lifetime_fade,
                )
                splash_gauss = None
                if not args.no_splash:
                    splash_gauss = build_splash_gaussians_torch(
                        splash_base_grid,
                        events,
                        time_value,
                        splash_lifetime=args.splash_lifetime,
                        splash_opacity=args.splash_opacity,
                        splash_scale=args.splash_scale,
                        splash_scale_jitter=args.splash_scale_jitter,
                        splash_thickness=args.splash_thickness,
                        splash_height=args.splash_height,
                        splash_color=tuple(args.splash_color),
                    )
                rain_gauss = None
                if rain_tracks is not None:
                    rain_gauss = build_rain_streak_gaussians_torch(
                        splash_base_grid,
                        rain_tracks,
                        time_value,
                        shutter_time=args.rain_shutter_time,
                        streak_length_scale=args.rain_streak_length_scale,
                        streak_radius=args.rain_streak_radius,
                        width_scale=args.rain_width_scale,
                        max_streak_length=args.rain_max_streak_length,
                        opacity=args.rain_opacity,
                        color=tuple(args.rain_color),
                        edge_fade=args.rain_edge_fade,
                    )
                result = render_water_effect(
                    frame_cam,
                    gaussians,
                    pipe,
                    bg,
                    water_gauss,
                    water_depth=args.water_depth,
                    sun_direction_world=args.sun_dir,
                    enable_ssr=not args.no_ssr,
                    params=params,
                    occluder_gauss=occluders,
                    splash_gauss=splash_gauss,
                    rain_gauss=rain_gauss,
                    scene_cache=scene_cache,
                    occlusion_cache=occlusion_cache,
                )
                save_rgb(result["image"], os.path.join(view_dir, f"{frame_idx:04d}.png"))
                if args.debug_maps:
                    save_gray(result["water_alpha"], os.path.join(debug_dir, f"{frame_idx:04d}_alpha.png"))
                    save_gray(result["water_mask"].float(), os.path.join(debug_dir, f"{frame_idx:04d}_mask.png"))
                    save_normal(result["water_normal_cam"], os.path.join(debug_dir, f"{frame_idx:04d}_normal.png"))
                    save_rgb(result["I_spec"], os.path.join(debug_dir, f"{frame_idx:04d}_ssr.png"))
                    save_rgb(result["I_refra"], os.path.join(debug_dir, f"{frame_idx:04d}_refra.png"))
                    save_gray(result["occlusion_alpha"], os.path.join(debug_dir, f"{frame_idx:04d}_occlusion.png"))
                    save_gray(result["splash_alpha"], os.path.join(debug_dir, f"{frame_idx:04d}_splash.png"))
                    save_gray(result["rain_alpha"], os.path.join(debug_dir, f"{frame_idx:04d}_rain.png"))
            if not args.no_video:
                make_video_preview(
                    view_dir,
                    out_root,
                    fps=args.fps,
                    preview_width=args.preview_width,
                )


if __name__ == "__main__":
    torch.set_num_threads(8)
    main()
