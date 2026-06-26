"""Build a shallow procedural water layer and animated ripple normals."""

from dataclasses import dataclass
import math

import numpy as np
import torch


@dataclass
class RippleEvent:
    center: tuple
    start: float
    amplitude: float
    wavelength: float
    speed: float
    width: float
    decay: float
    lifetime: float = 0.0


def _normalize(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    if n < 1.0e-12:
        raise ValueError("zero-length direction")
    return v / n


def make_water_frame(up):
    """Return tangent_x, tangent_y, up as an orthonormal row-vector frame."""
    up = _normalize(up)
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(ref, up))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    tangent_x = _normalize(np.cross(ref, up))
    tangent_y = _normalize(np.cross(up, tangent_x))
    return tangent_x, tangent_y, up


def estimate_up_from_cameras(scene_xyz, camera_positions):
    """Estimate scene up from the normal of the camera trajectory plane."""
    scene_xyz = np.asarray(scene_xyz, dtype=np.float64)
    camera_positions = np.asarray(camera_positions, dtype=np.float64)
    if camera_positions.ndim != 2 or camera_positions.shape[0] < 3:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)

    centered = camera_positions - camera_positions.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    up = _normalize(vh[-1])
    if np.median(camera_positions @ up) < np.median(scene_xyz @ up):
        up = -up
    return up


def _dilate_mask(mask, radius):
    if radius <= 0:
        return mask
    padded = np.pad(mask, radius, mode="constant", constant_values=False)
    out = np.zeros_like(mask, dtype=bool)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy <= radius * radius:
                ys = radius + dy
                xs = radius + dx
                out |= padded[ys:ys + mask.shape[0], xs:xs + mask.shape[1]]
    return out


def _empty_gaussians():
    empty3 = np.empty((0, 3), dtype=np.float32)
    return {
        "positions": empty3,
        "scales": empty3,
        "rotations": np.empty((0, 4), dtype=np.float32),
        "opacities": np.empty((0, 1), dtype=np.float32),
        "colors": empty3,
        "normals_world": empty3,
        "height": np.empty((0,), dtype=np.float32),
    }


def base_grid_to_torch(base_grid, device="cuda"):
    """Move static water Gaussian data to GPU once for per-frame ripple updates."""
    tensor_keys = (
        "base_positions",
        "plane_xy",
        "scales",
        "rotations",
        "opacities",
        "colors",
        "tangent_x",
        "tangent_y",
        "up",
    )
    out = dict(base_grid)
    for key in tensor_keys:
        out[key] = torch.as_tensor(
            base_grid[key],
            dtype=torch.float32,
            device=device,
        ).contiguous()
    return out


def _empty_gaussians_torch(device):
    empty3 = torch.empty((0, 3), dtype=torch.float32, device=device)
    return {
        "positions": empty3,
        "scales": empty3,
        "rotations": torch.empty((0, 4), dtype=torch.float32, device=device),
        "opacities": torch.empty((0, 1), dtype=torch.float32, device=device),
        "colors": empty3,
        "normals_world": empty3,
        "height": torch.empty((0,), dtype=torch.float32, device=device),
    }


def _sqrt_positive_part(x):
    return torch.sqrt(torch.clamp(x, min=0.0))


def _matrix_to_quaternion(matrix):
    """Convert rotation matrices to [w, x, y, z] quaternions."""
    m00 = matrix[..., 0, 0]
    m01 = matrix[..., 0, 1]
    m02 = matrix[..., 0, 2]
    m10 = matrix[..., 1, 0]
    m11 = matrix[..., 1, 1]
    m12 = matrix[..., 1, 2]
    m20 = matrix[..., 2, 0]
    m21 = matrix[..., 2, 1]
    m22 = matrix[..., 2, 2]

    q_abs = _sqrt_positive_part(
        torch.stack(
            [
                1.0 + m00 + m11 + m22,
                1.0 + m00 - m11 - m22,
                1.0 - m00 + m11 - m22,
                1.0 - m00 - m11 + m22,
            ],
            dim=-1,
        )
    )

    quat_by_rijk = torch.stack(
        [
            torch.stack([q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1),
            torch.stack([m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], dim=-1),
            torch.stack([m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m21 + m12], dim=-1),
            torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], dim=-1),
        ],
        dim=-2,
    )
    quat_candidates = quat_by_rijk / (2.0 * q_abs[..., None].clamp_min(0.1))
    best = q_abs.argmax(dim=-1)
    return quat_candidates[torch.arange(matrix.shape[0], device=matrix.device), best]


@torch.no_grad()
def build_splash_gaussians_torch(
    base_grid,
    events,
    time_value,
    splash_lifetime=0.22,
    splash_opacity=0.27,
    splash_scale=0.045,
    splash_scale_jitter=0.45,
    splash_thickness=0.006,
    splash_height=0.012,
    splash_color=(0.97, 0.97, 1.0),
):
    """Create short-lived splash Gaussians at active ripple impact points."""
    base_positions = base_grid["base_positions"]
    device = base_positions.device
    dtype = base_positions.dtype
    lifetime = max(float(splash_lifetime), 0.0)
    if lifetime <= 0.0 or not events:
        return _empty_gaussians_torch(device)

    tx = base_grid["tangent_x"].to(device=device, dtype=dtype)
    ty = base_grid["tangent_y"].to(device=device, dtype=dtype)
    up = torch.nn.functional.normalize(base_grid["up"].to(device=device, dtype=dtype), dim=0)
    water_level = float(base_grid["water_surface_level"])
    t = float(time_value)

    positions = []
    scales = []
    rotations = []
    opacities = []
    normals = []
    colors = []
    color = torch.tensor(splash_color, dtype=dtype, device=device).clamp(0.0, 1.0)

    for event in events:
        if isinstance(event, dict):
            event = RippleEvent(**event)
        dt = t - float(event.start)
        if dt < 0.0 or dt > lifetime:
            continue
        age = dt / lifetime
        fade = (1.0 - age) ** 1.6
        if fade <= 1.0e-4:
            continue

        center_xy = torch.tensor(event.center, dtype=dtype, device=device)
        impact = tx * center_xy[0] + ty * center_xy[1] + up * water_level
        rise = math.sin(math.pi * min(max(age, 0.0), 1.0))
        center = impact + up * (float(splash_height) * (0.25 + 0.75 * rise))

        # Deterministic pseudo-random tangent direction per event.
        seed = (
            float(event.center[0]) * 12.9898
            + float(event.center[1]) * 78.233
            + float(event.start) * 37.719
        )
        angle = (math.sin(seed) * 43758.5453) % (2.0 * math.pi)
        long_dir = torch.nn.functional.normalize(
            math.cos(angle) * tx + math.sin(angle) * ty,
            dim=0,
        )
        side_dir = torch.nn.functional.normalize(torch.cross(up, long_dir, dim=0), dim=0)
        rot = torch.stack([long_dir, side_dir, up], dim=-1).unsqueeze(0)
        quat = _matrix_to_quaternion(rot)[0]

        amp_size = min(max(abs(float(event.amplitude)) / 0.018, 0.35), 1.4)
        jitter = 1.0 + float(splash_scale_jitter) * (0.5 + 0.5 * math.sin(seed + 1.234))
        long_scale = float(splash_scale) * amp_size * jitter
        side_scale = long_scale * 0.28
        vertical_scale = float(splash_thickness) * (0.8 + 0.6 * rise)

        positions.append(center)
        scales.append(torch.tensor([long_scale, side_scale, vertical_scale], dtype=dtype, device=device))
        rotations.append(quat)
        opacities.append(torch.tensor([float(splash_opacity) * fade], dtype=dtype, device=device))
        normals.append(up)
        colors.append(color)

    if not positions:
        return _empty_gaussians_torch(device)

    return {
        "positions": torch.stack(positions, dim=0),
        "scales": torch.stack(scales, dim=0),
        "rotations": torch.stack(rotations, dim=0),
        "opacities": torch.stack(opacities, dim=0).clamp(0.0, 0.99),
        "colors": torch.stack(colors, dim=0),
        "normals_world": torch.stack(normals, dim=0),
        "height": torch.empty((0,), dtype=dtype, device=device),
    }


def build_rain_tracks_torch(
    base_grid,
    count=2500,
    seed=7,
    area_bbox=None,
    area_margin=1.5,
    spawn_height=3.0,
    fall_distance=4.2,
    fall_speed=7.5,
    speed_jitter=0.25,
    wind=(0.35, 0.05),
    mean_radius=0.003,
    max_radius=0.006,
):
    """Create persistent random raindrop tracks in water-plane coordinates.

    The tracks are independent from ripple events. Per-frame positions wrap
    through a vertical slab, so rain keeps falling without creating impacts.
    """
    base_positions = base_grid["base_positions"]
    device = base_positions.device if torch.is_tensor(base_positions) else torch.device("cuda")
    dtype = base_positions.dtype if torch.is_tensor(base_positions) else torch.float32
    count = max(int(count), 0)
    if count == 0:
        return {"count": 0}

    if area_bbox is None:
        area_bbox = base_grid["bbox"]
    xmin, ymin, xmax, ymax = [float(v) for v in area_bbox]
    if xmax < xmin:
        xmin, xmax = xmax, xmin
    if ymax < ymin:
        ymin, ymax = ymax, ymin
    margin = max(float(area_margin), 0.0)
    xmin -= margin
    ymin -= margin
    xmax += margin
    ymax += margin
    if abs(xmax - xmin) < 1.0e-6:
        xmax = xmin + 1.0
    if abs(ymax - ymin) < 1.0e-6:
        ymax = ymin + 1.0

    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    x = xmin + (xmax - xmin) * torch.rand(count, generator=generator)
    y = ymin + (ymax - ymin) * torch.rand(count, generator=generator)
    phase = torch.rand(count, generator=generator)
    speed_noise = 2.0 * torch.rand(count, generator=generator) - 1.0
    speed = float(fall_speed) * (1.0 + float(speed_jitter) * speed_noise)
    speed = speed.clamp_min(max(float(fall_speed) * 0.1, 1.0e-4))
    radius_u = torch.rand(count, generator=generator).clamp_min(1.0e-6)
    radius = -float(mean_radius) * torch.log(radius_u)
    if max_radius is not None and float(max_radius) > 0.0:
        radius = radius.clamp_max(float(max_radius))

    return {
        "count": count,
        "x": x.to(device=device, dtype=dtype),
        "y": y.to(device=device, dtype=dtype),
        "phase": phase.to(device=device, dtype=dtype),
        "speed": speed.to(device=device, dtype=dtype),
        "radius": radius.to(device=device, dtype=dtype),
        "wind": torch.tensor(wind, dtype=dtype, device=device),
        "bbox": (xmin, ymin, xmax, ymax),
        "spawn_height": float(spawn_height),
        "fall_distance": max(float(fall_distance), 1.0e-4),
    }


@torch.no_grad()
def build_rain_streak_gaussians_torch(
    base_grid,
    rain_tracks,
    time_value,
    shutter_time=0.025,
    streak_length_scale=1.0,
    streak_radius=0.006,
    width_scale=1.0,
    max_streak_length=0.25,
    opacity=0.18,
    color=(0.78, 0.78, 0.78),
    edge_fade=0.08,
):
    """Build falling-rain streak Gaussians for one frame."""
    if rain_tracks is None or int(rain_tracks.get("count", 0)) <= 0:
        base_positions = base_grid["base_positions"]
        device = base_positions.device if torch.is_tensor(base_positions) else torch.device("cuda")
        return _empty_gaussians_torch(device)

    base_positions = base_grid["base_positions"]
    device = base_positions.device
    dtype = base_positions.dtype
    tx = torch.nn.functional.normalize(base_grid["tangent_x"].to(device=device, dtype=dtype), dim=0)
    ty = torch.nn.functional.normalize(base_grid["tangent_y"].to(device=device, dtype=dtype), dim=0)
    up = torch.nn.functional.normalize(base_grid["up"].to(device=device, dtype=dtype), dim=0)
    water_level = float(base_grid["water_surface_level"])

    speed = rain_tracks["speed"].to(device=device, dtype=dtype)
    phase0 = rain_tracks["phase"].to(device=device, dtype=dtype)
    fall_distance = max(float(rain_tracks["fall_distance"]), 1.0e-4)
    phase = torch.remainder(phase0 + float(time_value) * speed / fall_distance, 1.0)

    xmin, ymin, xmax, ymax = [float(v) for v in rain_tracks["bbox"]]
    width = max(xmax - xmin, 1.0e-6)
    height = max(ymax - ymin, 1.0e-6)
    wind = rain_tracks["wind"].to(device=device, dtype=dtype)
    x = xmin + torch.remainder(rain_tracks["x"] + wind[0] * float(time_value) - xmin, width)
    y = ymin + torch.remainder(rain_tracks["y"] + wind[1] * float(time_value) - ymin, height)
    z = water_level + float(rain_tracks["spawn_height"]) - phase * fall_distance
    positions = x[:, None] * tx + y[:, None] * ty + z[:, None] * up

    velocity = wind[0] * tx + wind[1] * ty - speed[:, None] * up
    long_dir = torch.nn.functional.normalize(velocity, dim=-1)

    tx_expanded = tx.view(1, 3).expand_as(long_dir)
    ty_expanded = ty.view(1, 3).expand_as(long_dir)
    side1 = tx_expanded - (tx_expanded * long_dir).sum(-1, keepdim=True) * long_dir
    side1_norm = torch.linalg.norm(side1, dim=-1, keepdim=True)
    fallback = ty_expanded - (ty_expanded * long_dir).sum(-1, keepdim=True) * long_dir
    fallback = fallback / torch.linalg.norm(fallback, dim=-1, keepdim=True).clamp_min(1.0e-6)
    side1 = torch.where(side1_norm > 1.0e-6, side1 / side1_norm.clamp_min(1.0e-6), fallback)
    side2 = torch.nn.functional.normalize(torch.cross(long_dir, side1, dim=-1), dim=-1)
    rot = torch.stack([long_dir, side1, side2], dim=-1)
    rotations = _matrix_to_quaternion(rot)

    radius = rain_tracks["radius"].to(device=device, dtype=dtype)
    if streak_radius is not None and float(streak_radius) > 0.0:
        sigma_short = torch.full_like(radius, float(streak_radius))
    else:
        sigma_short = radius * float(width_scale)
    full_length = speed * max(float(shutter_time), 0.0) * float(streak_length_scale)
    if max_streak_length is not None and float(max_streak_length) > 0.0:
        full_length = full_length.clamp_max(float(max_streak_length))
    sigma_long = torch.maximum(0.5 * full_length, 1.5 * sigma_short)
    scales = torch.stack([sigma_long, sigma_short, sigma_short], dim=-1)

    fade_width = max(float(edge_fade), 1.0e-6)
    fade = torch.minimum(phase / fade_width, (1.0 - phase) / fade_width).clamp(0.0, 1.0)
    opacities = (float(opacity) * fade).view(-1, 1).clamp(0.0, 0.99)
    colors = torch.tensor(color, dtype=dtype, device=device).clamp(0.0, 1.0)
    colors = colors.view(1, 3).expand(positions.shape[0], 3).contiguous()

    return {
        "positions": positions.contiguous(),
        "scales": scales.contiguous(),
        "rotations": rotations.contiguous(),
        "opacities": opacities.contiguous(),
        "colors": colors,
        "normals_world": long_dir.contiguous(),
        "height": torch.empty((0,), dtype=dtype, device=device),
    }


def build_base_water_grid(
    scene_xyz,
    up=None,
    camera_positions=None,
    water_level=None,
    level_percentile=25.0,
    surface_band=0.08,
    spacing=0.025,
    bbox=None,
    bbox_margin=0.0,
    camera_footprint_margin=2.0,
    use_camera_footprint=True,
    water_depth=0.02,
    radius=None,
    radius_scale=0.55,
    opacity=0.7,
    occupancy_dilate=2,
    full_rectangle=False,
    max_points=300000,
):
    """Create a static water grid over likely ground Gaussian footprints.

    The water plane is defined by an ``up`` vector and a scalar coordinate
    ``water_level`` along that vector. The grid lives at
    ``water_level + water_depth``.
    """
    scene_xyz = np.asarray(scene_xyz, dtype=np.float64)
    if scene_xyz.ndim != 2 or scene_xyz.shape[1] != 3:
        raise ValueError("scene_xyz must have shape (N, 3)")
    if spacing <= 0.0:
        raise ValueError("spacing must be positive")

    if up is None:
        if camera_positions is not None:
            up = estimate_up_from_cameras(scene_xyz, camera_positions)
        else:
            up = (0.0, 0.0, 1.0)
    tx, ty, up = make_water_frame(up)
    qx = scene_xyz @ tx
    qy = scene_xyz @ ty
    qz = scene_xyz @ up

    footprint_mask = np.ones(scene_xyz.shape[0], dtype=bool)
    if (
        use_camera_footprint
        and camera_positions is not None
        and np.asarray(camera_positions).shape[0] > 0
    ):
        cam = np.asarray(camera_positions, dtype=np.float64)
        cam_x = cam @ tx
        cam_y = cam @ ty
        margin = float(camera_footprint_margin)
        footprint_mask = (
            (qx >= cam_x.min() - margin)
            & (qx <= cam_x.max() + margin)
            & (qy >= cam_y.min() - margin)
            & (qy <= cam_y.max() + margin)
        )
        if not np.any(footprint_mask):
            footprint_mask = np.ones(scene_xyz.shape[0], dtype=bool)

    level_source = qz[footprint_mask]
    if water_level is None:
        water_level = float(np.percentile(level_source, level_percentile))
    else:
        water_level = float(water_level)

    candidate = (np.abs(qz - water_level) <= float(surface_band)) & footprint_mask
    if not np.any(candidate):
        residual = np.abs(qz - water_level)
        cutoff = np.percentile(residual[footprint_mask], 10.0)
        candidate = (residual <= cutoff) & footprint_mask

    if bbox is None:
        x_min = float(qx[candidate].min() - bbox_margin)
        x_max = float(qx[candidate].max() + bbox_margin)
        y_min = float(qy[candidate].min() - bbox_margin)
        y_max = float(qy[candidate].max() + bbox_margin)
    else:
        x_min, y_min, x_max, y_max = [float(v) for v in bbox]

    nx = max(1, int(math.ceil((x_max - x_min) / spacing)))
    ny = max(1, int(math.ceil((y_max - y_min) / spacing)))
    total = nx * ny
    actual_spacing = float(spacing)
    if total > max_points:
        scale = math.sqrt(total / float(max_points))
        actual_spacing = float(spacing) * scale
        nx = max(1, int(math.ceil((x_max - x_min) / actual_spacing)))
        ny = max(1, int(math.ceil((y_max - y_min) / actual_spacing)))

    xs = x_min + (np.arange(nx, dtype=np.float64) + 0.5) * actual_spacing
    ys = y_min + (np.arange(ny, dtype=np.float64) + 0.5) * actual_spacing
    xx, yy = np.meshgrid(xs, ys)

    if full_rectangle:
        wet = np.ones((ny, nx), dtype=bool)
    else:
        occ = np.zeros((ny, nx), dtype=bool)
        ci = np.floor((qx[candidate] - x_min) / actual_spacing).astype(np.int64)
        cj = np.floor((qy[candidate] - y_min) / actual_spacing).astype(np.int64)
        valid = (ci >= 0) & (ci < nx) & (cj >= 0) & (cj < ny)
        occ[cj[valid], ci[valid]] = True
        wet = _dilate_mask(occ, int(occupancy_dilate))

    plane_xy = np.stack([xx[wet], yy[wet]], axis=-1)
    level = water_level + float(water_depth)
    base_positions = (
        plane_xy[:, 0:1] * tx[None]
        + plane_xy[:, 1:2] * ty[None]
        + level * up[None]
    )
    if radius is None:
        radius = radius_scale * actual_spacing

    count = base_positions.shape[0]
    scales = np.full((count, 3), float(radius), dtype=np.float32)
    rotations = np.zeros((count, 4), dtype=np.float32)
    rotations[:, 0] = 1.0
    opacities = np.full((count, 1), float(opacity), dtype=np.float32)
    colors = np.ones((count, 3), dtype=np.float32)

    return {
        "base_positions": base_positions.astype(np.float32),
        "plane_xy": plane_xy.astype(np.float32),
        "scales": scales,
        "rotations": rotations,
        "opacities": opacities,
        "colors": colors,
        "tangent_x": tx.astype(np.float32),
        "tangent_y": ty.astype(np.float32),
        "up": up.astype(np.float32),
        "water_level": water_level,
        "water_surface_level": level,
        "spacing": actual_spacing,
        "bbox": (x_min, y_min, x_max, y_max),
        "grid_shape": (ny, nx),
        "candidate_count": int(candidate.sum()),
        "footprint_count": int(footprint_mask.sum()),
        "auto_up": camera_positions is not None,
        "point_count": int(count),
    }


def apply_ripples(
    base_grid,
    events,
    time_value,
    normal_strength=1.0,
    position_strength=0.2,
    max_displacement=0.03,
    radius_noise_strength=0.0,
    radius_noise_scale=0.75,
    radius_noise_speed=0.2,
    micro_ripple_amplitude=0.0,
    micro_ripple_wavelength=0.09,
    micro_ripple_speed=0.35,
    micro_ripple_octaves=3,
    ripple_lifetime_fade=0.25,
):
    """Return a Gaussian dict with positions/normals updated by ripple events."""
    base_positions = base_grid["base_positions"]
    if base_positions.shape[0] == 0:
        return _empty_gaussians()

    xy = base_grid["plane_xy"].astype(np.float64)
    height = np.zeros((xy.shape[0],), dtype=np.float64)
    grad = np.zeros((xy.shape[0], 2), dtype=np.float64)
    t = float(time_value)
    noise_strength = float(radius_noise_strength)
    noise_scale = max(float(radius_noise_scale), 1.0e-6)
    noise_speed = float(radius_noise_speed)

    for event in events:
        if isinstance(event, dict):
            event = RippleEvent(**event)
        dt = t - float(event.start)
        if dt < 0.0:
            continue
        lifetime = max(float(getattr(event, "lifetime", 0.0)), 0.0)
        life_weight = 1.0
        if lifetime > 0.0:
            if dt > lifetime:
                continue
            fade = max(float(ripple_lifetime_fade), 0.0)
            if fade > 0.0:
                life_weight = min(1.0, max(0.0, (lifetime - dt) / fade))
        amp = float(event.amplitude)
        wavelength = max(float(event.wavelength), 1.0e-6)
        speed = float(event.speed)
        width = max(float(event.width), 1.0e-6)
        decay = max(float(event.decay), 0.0)
        center = np.asarray(event.center, dtype=np.float64)
        delta = xy - center[None]
        radius = np.linalg.norm(delta, axis=1).clip(min=1.0e-6)
        warped_radius = radius
        if noise_strength > 0.0:
            warp = np.zeros_like(radius)
            # A few deterministic low-frequency waves break the perfect ring.
            noise_dirs = (
                (0.9238795, 0.3826834, 0.0, 1.0, 0.55),
                (-0.2588190, 0.9659258, 1.7, 1.7, 0.30),
                (0.6427876, -0.7660444, 3.1, 2.6, 0.15),
            )
            for dx, dy, phase_shift, freq_mul, weight in noise_dirs:
                phase_noise = (
                    (xy[:, 0] * dx + xy[:, 1] * dy)
                    * (2.0 * np.pi * freq_mul / noise_scale)
                    + noise_speed * t
                    + phase_shift
                )
                warp += weight * np.sin(phase_noise)
            warped_radius = radius + noise_strength * warp
        signed_ring_distance = warped_radius - speed * dt
        envelope = np.exp(-0.5 * (signed_ring_distance / width) ** 2)
        envelope *= np.exp(-decay * dt)
        envelope *= life_weight
        phase = (2.0 * np.pi / wavelength) * signed_ring_distance
        sin_phase = np.sin(phase)
        cos_phase = np.cos(phase)
        height += amp * envelope * sin_phase
        dh_ds = amp * envelope * (
            (2.0 * np.pi / wavelength) * cos_phase
            - (signed_ring_distance / (width * width)) * sin_phase
        )
        grad += dh_ds[:, None] * (delta / radius[:, None])

    micro_amp = float(micro_ripple_amplitude)
    if micro_amp > 0.0:
        base_wavelength = max(float(micro_ripple_wavelength), 1.0e-6)
        micro_speed = float(micro_ripple_speed)
        octave_count = max(int(micro_ripple_octaves), 0)
        dirs = (
            (0.9848078, 0.1736482),
            (-0.4226183, 0.9063078),
            (0.1391731, -0.9902681),
            (0.7660444, 0.6427876),
            (-0.9396926, -0.3420201),
        )
        for octave in range(octave_count):
            dx, dy = dirs[octave % len(dirs)]
            wavelength = base_wavelength / (1.45 ** octave)
            amplitude = micro_amp / (1.9 ** octave)
            k = 2.0 * np.pi / wavelength
            phase = (
                (xy[:, 0] * dx + xy[:, 1] * dy) * k
                + micro_speed * (1.0 + 0.31 * octave) * t
                + 1.61803398875 * octave
            )
            sin_phase = np.sin(phase)
            cos_phase = np.cos(phase)
            height += amplitude * sin_phase
            grad[:, 0] += amplitude * k * cos_phase * dx
            grad[:, 1] += amplitude * k * cos_phase * dy

    if max_displacement is not None and max_displacement > 0.0:
        height = np.clip(height, -float(max_displacement), float(max_displacement))

    tx = base_grid["tangent_x"].astype(np.float64)
    ty = base_grid["tangent_y"].astype(np.float64)
    up = base_grid["up"].astype(np.float64)
    positions = base_positions.astype(np.float64) + (
        up[None] * (height * float(position_strength))[:, None]
    )
    normals = (
        up[None]
        - float(normal_strength) * grad[:, 0:1] * tx[None]
        - float(normal_strength) * grad[:, 1:2] * ty[None]
    )
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1.0e-9

    return {
        "positions": positions.astype(np.float32),
        "scales": base_grid["scales"],
        "rotations": base_grid["rotations"],
        "opacities": base_grid["opacities"],
        "colors": base_grid["colors"],
        "normals_world": normals.astype(np.float32),
        "height": height.astype(np.float32),
    }


@torch.no_grad()
def apply_ripples_torch(
    base_grid,
    events,
    time_value,
    normal_strength=1.0,
    position_strength=0.2,
    max_displacement=0.03,
    radius_noise_strength=0.0,
    radius_noise_scale=0.75,
    radius_noise_speed=0.2,
    micro_ripple_amplitude=0.0,
    micro_ripple_wavelength=0.09,
    micro_ripple_speed=0.35,
    micro_ripple_octaves=3,
    ripple_lifetime_fade=0.25,
):
    """CUDA version of apply_ripples that keeps water Gaussian tensors on GPU."""
    base_positions = base_grid["base_positions"]
    if base_positions.shape[0] == 0:
        return _empty_gaussians_torch(base_positions.device)

    xy = base_grid["plane_xy"]
    device = xy.device
    dtype = xy.dtype
    point_count = int(xy.shape[0])
    grad = torch.zeros((point_count, 2), dtype=dtype, device=device)
    compute_height = abs(float(position_strength)) > 1.0e-12
    height = torch.zeros((point_count,), dtype=dtype, device=device) if compute_height else None
    t = float(time_value)
    two_pi = 2.0 * math.pi
    noise_strength = float(radius_noise_strength)
    noise_scale = max(float(radius_noise_scale), 1.0e-6)
    noise_speed = float(radius_noise_speed)

    for event in events:
        if isinstance(event, dict):
            event = RippleEvent(**event)
        dt = t - float(event.start)
        if dt < 0.0:
            continue
        lifetime = max(float(getattr(event, "lifetime", 0.0)), 0.0)
        life_weight = 1.0
        if lifetime > 0.0:
            if dt > lifetime:
                continue
            fade = max(float(ripple_lifetime_fade), 0.0)
            if fade > 0.0:
                life_weight = min(1.0, max(0.0, (lifetime - dt) / fade))
        amp = float(event.amplitude)
        wavelength = max(float(event.wavelength), 1.0e-6)
        speed = float(event.speed)
        width = max(float(event.width), 1.0e-6)
        decay = max(float(event.decay), 0.0)
        center = torch.tensor(event.center, dtype=dtype, device=device).view(1, 2)
        delta = xy - center
        radius = torch.linalg.vector_norm(delta, dim=1).clamp_min(1.0e-6)
        warped_radius = radius
        if noise_strength > 0.0:
            warp = torch.zeros_like(radius)
            noise_dirs = (
                (0.9238795, 0.3826834, 0.0, 1.0, 0.55),
                (-0.2588190, 0.9659258, 1.7, 1.7, 0.30),
                (0.6427876, -0.7660444, 3.1, 2.6, 0.15),
            )
            for dx, dy, phase_shift, freq_mul, weight in noise_dirs:
                phase_noise = (
                    (xy[:, 0] * dx + xy[:, 1] * dy)
                    * (two_pi * freq_mul / noise_scale)
                    + noise_speed * t
                    + phase_shift
                )
                warp.add_(weight * torch.sin(phase_noise))
            warped_radius = radius + noise_strength * warp
        signed_ring_distance = warped_radius - speed * dt
        envelope = torch.exp(-0.5 * torch.square(signed_ring_distance / width))
        if decay > 0.0:
            envelope = envelope * math.exp(-decay * dt)
        envelope = envelope * life_weight
        phase = (two_pi / wavelength) * signed_ring_distance
        sin_phase = torch.sin(phase)
        cos_phase = torch.cos(phase)
        if compute_height:
            height.add_(amp * envelope * sin_phase)
        dh_ds = amp * envelope * (
            (two_pi / wavelength) * cos_phase
            - (signed_ring_distance / (width * width)) * sin_phase
        )
        grad.add_(delta * (dh_ds / radius).unsqueeze(1))

    micro_amp = float(micro_ripple_amplitude)
    if micro_amp > 0.0:
        base_wavelength = max(float(micro_ripple_wavelength), 1.0e-6)
        micro_speed = float(micro_ripple_speed)
        octave_count = max(int(micro_ripple_octaves), 0)
        dirs = (
            (0.9848078, 0.1736482),
            (-0.4226183, 0.9063078),
            (0.1391731, -0.9902681),
            (0.7660444, 0.6427876),
            (-0.9396926, -0.3420201),
        )
        for octave in range(octave_count):
            dx, dy = dirs[octave % len(dirs)]
            wavelength = base_wavelength / (1.45 ** octave)
            amplitude = micro_amp / (1.9 ** octave)
            k = two_pi / wavelength
            phase = (
                (xy[:, 0] * dx + xy[:, 1] * dy) * k
                + micro_speed * (1.0 + 0.31 * octave) * t
                + 1.61803398875 * octave
            )
            cos_phase = torch.cos(phase)
            if compute_height:
                height.add_(amplitude * torch.sin(phase))
            grad[:, 0].add_(amplitude * k * cos_phase * dx)
            grad[:, 1].add_(amplitude * k * cos_phase * dy)

    tx = base_grid["tangent_x"].view(1, 3)
    ty = base_grid["tangent_y"].view(1, 3)
    up = base_grid["up"].view(1, 3)
    if compute_height:
        if max_displacement is not None and max_displacement > 0.0:
            height = height.clamp(-float(max_displacement), float(max_displacement))
        positions = base_positions + up * (height * float(position_strength)).unsqueeze(1)
        height_out = height
    else:
        positions = base_positions
        height_out = torch.empty((0,), dtype=dtype, device=device)
    normals = (
        up
        - float(normal_strength) * grad[:, 0:1] * tx
        - float(normal_strength) * grad[:, 1:2] * ty
    )
    normals = torch.nn.functional.normalize(normals, dim=1)

    return {
        "positions": positions,
        "scales": base_grid["scales"],
        "rotations": base_grid["rotations"],
        "opacities": base_grid["opacities"],
        "colors": base_grid["colors"],
        "normals_world": normals,
        "height": height_out,
    }
