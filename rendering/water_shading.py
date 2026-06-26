"""Per-pixel water shading utilities for procedural shallow water."""

import torch
import torch.nn.functional as F


def view_directions_camera(cam):
    """Return outgoing view directions, surface to camera, in camera space."""
    h_img, w_img = int(cam.image_height), int(cam.image_width)
    device = cam.world_view_transform.device
    ix, iy = torch.meshgrid(
        torch.arange(w_img, device=device, dtype=torch.float32),
        torch.arange(h_img, device=device, dtype=torch.float32),
        indexing="xy",
    )
    ray_x = (ix - cam.Cx) / cam.Fx
    ray_y = (iy - cam.Cy) / cam.Fy
    rays = torch.stack([ray_x, ray_y, torch.ones_like(ray_x)], dim=0)
    return -F.normalize(rays, dim=0)


def world_dir_to_camera(cam, direction_world):
    direction = torch.as_tensor(
        direction_world,
        dtype=torch.float32,
        device=cam.world_view_transform.device,
    )
    direction = F.normalize(direction, dim=-1)
    return direction @ cam.world_view_transform[:3, :3]


def fresnel_schlick(cos_theta, f0=0.02):
    cos_theta = cos_theta.clamp(0.0, 1.0)
    return f0 + (1.0 - f0) * (1.0 - cos_theta).pow(5)


def blinn_phong_highlight(n_cam, l_cam, v_cam, shininess=96.0):
    half_vec = F.normalize(l_cam + v_cam, dim=0)
    n_dot_h = (n_cam * half_vec).sum(dim=0).clamp(0.0, 1.0)
    return n_dot_h.pow(shininess), half_vec


def image_refraction(image_src, n_cam, water_depth, k_scale=30.0):
    """Screen-space shallow refraction by normal.xy * water_depth."""
    _, h_img, w_img = image_src.shape
    device = image_src.device
    ix, iy = torch.meshgrid(
        torch.arange(w_img, device=device, dtype=torch.float32),
        torch.arange(h_img, device=device, dtype=torch.float32),
        indexing="xy",
    )
    offset = (k_scale * water_depth).clamp(min=0.0)
    u_src = ix + n_cam[0] * offset
    v_src = iy + n_cam[1] * offset
    gx = 2.0 * u_src / max(w_img - 1, 1) - 1.0
    gy = 2.0 * v_src / max(h_img - 1, 1) - 1.0
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
    sampled = F.grid_sample(
        image_src.unsqueeze(0),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return sampled.squeeze(0)
