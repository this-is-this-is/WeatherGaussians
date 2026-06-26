"""Simple screen-space reflection for water pixels."""

import torch
import torch.nn.functional as F


@torch.no_grad()
def screen_space_reflection(
    image_src,
    depth_src,
    n_cam,
    cam,
    water_mask,
    surface_depth=None,
    max_steps=64,
    step_length=0.1,
    tolerance=0.05,
    sky_color=(0.55, 0.66, 0.85),
):
    """Return reflected RGB for wet pixels, with a constant sky fallback."""
    _, h_img, w_img = image_src.shape
    device = image_src.device
    sky = torch.tensor(sky_color, device=device, dtype=image_src.dtype)
    out = sky.view(3, 1, 1).expand(3, h_img, w_img).contiguous()
    if not water_mask.any():
        return out

    if surface_depth is None:
        surface_depth = depth_src

    ix, iy = torch.meshgrid(
        torch.arange(w_img, device=device, dtype=torch.float32),
        torch.arange(h_img, device=device, dtype=torch.float32),
        indexing="xy",
    )
    ray_x = (ix - cam.Cx) / cam.Fx
    ray_y = (iy - cam.Cy) / cam.Fy
    rays = torch.stack([ray_x, ray_y, torch.ones_like(ray_x)], dim=0)
    dirs = F.normalize(rays, dim=0)
    p_cam = rays * surface_depth.unsqueeze(0)

    v_dot_n = (dirs * n_cam).sum(dim=0, keepdim=True)
    r_cam = F.normalize(dirs - 2.0 * v_dot_n * n_cam, dim=0)
    march_mask = water_mask & (surface_depth > 0.0) & (r_cam[2] > 0.0)
    if not march_mask.any():
        return out

    sel = march_mask.nonzero(as_tuple=False)
    sy, sx = sel[:, 0], sel[:, 1]
    p0 = p_cam[:, sy, sx]
    rd = r_cam[:, sy, sx]
    count = p0.shape[1]
    hit_color = sky.view(3, 1).expand(3, count).contiguous().clone()
    hit_found = torch.zeros(count, dtype=torch.bool, device=device)

    p = p0 + rd * (step_length * 0.5)
    for _ in range(max_steps):
        p = p + rd * step_length
        z = p[2]
        valid_z = z > 1.0e-4
        u = (p[0] / z.clamp(min=1.0e-4)) * cam.Fx + cam.Cx
        v = (p[1] / z.clamp(min=1.0e-4)) * cam.Fy + cam.Cy
        in_screen = (u >= 0) & (u < w_img) & (v >= 0) & (v < h_img)
        active = (~hit_found) & valid_z & in_screen
        if not active.any():
            continue

        ui = u.clamp(0, w_img - 1).long()
        vi = v.clamp(0, h_img - 1).long()
        z_buf = depth_src[vi, ui]
        diff = z - z_buf
        hit = active & (diff > 0.0) & (diff < tolerance)
        if hit.any():
            sample_color = image_src[:, vi, ui]
            hit_color[:, hit] = sample_color[:, hit]
            hit_found = hit_found | hit

    out[:, sy, sx] = hit_color
    return out

