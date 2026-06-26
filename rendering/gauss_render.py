"""Direct rasterisation helper for temporary Gaussian clouds.

The trained-scene renderer expects a GaussianModel. Procedural water is built
fresh per frame, so this module calls diff-plane-rasterization directly and
returns color, alpha, depth, and an alpha-blended normal map.
"""

import math
import sys
from pathlib import Path

import torch

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_RASTERIZER_ROOT = _PROJECT_ROOT / "submodules" / "diff-plane-rasterization"
_RASTERIZER_BUILD_DIRS = sorted((_RASTERIZER_ROOT / "build").glob("lib.*"))
for _path in [_RASTERIZER_ROOT] + _RASTERIZER_BUILD_DIRS:
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from diff_plane_rasterization import (  # noqa: E402
    GaussianRasterizationSettings as PlaneSettings,
    GaussianRasterizer as PlaneRasterizer,
)


def _empty_pkg(cam, bg_color):
    h_img, w_img = int(cam.image_height), int(cam.image_width)
    device = bg_color.device
    return {
        "render": bg_color[:, None, None].expand(3, h_img, w_img).clone(),
        "depth": torch.zeros(h_img, w_img, device=device),
        "alpha": torch.zeros(h_img, w_img, device=device),
        "normal": torch.zeros(3, h_img, w_img, device=device),
    }


def render_gaussians(
    cam,
    means3d,
    opacity,
    colors,
    scales,
    rotations,
    bg_color,
    normals_world=None,
    scale_modifier=1.0,
):
    """Splat arbitrary Gaussians in the view of ``cam``.

    Args:
        means3d: (N, 3) world-space centers.
        opacity: (N, 1) activated opacities in [0, 1].
        colors: (N, 3) precomputed RGB in [0, 1].
        scales: (N, 3) activated Gaussian scales.
        rotations: (N, 4) quaternions.
        normals_world: optional (N, 3) normals to alpha-blend.
    """
    if means3d.numel() == 0:
        return _empty_pkg(cam, bg_color)

    tanfovx = math.tan(cam.FoVx * 0.5)
    tanfovy = math.tan(cam.FoVy * 0.5)

    means2d = torch.zeros_like(means3d, requires_grad=False)
    means2d_abs = torch.zeros_like(means3d, requires_grad=False)
    raster_settings = PlaneSettings(
        image_height=int(cam.image_height),
        image_width=int(cam.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scale_modifier,
        viewmatrix=cam.world_view_transform,
        projmatrix=cam.full_proj_transform,
        sh_degree=0,
        campos=cam.camera_center,
        prefiltered=False,
        render_geo=True,
        debug=False,
    )
    rasterizer = PlaneRasterizer(raster_settings=raster_settings)

    rotations = torch.nn.functional.normalize(rotations, dim=-1)
    pts_in_cam = (
        means3d @ cam.world_view_transform[:3, :3]
        + cam.world_view_transform[3, :3]
    )

    if normals_world is not None:
        local_normal = normals_world @ cam.world_view_transform[:3, :3]
        local_normal = torch.nn.functional.normalize(local_normal, dim=-1)
        signed = (local_normal * pts_in_cam).sum(-1)
        flip = signed > 0.0
        local_normal[flip] = -local_normal[flip]
    else:
        local_normal = torch.zeros_like(pts_in_cam)
        local_normal[:, 2] = -1.0

    local_distance = (-(local_normal * pts_in_cam).sum(-1)).clamp_min(1.0e-6)
    all_map = torch.zeros((means3d.shape[0], 5), device=means3d.device, dtype=means3d.dtype)
    all_map[:, :3] = local_normal
    all_map[:, 3] = 1.0
    all_map[:, 4] = local_distance

    rendered_image, radii, _, out_all_map, plane_depth = rasterizer(
        means3D=means3d,
        means2D=means2d,
        means2D_abs=means2d_abs,
        shs=None,
        colors_precomp=colors,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        all_map=all_map,
        cov3D_precomp=None,
    )

    return {
        "render": rendered_image,
        "depth": plane_depth.squeeze(),
        "alpha": out_all_map[3],
        "normal": out_all_map[0:3],
        "radii": radii,
    }

