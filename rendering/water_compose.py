"""Compose procedural water over the rendered Gaussian scene."""

import numpy as np
import torch

from gaussian_renderer import render
from rendering.gauss_render import render_gaussians
from rendering.ssr import screen_space_reflection
from rendering.water_shading import (
    blinn_phong_highlight,
    fresnel_schlick,
    image_refraction,
    view_directions_camera,
    world_dir_to_camera,
)


def _to_t(arr, device, dtype=torch.float32):
    if torch.is_tensor(arr):
        return arr.to(device=device, dtype=dtype)
    return torch.from_numpy(np.ascontiguousarray(arr)).to(device=device, dtype=dtype)


def render_water_effect(
    cam,
    gaussians,
    pipe,
    bg,
    water_gauss,
    water_depth=0.02,
    sun_direction_world=(-0.3, -0.6, -1.0),
    enable_ssr=True,
    params=None,
    occluder_gauss=None,
    splash_gauss=None,
    rain_gauss=None,
    scene_cache=None,
    occlusion_cache=None,
):
    """Render scene, rasterize water Gaussians, shade water, and composite."""
    params = {} if params is None else params
    device = bg.device
    if scene_cache is None:
        scene_pkg = render(
            cam,
            gaussians,
            pipe,
            bg,
            app_model=None,
            return_plane=True,
            return_depth_normal=False,
        )
        image_src = scene_pkg["render"].clamp(0.0, 1.0)
        depth_src = scene_pkg["plane_depth"].squeeze()
    else:
        image_src = scene_cache["image_src"]
        depth_src = scene_cache["depth_src"]

    def composite_rain_layer(image, depth):
        rain_alpha_out = torch.zeros_like(depth_src)
        if rain_gauss is None or rain_gauss["positions"].shape[0] == 0:
            return image, depth, rain_alpha_out

        rain_pkg = render_gaussians(
            cam,
            _to_t(rain_gauss["positions"], device),
            _to_t(rain_gauss["opacities"], device),
            _to_t(rain_gauss["colors"], device),
            _to_t(rain_gauss["scales"], device),
            _to_t(rain_gauss["rotations"], device),
            torch.zeros_like(bg),
            normals_world=None,
        )
        rain_alpha = rain_pkg["alpha"].clamp(0.0, 1.0)
        rain_depth = rain_pkg["depth"].squeeze()
        rain_alpha_threshold = float(params.get("rain_alpha_threshold", 0.005))
        rain_depth_tolerance = float(params.get("rain_depth_tolerance", 0.02))
        rain_mask = (
            (rain_alpha > rain_alpha_threshold)
            & (rain_depth > 0.0)
            & ((depth <= 0.0) | (rain_depth <= depth + rain_depth_tolerance))
        )
        rain_blend_strength = float(params.get("rain_blend_strength", 1.0))
        rain_blend = (rain_alpha * rain_blend_strength).clamp(0.0, 1.0)
        rain_blend = torch.where(rain_mask, rain_blend, torch.zeros_like(rain_blend))

        color_scale = 1.0
        if bool(params.get("rain_brightness_adjust", True)):
            target = float(params.get("rain_target_brightness", 0.85))
            avg = image_src.mean().detach()
            color_scale = torch.clamp(target * avg / 0.5 + 0.5, 0.4, 1.2)

        rain_rgb = rain_pkg["render"].clamp(0.0, 1.0) * rain_blend_strength * color_scale
        rain_rgb = rain_rgb * rain_mask.unsqueeze(0).to(rain_rgb.dtype)
        image = (rain_rgb + (1.0 - rain_blend).unsqueeze(0) * image).clamp(0.0, 1.0)
        depth = torch.where(rain_mask, rain_depth, depth)
        return image, depth, rain_blend

    if water_gauss["positions"].shape[0] == 0:
        empty_mask = torch.zeros_like(depth_src, dtype=torch.bool)
        image, depth, rain_alpha = composite_rain_layer(image_src, depth_src)
        return {
            "image": image,
            "depth": depth,
            "water_mask": empty_mask,
            "water_alpha": torch.zeros_like(depth_src),
            "water_depth": torch.zeros_like(depth_src),
            "water_normal_cam": torch.zeros_like(image_src),
            "I_src": image_src,
            "I_spec": image_src,
            "I_refra": image_src,
            "I_highl": torch.zeros_like(image_src),
            "F": torch.zeros_like(depth_src),
            "occlusion_alpha": torch.ones_like(depth_src),
            "splash_alpha": torch.zeros_like(depth_src),
            "rain_alpha": rain_alpha,
        }

    means3d = _to_t(water_gauss["positions"], device)
    opacity = _to_t(water_gauss["opacities"], device)
    colors = _to_t(water_gauss["colors"], device)
    scales = _to_t(water_gauss["scales"], device)
    rotations = _to_t(water_gauss["rotations"], device)
    normals_world = _to_t(water_gauss["normals_world"], device)

    water_pkg = render_gaussians(
        cam,
        means3d,
        opacity,
        colors,
        scales,
        rotations,
        bg,
        normals_world=normals_world,
    )
    water_alpha = water_pkg["alpha"].clamp(0.0, 1.0)
    depth_water = water_pkg["depth"]
    n_cam = torch.nn.functional.normalize(water_pkg["normal"], dim=0)

    alpha_threshold = float(params.get("alpha_threshold", 0.05))
    occlusion_tolerance = float(params.get("occlusion_tolerance", 0.08))
    if occlusion_cache is not None:
        occlusion_depth = occlusion_cache["depth"]
        occlusion_alpha = occlusion_cache["alpha"]
    elif occluder_gauss is not None:
        occ_pkg = render_gaussians(
            cam,
            _to_t(occluder_gauss["positions"], device),
            _to_t(occluder_gauss["opacities"], device),
            _to_t(occluder_gauss["colors"], device),
            _to_t(occluder_gauss["scales"], device),
            _to_t(occluder_gauss["rotations"], device),
            torch.zeros_like(bg),
            normals_world=_to_t(occluder_gauss["normals_world"], device),
        )
        occlusion_depth = occ_pkg["depth"].squeeze()
        occlusion_alpha = occ_pkg["alpha"].clamp(0.0, 1.0)
    else:
        occlusion_depth = depth_src
        occlusion_alpha = torch.ones_like(depth_src)

    no_occluder = occlusion_depth <= 0.0
    visible_depth = no_occluder | (depth_water <= occlusion_depth + occlusion_tolerance)
    water_mask = (water_alpha > alpha_threshold) & (depth_water > 0.0) & visible_depth

    water_depth_map = torch.full_like(depth_src, float(water_depth))
    water_depth_map = torch.where(water_mask, water_depth_map, torch.zeros_like(water_depth_map))

    view_dir = view_directions_camera(cam)
    light_dir = -world_dir_to_camera(cam, sun_direction_world)
    light_dir = torch.nn.functional.normalize(light_dir, dim=-1)
    light_dir = light_dir.view(3, 1, 1).expand(3, *depth_src.shape)

    shininess = float(params.get("shininess", 96.0))
    sun_intensity = float(params.get("sun_intensity", 1.0))
    sun_color = torch.tensor(
        params.get("sun_color", (1.0, 0.96, 0.86)),
        device=device,
        dtype=image_src.dtype,
    ).view(3, 1, 1)
    highlight, half_vec = blinn_phong_highlight(n_cam, light_dir, view_dir, shininess)
    highlight_rgb = sun_intensity * sun_color * highlight.unsqueeze(0)

    f0 = float(params.get("F0", 0.02))
    fresnel = fresnel_schlick((half_vec * view_dir).sum(dim=0), f0=f0)

    k_scale = float(params.get("k_scale", 30.0))
    image_refra = image_refraction(image_src, n_cam, water_depth_map, k_scale=k_scale)

    if enable_ssr:
        image_spec = screen_space_reflection(
            image_src,
            depth_src,
            n_cam,
            cam,
            water_mask=water_mask,
            surface_depth=depth_water,
            max_steps=int(params.get("ssr_steps", 64)),
            step_length=float(params.get("ssr_step", 0.1)),
            tolerance=float(params.get("ssr_tol", 0.05)),
            sky_color=tuple(params.get("sky_color", (0.55, 0.66, 0.85))),
        )
    else:
        sky = torch.tensor(
            params.get("sky_color", (0.55, 0.66, 0.85)),
            device=device,
            dtype=image_src.dtype,
        )
        image_spec = sky.view(3, 1, 1).expand(3, *depth_src.shape).contiguous()

    n_dot_v = (n_cam * view_dir).sum(0).clamp(min=0.0)
    highlight_rgb = highlight_rgb * n_dot_v.unsqueeze(0)
    fresnel = fresnel * n_dot_v
    water_rgb = (1.0 - fresnel.unsqueeze(0)) * image_refra
    water_rgb = water_rgb + fresnel.unsqueeze(0) * (image_spec + highlight_rgb)
    tint_strength = float(params.get("tint_strength", 0.0))
    if tint_strength > 0.0:
        tint = torch.tensor(
            params.get("tint_color", (0.2, 0.62, 1.0)),
            device=device,
            dtype=image_src.dtype,
        ).view(3, 1, 1)
        tint_strength = max(0.0, min(tint_strength, 1.0))
        water_rgb = (1.0 - tint_strength) * water_rgb + tint_strength * tint

    blend_strength = float(params.get("blend_strength", 1.0))
    blend = (water_alpha * blend_strength).clamp(0.0, 1.0)
    blend = torch.where(water_mask, blend, torch.zeros_like(blend))
    image = (blend.unsqueeze(0) * water_rgb + (1.0 - blend.unsqueeze(0)) * image_src)
    image = image.clamp(0.0, 1.0)
    depth = torch.where(water_mask, depth_water, depth_src)
    splash_alpha_out = torch.zeros_like(depth_src)

    if splash_gauss is not None and splash_gauss["positions"].shape[0] > 0:
        splash_pkg = render_gaussians(
            cam,
            _to_t(splash_gauss["positions"], device),
            _to_t(splash_gauss["opacities"], device),
            _to_t(splash_gauss["colors"], device),
            _to_t(splash_gauss["scales"], device),
            _to_t(splash_gauss["rotations"], device),
            torch.zeros_like(bg),
            normals_world=_to_t(splash_gauss["normals_world"], device),
        )
        splash_alpha = splash_pkg["alpha"].clamp(0.0, 1.0)
        splash_depth = splash_pkg["depth"].squeeze()
        splash_alpha_threshold = float(params.get("splash_alpha_threshold", 0.01))
        splash_depth_tolerance = float(params.get("splash_depth_tolerance", 0.03))
        splash_visible_depth = no_occluder | (splash_depth <= occlusion_depth + occlusion_tolerance)
        splash_in_front = (depth <= 0.0) | (splash_depth <= depth + splash_depth_tolerance)
        splash_mask = (
            (splash_alpha > splash_alpha_threshold)
            & (splash_depth > 0.0)
            & splash_visible_depth
            & splash_in_front
        )
        splash_blend_strength = float(params.get("splash_blend_strength", 1.0))
        splash_blend = (splash_alpha * splash_blend_strength).clamp(0.0, 1.0)
        splash_blend = torch.where(splash_mask, splash_blend, torch.zeros_like(splash_blend))
        image = (
            splash_pkg["render"].clamp(0.0, 1.0) * splash_blend_strength
            + (1.0 - splash_blend).unsqueeze(0) * image
        ).clamp(0.0, 1.0)
        depth = torch.where(splash_mask, splash_depth, depth)
        splash_alpha_out = splash_blend

    image, depth, rain_alpha_out = composite_rain_layer(image, depth)

    return {
        "image": image,
        "depth": depth,
        "water_mask": water_mask,
        "water_alpha": water_alpha,
        "water_depth": water_depth_map,
        "water_normal_cam": n_cam,
        "I_src": image_src,
        "I_spec": image_spec,
        "I_refra": image_refra,
        "I_highl": highlight_rgb,
        "F": fresnel,
        "occlusion_alpha": occlusion_alpha,
        "splash_alpha": splash_alpha_out,
        "rain_alpha": rain_alpha_out,
    }


def build_scene_cache(cam, gaussians, pipe, bg):
    """Render static scene inputs once for a fixed camera."""
    scene_pkg = render(
        cam,
        gaussians,
        pipe,
        bg,
        app_model=None,
        return_plane=True,
        return_depth_normal=False,
    )
    return {
        "image_src": scene_pkg["render"].clamp(0.0, 1.0).detach(),
        "depth_src": scene_pkg["plane_depth"].squeeze().detach(),
    }


def build_occlusion_cache(cam, occluder_gauss, bg):
    """Rasterize static height occluders once for a fixed camera."""
    if occluder_gauss is None:
        return None
    device = bg.device
    occ_pkg = render_gaussians(
        cam,
        _to_t(occluder_gauss["positions"], device),
        _to_t(occluder_gauss["opacities"], device),
        _to_t(occluder_gauss["colors"], device),
        _to_t(occluder_gauss["scales"], device),
        _to_t(occluder_gauss["rotations"], device),
        torch.zeros_like(bg),
        normals_world=_to_t(occluder_gauss["normals_world"], device),
    )
    return {
        "depth": occ_pkg["depth"].squeeze().detach(),
        "alpha": occ_pkg["alpha"].clamp(0.0, 1.0).detach(),
    }
