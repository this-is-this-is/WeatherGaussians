"""Render a simple visual preview of prepared water Gaussians.

This deliberately avoids SSR/ripples. It renders the trained scene, renders
the prepared water Gaussians as blue translucent spheres, and composites the
two so the water placement can be inspected directly.
"""

import argparse
import os

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel, render
from rendering.gauss_render import render_gaussians
from scene import Scene
from utils.general_utils import safe_state


def save_rgb(tensor, path):
    image = tensor.detach().clamp(0.0, 1.0).cpu().permute(1, 2, 0).numpy()
    Image.fromarray((image * 255.0).astype(np.uint8)).save(path)


def save_gray(tensor, path):
    image = tensor.detach().float().cpu()
    max_value = float(image.max())
    if max_value > 1.0e-8:
        image = image / max_value
    Image.fromarray((image.clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)).save(path)


def load_water_npz(path, color, opacity_scale):
    data = np.load(path)
    water = {
        "positions": data["positions"].astype(np.float32),
        "scales": data["scales"].astype(np.float32),
        "rotations": data["rotations"].astype(np.float32),
        "opacities": data["opacities"].astype(np.float32),
        "colors": data["colors"].astype(np.float32),
    }
    if color is not None:
        water["colors"][:] = np.asarray(color, dtype=np.float32)[None]
    water["opacities"] = np.clip(water["opacities"] * float(opacity_scale), 0.0, 0.99)
    normals = data["normals_world"] if "normals_world" in data.files else None
    if normals is not None:
        water["normals_world"] = normals.astype(np.float32)
    if "plane_normal" in data.files:
        water["plane_normal"] = data["plane_normal"].astype(np.float32)
    elif normals is not None and normals.shape[0] > 0:
        normal = normals.astype(np.float32).mean(axis=0)
        normal_norm = np.linalg.norm(normal)
        if normal_norm > 1.0e-8:
            water["plane_normal"] = normal / normal_norm
    if "plane_point" in data.files:
        water["plane_point"] = data["plane_point"].astype(np.float32)
    return water


def np_to_cuda(array):
    return torch.from_numpy(np.ascontiguousarray(array)).float().cuda()


def build_height_occluders(gaussians, water, min_height):
    if "plane_normal" not in water:
        raise RuntimeError("Water npz does not contain plane_normal/normals for height occlusion.")

    normal = np_to_cuda(water["plane_normal"])
    normal = torch.nn.functional.normalize(normal, dim=0)
    water_positions = np_to_cuda(water["positions"])
    water_level = torch.median(water_positions @ normal)
    scene_height = gaussians.get_xyz @ normal - water_level
    mask = scene_height >= float(min_height)

    if int(mask.sum()) == 0:
        empty = torch.empty((0, 3), dtype=torch.float32, device="cuda")
        return {
            "positions": empty,
            "opacities": torch.empty((0, 1), dtype=torch.float32, device="cuda"),
            "colors": empty,
            "scales": empty,
            "rotations": torch.empty((0, 4), dtype=torch.float32, device="cuda"),
            "normals_world": empty,
            "count": 0,
            "water_level": float(water_level),
        }

    return {
        "positions": gaussians.get_xyz[mask].detach().contiguous(),
        "opacities": gaussians.get_opacity[mask].detach().contiguous(),
        "colors": torch.zeros((int(mask.sum()), 3), dtype=torch.float32, device="cuda"),
        "scales": gaussians.get_scaling[mask].detach().contiguous(),
        "rotations": gaussians.get_rotation[mask].detach().contiguous(),
        "normals_world": gaussians.get_smallest_axis()[mask].detach().contiguous(),
        "count": int(mask.sum()),
        "water_level": float(water_level),
    }


def render_one_view(
    cam,
    gaussians,
    pipe,
    bg,
    water,
    out_dir,
    name,
    alpha_gain,
    depth_margin,
    occlusion_mode,
    occluders,
    no_depth_test,
):
    scene_pkg = render(
        cam,
        gaussians,
        pipe,
        bg,
        app_model=None,
        return_plane=True,
        return_depth_normal=False,
    )
    scene_rgb = scene_pkg["render"].clamp(0.0, 1.0)

    water_pkg = render_gaussians(
        cam,
        np_to_cuda(water["positions"]),
        np_to_cuda(water["opacities"]),
        np_to_cuda(water["colors"]),
        np_to_cuda(water["scales"]),
        np_to_cuda(water["rotations"]),
        torch.zeros_like(bg),
        normals_world=np_to_cuda(water["normals_world"]) if "normals_world" in water else None,
    )
    scene_depth = scene_pkg["plane_depth"].squeeze()
    water_depth = water_pkg["depth"].squeeze()
    raw_water_rgb = water_pkg["render"].clamp(0.0, 1.0)
    raw_alpha = water_pkg["alpha"].clamp(0.0, 1.0)
    raw_blend_alpha = (raw_alpha * float(alpha_gain)).clamp(0.0, 1.0)
    raw_composite = (
        raw_water_rgb + (1.0 - raw_blend_alpha).unsqueeze(0) * scene_rgb
    ).clamp(0.0, 1.0)

    if occlusion_mode == "height":
        occluder_pkg = render_gaussians(
            cam,
            occluders["positions"],
            occluders["opacities"],
            occluders["colors"],
            occluders["scales"],
            occluders["rotations"],
            torch.zeros_like(bg),
            normals_world=occluders["normals_world"],
        )
        occlusion_depth = occluder_pkg["depth"].squeeze()
        occlusion_alpha = occluder_pkg["alpha"].clamp(0.0, 1.0)
    else:
        occlusion_depth = scene_depth
        occlusion_alpha = torch.ones_like(scene_depth)

    no_occluder = occlusion_depth <= 1.0e-6
    depth_visible = (
        (water_depth > 1.0e-6)
        & (no_occluder | (water_depth <= occlusion_depth + float(depth_margin)))
    )
    water_alpha = raw_alpha * depth_visible.float()
    water_rgb = raw_water_rgb * depth_visible.float().unsqueeze(0)
    blend_alpha = (water_alpha * float(alpha_gain)).clamp(0.0, 1.0)
    composite = (water_rgb + (1.0 - blend_alpha).unsqueeze(0) * scene_rgb).clamp(0.0, 1.0)

    view_dir = os.path.join(out_dir, name)
    os.makedirs(view_dir, exist_ok=True)
    save_rgb(scene_rgb, os.path.join(view_dir, "scene.png"))
    save_rgb(raw_water_rgb, os.path.join(view_dir, "water_only_all.png"))
    save_gray(raw_alpha, os.path.join(view_dir, "water_alpha_raw.png"))
    save_rgb(raw_composite, os.path.join(view_dir, "water_added_all.png"))
    save_rgb(water_rgb, os.path.join(view_dir, "water_only_depth.png"))
    save_gray(water_alpha, os.path.join(view_dir, "water_alpha_depth.png"))
    save_rgb(composite, os.path.join(view_dir, "water_added_depth.png"))
    if occlusion_mode == "height":
        save_gray(occlusion_alpha, os.path.join(view_dir, "height_occluder_alpha.png"))
    if no_depth_test:
        save_rgb(raw_water_rgb, os.path.join(view_dir, "water_only.png"))
        save_gray(raw_alpha, os.path.join(view_dir, "water_alpha.png"))
        save_rgb(raw_composite, os.path.join(view_dir, "water_added.png"))
    else:
        save_rgb(water_rgb, os.path.join(view_dir, "water_only.png"))
        save_gray(water_alpha, os.path.join(view_dir, "water_alpha.png"))
        save_rgb(composite, os.path.join(view_dir, "water_added.png"))
    return (
        float(raw_alpha.max()),
        float(water_alpha.max()),
        float(water_alpha.mean()),
        int((raw_alpha > 1.0e-4).sum()),
        int((water_alpha > 1.0e-4).sum()),
    )


def main():
    parser = argparse.ArgumentParser(description="Render prepared water Gaussian preview")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--view_set", default="train", choices=["train", "test"])
    parser.add_argument("--view_indices", nargs="+", default=[0], type=int)
    parser.add_argument("--water_npz", default="output/bicycle_dsine_fixed/water_gaussians_pca_radius006_dense/water_gaussians.npz")
    parser.add_argument("--output_dir", default="")
    parser.add_argument("--water_color", nargs=3, default=[0.2, 0.65, 1.0], type=float)
    parser.add_argument("--water_opacity_scale", default=1.0, type=float)
    parser.add_argument("--alpha_gain", default=1.0, type=float)
    parser.add_argument("--depth_margin", default=0.05, type=float)
    parser.add_argument("--occlusion_mode", default="scene", choices=["scene", "height"])
    parser.add_argument("--occluder_min_height", default=0.12, type=float)
    parser.add_argument("--no_depth_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")

    args = get_combined_args(parser)
    safe_state(args.quiet)
    dataset = model.extract(args)
    pipe = pipeline.extract(args)
    water_path = args.water_npz
    if not os.path.isabs(water_path):
        water_path = os.path.join(os.getcwd(), water_path)
    out_dir = args.output_dir or os.path.join(dataset.model_path, "water_added_preview")

    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
        cams = scene.getTrainCameras() if args.view_set == "train" else scene.getTestCameras()
        bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
        bg = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
        water = load_water_npz(water_path, args.water_color, args.water_opacity_scale)
        print(f"Loaded water Gaussians: {water['positions'].shape[0]:,} from {water_path}")
        occluders = None
        if args.occlusion_mode == "height":
            occluders = build_height_occluders(gaussians, water, args.occluder_min_height)
            print(
                f"Height occluders: {occluders['count']:,} scene Gaussians "
                f"(min_height={args.occluder_min_height}, water_level={occluders['water_level']:.4f})"
            )

        for view_idx in tqdm(args.view_indices, desc="water preview"):
            cam = cams[int(view_idx)]
            name = f"{args.view_set}_{int(view_idx):03d}_{cam.image_name}"
            raw_max, visible_max, visible_mean, raw_covered, visible_covered = render_one_view(
                cam,
                gaussians,
                pipe,
                bg,
                water,
                out_dir,
                name,
                args.alpha_gain,
                args.depth_margin,
                args.occlusion_mode,
                occluders,
                args.no_depth_test,
            )
            print(
                f"{name}: raw_alpha max={raw_max:.4f}, raw_px={raw_covered:,}, "
                f"visible_alpha max={visible_max:.4f}, "
                f"visible_mean={visible_mean:.6f}, visible_px={visible_covered:,}"
            )
        print(f"Output: {out_dir}")


if __name__ == "__main__":
    torch.set_num_threads(8)
    main()
