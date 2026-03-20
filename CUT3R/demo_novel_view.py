#!/usr/bin/env python3
"""
Run standard CUT3R demo inference, then append an automatic left-side novel view.
"""

import argparse
import os
import shutil
import time

import imageio.v2 as iio
import numpy as np
import torch

from add_ckpt_path import add_path_to_dust3r
from demo import parse_seq_path, prepare_input, prepare_output


NOVEL_EDGE_COLOR = [1.0, 0.45, 0.0]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run CUT3R demo inference and append a left-side 90-degree novel view."
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="src/cut3r_512_dpt_4_64.pth",
        help="Path to the pretrained model checkpoint.",
    )
    parser.add_argument(
        "--seq_path",
        type=str,
        default="",
        help="Path to the directory containing the image sequence.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run inference on (e.g., 'cuda' or 'cpu').",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=512,
        help="Input resize. Use 224 for the linear model and 512 for the DPT model.",
    )
    parser.add_argument(
        "--vis_threshold",
        type=float,
        default=1.5,
        help="Visualization threshold for the point cloud viewer.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./demo_tmp",
        help="Directory used for exported outputs.",
    )
    return parser.parse_args(argv)


def to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def normalize(vec, fallback=None, eps=1e-8):
    vec = np.asarray(vec, dtype=np.float64)
    norm = np.linalg.norm(vec)
    if np.isfinite(norm) and norm > eps:
        return vec / norm
    if fallback is None:
        raise ValueError("Cannot normalize a degenerate vector without fallback.")
    fallback = np.asarray(fallback, dtype=np.float64)
    fallback_norm = np.linalg.norm(fallback)
    if not np.isfinite(fallback_norm) or fallback_norm <= eps:
        raise ValueError("Fallback vector is also degenerate.")
    return fallback / fallback_norm


def generate_pseudo_intrinsics(h, w):
    focal = float((h**2 + w**2) ** 0.5)
    return np.array(
        [[focal, 0.0, w / 2.0], [0.0, focal, h / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def build_intrinsics_from_cam_dict(cam_dict, h, w, ref_idx=0):
    focal = float(np.asarray(cam_dict["focal"][ref_idx]).reshape(-1)[0])
    pp = np.asarray(cam_dict["pp"][ref_idx], dtype=np.float32).reshape(2)
    if not np.isfinite(focal) or focal <= 0 or not np.isfinite(pp).all():
        return generate_pseudo_intrinsics(h, w)

    intrinsics = np.eye(3, dtype=np.float32)
    intrinsics[0, 0] = focal
    intrinsics[1, 1] = focal
    intrinsics[0, 2] = pp[0]
    intrinsics[1, 2] = pp[1]
    return intrinsics


def make_ray_map(c2w, h, w, intrinsics):
    i, j = np.meshgrid(np.arange(w), np.arange(h), indexing="xy")
    grid = np.stack([i, j, np.ones_like(i)], axis=-1)
    ro = c2w[:3, 3]
    rd = np.linalg.inv(intrinsics) @ grid.reshape(-1, 3).T
    rd = (c2w @ np.vstack([rd, np.ones_like(rd[0])])).T[:, :3].reshape(h, w, 3)
    rd = rd / np.linalg.norm(rd, axis=-1, keepdims=True)
    ro = np.broadcast_to(ro, (h, w, 3))
    return np.concatenate([ro, rd], axis=-1).astype(np.float32)


def collect_valid_points(pts3d, conf=None, conf_threshold=None):
    pts3d = to_numpy(pts3d)
    if pts3d.ndim == 4:
        pts3d = pts3d[0]
    points = pts3d.reshape(-1, 3)
    mask = np.isfinite(points).all(axis=-1)
    if conf is not None:
        conf = to_numpy(conf)
        if conf.ndim == 3:
            conf = conf[0]
        conf = conf.reshape(-1)
        mask &= np.isfinite(conf)
        if conf_threshold is not None:
            mask &= conf > conf_threshold
    return points[mask]


def robust_centroid(points):
    center = np.median(points, axis=0)
    if len(points) >= 32:
        distances = np.linalg.norm(points - center[None], axis=-1)
        keep = distances <= np.quantile(distances, 0.9)
        if np.count_nonzero(keep) >= 8:
            center = points[keep].mean(axis=0)
    return center.astype(np.float32)


def estimate_scene_target(pts3ds_other, conf, conf_threshold=1.0):
    frame0_confident = collect_valid_points(
        pts3ds_other[0], conf=conf[0], conf_threshold=conf_threshold
    )
    if len(frame0_confident) >= 16:
        return robust_centroid(frame0_confident), frame0_confident

    frame0_all = collect_valid_points(pts3ds_other[0])
    if len(frame0_all) >= 16:
        return robust_centroid(frame0_all), frame0_all

    all_points = [collect_valid_points(points) for points in pts3ds_other]
    all_points = [points for points in all_points if len(points) > 0]
    if not all_points:
        raise ValueError("Unable to estimate a scene target from any finite points.")

    merged = np.concatenate(all_points, axis=0)
    return robust_centroid(merged), merged


def build_pose_from_cam_dict(cam_dict, idx=0):
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = np.asarray(cam_dict["R"][idx], dtype=np.float32)
    pose[:3, 3] = np.asarray(cam_dict["t"][idx], dtype=np.float32)
    return pose


def build_left_novel_pose(ref_pose, target, scene_points):
    ref_R = ref_pose[:3, :3].astype(np.float64)
    ref_t = ref_pose[:3, 3].astype(np.float64)
    target = np.asarray(target, dtype=np.float64)

    ref_vec = ref_t - target
    radius = np.linalg.norm(ref_vec)
    if not np.isfinite(radius) or radius < 1e-6:
        radial_points = np.asarray(scene_points, dtype=np.float64)
        if len(radial_points) > 0:
            radius = np.median(np.linalg.norm(radial_points - target[None], axis=-1))
        if not np.isfinite(radius) or radius < 1e-6:
            radius = 1.0

    ref_dir = normalize(ref_vec, fallback=ref_R[:, 2])
    left_hint = normalize(-ref_R[:, 0], fallback=np.array([-1.0, 0.0, 0.0]))
    left_dir = left_hint - np.dot(left_hint, ref_dir) * ref_dir
    if np.linalg.norm(left_dir) < 1e-6:
        left_dir = np.cross(ref_R[:, 1], ref_dir)
    left_dir = normalize(left_dir, fallback=left_hint)

    novel_t = target + left_dir * radius
    novel_z = normalize(target - novel_t, fallback=ref_R[:, 2])
    ref_y = normalize(ref_R[:, 1], fallback=np.array([0.0, 1.0, 0.0]))

    novel_x = np.cross(ref_y, novel_z)
    if np.linalg.norm(novel_x) < 1e-6:
        novel_x = ref_R[:, 0] - np.dot(ref_R[:, 0], novel_z) * novel_z
    novel_x = normalize(novel_x, fallback=ref_R[:, 0])
    novel_y = normalize(np.cross(novel_z, novel_x), fallback=ref_y)
    novel_x = normalize(np.cross(novel_y, novel_z), fallback=novel_x)

    novel_R = np.stack([novel_x, novel_y, novel_z], axis=1)
    u, _, vh = np.linalg.svd(novel_R)
    novel_R = u @ vh
    if np.linalg.det(novel_R) < 0:
        u[:, -1] *= -1
        novel_R = u @ vh

    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = novel_R.astype(np.float32)
    pose[:3, 3] = novel_t.astype(np.float32)
    return pose


def build_ray_only_view(novel_pose, intrinsics, h, w, view_idx):
    ray_map = torch.from_numpy(make_ray_map(novel_pose, h, w, intrinsics))[None].float()
    return {
        "img": torch.full((1, 3, h, w), torch.nan, dtype=torch.float32),
        "ray_map": ray_map,
        "true_shape": torch.from_numpy(np.int32([[h, w]])),
        "idx": view_idx,
        "instance": str(view_idx),
        "camera_pose": torch.from_numpy(np.eye(4, dtype=np.float32)).unsqueeze(0),
        "img_mask": torch.tensor(False).unsqueeze(0),
        "ray_mask": torch.tensor(True).unsqueeze(0),
        "update": torch.tensor(False).unsqueeze(0),
        "reset": torch.tensor(False).unsqueeze(0),
    }


def run_novel_view_inference(model, device, state_args, novel_pose, intrinsics, h, w, idx):
    from src.dust3r.inference import inference_step
    from src.dust3r.utils.geometry import geotrf

    novel_view = build_ray_only_view(novel_pose, intrinsics, h, w, idx)
    result = inference_step(novel_view, state_args[-1], model, device)
    pred = result["pred"]

    pts3d_self = pred["pts3d_in_self_view"].cpu()
    pose_tensor = torch.from_numpy(novel_pose).unsqueeze(0)
    pts3d_world = geotrf(pose_tensor, pts3d_self).cpu()
    colors = 0.5 * (pred["rgb"].cpu() + 1.0)
    conf = pred["conf"].cpu()
    depth = pts3d_self[..., 2].cpu()

    return {
        "pts3d_world": pts3d_world,
        "colors": colors,
        "conf": conf,
        "depth": depth,
        "pose": novel_pose,
        "intrinsics": intrinsics,
    }


def save_novel_view_output(novel_output, output_dir):
    save_dir = os.path.join(output_dir, "novel_left_90")
    os.makedirs(save_dir, exist_ok=True)

    color = to_numpy(novel_output["colors"][0]).clip(0.0, 1.0)
    depth = to_numpy(novel_output["depth"][0])
    conf = to_numpy(novel_output["conf"][0])

    iio.imwrite(os.path.join(save_dir, "color.png"), (color * 255).astype(np.uint8))
    np.save(os.path.join(save_dir, "depth.npy"), depth)
    np.save(os.path.join(save_dir, "conf.npy"), conf)
    np.savez(
        os.path.join(save_dir, "camera.npz"),
        pose=novel_output["pose"],
        intrinsics=novel_output["intrinsics"],
    )
    return save_dir


def append_camera(cam_dict, novel_pose, intrinsics):
    updated = {key: np.copy(value) for key, value in cam_dict.items()}
    focal = np.array([intrinsics[0, 0]], dtype=np.float32)
    pp = np.array([[intrinsics[0, 2], intrinsics[1, 2]]], dtype=np.float32)
    updated["focal"] = np.concatenate([updated["focal"], focal], axis=0)
    updated["pp"] = np.concatenate([updated["pp"], pp], axis=0)
    updated["R"] = np.concatenate(
        [updated["R"], novel_pose[:3, :3][None].astype(np.float32)], axis=0
    )
    updated["t"] = np.concatenate(
        [updated["t"], novel_pose[:3, 3][None].astype(np.float32)], axis=0
    )
    return updated


def angle_degrees(a, b):
    a = normalize(a, fallback=np.array([1.0, 0.0, 0.0]))
    b = normalize(b, fallback=np.array([1.0, 0.0, 0.0]))
    cosine = np.clip(np.dot(a, b), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def run_inference(args):
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available. Switching to CPU.")
        device = "cpu"

    add_path_to_dust3r(args.model_path)

    from src.dust3r.inference import inference
    from src.dust3r.model import ARCroco3DStereo
    from viser_utils import PointCloudViewer

    img_paths, tmpdirname = parse_seq_path(args.seq_path)
    if not img_paths:
        print(f"No images found in {args.seq_path}. Please verify the path.")
        return

    print(f"Found {len(img_paths)} images in {args.seq_path}.")
    views = prepare_input(
        img_paths=img_paths,
        img_mask=[True] * len(img_paths),
        size=args.size,
        revisit=1,
        update=True,
    )
    if tmpdirname is not None:
        shutil.rmtree(tmpdirname)

    print(f"Loading model from {args.model_path}...")
    model = ARCroco3DStereo.from_pretrained(args.model_path).to(device)
    model.eval()

    print("Running sequence inference...")
    start_time = time.time()
    outputs, state_args = inference(views, model, device)
    total_time = time.time() - start_time
    print(
        f"Sequence inference completed in {total_time:.2f} seconds "
        f"(average {total_time / len(views):.2f} s per frame)."
    )

    print("Preparing standard output for visualization...")
    pts3ds_other, colors, conf, cam_dict = prepare_output(outputs, args.output_dir, 1, True)

    ref_pose = build_pose_from_cam_dict(cam_dict, idx=0)
    target, scene_points = estimate_scene_target(pts3ds_other, conf)
    h, w = pts3ds_other[0].shape[1:3]
    intrinsics = build_intrinsics_from_cam_dict(cam_dict, h, w, ref_idx=0)
    novel_pose = build_left_novel_pose(ref_pose, target, scene_points)

    print("Running automatic left-side novel-view inference...")
    novel_output = run_novel_view_inference(
        model=model,
        device=device,
        state_args=state_args,
        novel_pose=novel_pose,
        intrinsics=intrinsics,
        h=h,
        w=w,
        idx=len(pts3ds_other),
    )
    save_dir = save_novel_view_output(novel_output, args.output_dir)

    ref_vec = ref_pose[:3, 3] - target
    novel_vec = novel_pose[:3, 3] - target
    print(
        f"Novel view saved to {save_dir}. "
        f"Reference-to-novel angle: {angle_degrees(ref_vec, novel_vec):.2f} degrees."
    )

    pts3ds_other.append(novel_output["pts3d_world"])
    colors.append(novel_output["colors"])
    conf.append(novel_output["conf"])
    cam_dict = append_camera(cam_dict, novel_pose, intrinsics)

    pts3ds_to_vis = [points.cpu().numpy() for points in pts3ds_other]
    colors_to_vis = [color.cpu().numpy() for color in colors]
    edge_colors = [None] * len(pts3ds_to_vis)
    edge_colors[-1] = NOVEL_EDGE_COLOR

    print("Launching point cloud viewer...")
    viewer = PointCloudViewer(
        model,
        state_args,
        pts3ds_to_vis,
        colors_to_vis,
        conf,
        cam_dict,
        device=device,
        edge_color_list=edge_colors,
        show_camera=True,
        vis_threshold=args.vis_threshold,
        size=args.size,
    )
    viewer.run()


def main():
    args = parse_args()
    if not args.seq_path:
        print(
            "No inputs found! Please provide --seq_path with a directory or video path."
        )
        return
    run_inference(args)


if __name__ == "__main__":
    main()
