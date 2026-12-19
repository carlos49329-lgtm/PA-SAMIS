"""Prepare the 150-frame KITTI subset and corresponding depth estimates.

Read the nateraw/kitti Parquet shard and retain the first 150 frames with
at least two traffic objects after filtering. Resize to 640 by 192. Fit
inverse depth to annotated distances when the within-box measurements vary
enough. Otherwise use a fixed transformation of normalized disparity.

The manifest uses project IDs. Frames 0000-0099 support search and training.
Within heldout_test, 0100-0114 select checkpoints and 0115-0149 form the test set.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from tqdm import tqdm


PARQUET_REPO = "nateraw/kitti"
PARQUET_FILE = "data/train-00000-of-00013-5723231dc9089e69.parquet"

KITTI_STR_TO_TRAFFIC: Dict[str, int] = {
    "Car": 0,
    "Van": 0,
    "Truck": 0,
    "Tram": 0,
    "Pedestrian": 1,
    "Person_sitting": 1,
    "Cyclist": 2,
}


def _decode_image(img_field) -> Image.Image:
    if isinstance(img_field, Image.Image):
        return img_field.convert("RGB")
    if isinstance(img_field, dict) and img_field.get("bytes") is not None:
        return Image.open(io.BytesIO(img_field["bytes"])).convert("RGB")
    if isinstance(img_field, (bytes, bytearray)):
        return Image.open(io.BytesIO(img_field)).convert("RGB")
    raise ValueError(f"Unsupported image column format: {type(img_field)}")


def _extract_kitti_labels(label_list, img_w: int, img_h: int):
    """Parse KITTI label dicts: exact pixel [x1, y1, x2, y2], class, and true 3D depth z (m)."""
    boxes, classes, z_depths = [], [], []
    if not isinstance(label_list, list):
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.float32),
        )
    for item in label_list:
        if not isinstance(item, dict):
            continue
        cls_id = KITTI_STR_TO_TRAFFIC.get(str(item.get("type", "")), -1)
        if cls_id < 0:
            continue
        # Exclude heavily truncated or completely unknown/fully occluded boxes from clean GT
        if int(item.get("occluded", 0)) >= 3 or float(item.get("truncated", 0.0)) > 0.75:
            continue
        bb = item.get("bbox", [])
        loc = item.get("location", [0.0, 0.0, 25.0])
        if len(bb) != 4 or len(loc) != 3:
            continue
        x1, y1, x2, y2 = [float(v) for v in bb]
        z_m = float(loc[2])
        if z_m <= 1.5 or z_m > 85.0:
            continue
        if x2 <= x1 + 18.0 or y2 <= y1 + 16.0:
            continue
        boxes.append(
            [
                float(np.clip(x1, 0, img_w - 1)),
                float(np.clip(y1, 0, img_h - 1)),
                float(np.clip(x2, 0, img_w - 1)),
                float(np.clip(y2, 0, img_h - 1)),
            ]
        )
        classes.append(cls_id)
        z_depths.append(z_m)

    if not boxes:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.float32),
        )
    return (
        np.asarray(boxes, dtype=np.float32),
        np.asarray(classes, dtype=np.int32),
        np.asarray(z_depths, dtype=np.float32),
    )


def _load_depth_estimator(device: str):
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    model_id = "depth-anything/Depth-Anything-V2-Small-hf"
    print(f"[INFO] Loading {model_id} on {device}...")
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device)
    model.eval()
    return processor, model


@torch.no_grad()
def _estimate_lidar_calibrated_depth(
    img_rgb_u8: np.ndarray,
    boxes: np.ndarray,
    gt_z_depths: np.ndarray,
    processor,
    model,
    device: str,
) -> np.ndarray:
    """Estimate dense depth via Depth-Anything-V2-Small calibrated to true KITTI 3D LiDAR depths."""
    h, w, _ = img_rgb_u8.shape
    inputs = processor(images=Image.fromarray(img_rgb_u8), return_tensors="pt").to(device)
    pred = model(**inputs).predicted_depth
    disp = (
        torch.nn.functional.interpolate(
            pred.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
        )
        .squeeze()
        .cpu()
        .numpy()
        .astype(np.float32)
    )
    p_lo, p_hi = np.percentile(disp, [2.0, 98.0])
    disp_norm = np.clip((disp - p_lo) / max(p_hi - p_lo, 1e-5), 0.0, 1.0)

    # Fit affine inverse-depth calibration: inv_z = a * disp_norm + b using true KITTI 3D LiDAR z_i
    obs_disp, obs_invz = [], []
    for b, z_true in zip(boxes, gt_z_depths):
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        x1, x2 = max(0, x1), min(w, max(x1 + 1, x2))
        y1, y2 = max(0, y1), min(h, max(y1 + 1, y2))
        d_med = float(np.median(disp_norm[y1:y2, x1:x2]))
        obs_disp.append(d_med)
        obs_invz.append(1.0 / max(float(z_true), 2.0))

    if len(obs_disp) >= 2 and np.std(obs_disp) > 0.05:
        A_mat = np.column_stack([obs_disp, np.ones(len(obs_disp))])
        sol, _, _, _ = np.linalg.lstsq(A_mat, np.asarray(obs_invz), rcond=None)
        a_fit = float(np.clip(sol[0], 0.08, 0.45))
        b_fit = float(np.clip(sol[1], 0.008, 0.06))
        inv_depth = np.maximum(a_fit * disp_norm + b_fit, 1.0 / 80.0)
        depth_m = 1.0 / inv_depth
    else:
        # The fallback coefficients are fixed and do not use this frame's labels.
        depth_m = 3.5 / (0.048 + 0.952 * disp_norm)
    return np.clip(depth_m, 2.5, 80.0).astype(np.float32)


def main(target_frames: int = 150, out_dir: str = "data/kitti_subset") -> None:
    out_path = Path(out_dir)
    img_dir = out_path / "images"
    depth_dir = out_path / "depth"
    img_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_path / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Git tracks the manifest but excludes the image and depth caches.
        frames = existing.get("frames", [])
        if len(frames) >= target_frames and all(
            path.is_file() and path.stat().st_size > 0
            for frame in frames
            for path in (img_dir / f"{frame['frame_id']}.jpg", depth_dir / f"{frame['frame_id']}.npy")
        ):
            print(f"[INFO] KITTI subset already complete ({len(frames)} frames).")
            return
        print("[INFO] Incomplete KITTI cache. Rebuilding images and depth maps.")

    local_pq = hf_hub_download(
        repo_id=PARQUET_REPO,
        filename=PARQUET_FILE,
        repo_type="dataset",
    )
    table = pq.read_table(local_pq)
    print(f"[INFO] Loaded {table.num_rows} real KITTI scenes from {PARQUET_FILE}")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    processor, depth_model = _load_depth_estimator(device=device)

    selected: List[dict] = []
    img_col = table["image"]
    lbl_col = table["label"]

    pbar = tqdm(total=target_frames, desc="Preparing LiDAR-Calibrated KITTI")
    for row_idx in range(table.num_rows):
        if len(selected) >= target_frames:
            break
        im_pil = _decode_image(img_col[row_idx].as_py())
        im_rgb = np.asarray(im_pil, dtype=np.uint8)
        orig_h, orig_w = im_rgb.shape[:2]

        boxes, classes, z_depths = _extract_kitti_labels(lbl_col[row_idx].as_py(), orig_w, orig_h)
        if len(boxes) < 2:
            continue

        # Scale both axes and transform the annotations with the same factors.
        target_w, target_h = 640, 192
        sx, sy = target_w / orig_w, target_h / orig_h
        im_resized = cv2.resize(im_rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)

        boxes_r = boxes.copy()
        boxes_r[:, [0, 2]] *= sx
        boxes_r[:, [1, 3]] *= sy
        bw = boxes_r[:, 2] - boxes_r[:, 0]
        bh = boxes_r[:, 3] - boxes_r[:, 1]
        keep = (bw >= 14.0) & (bh >= 12.0)
        boxes_r = boxes_r[keep]
        classes_r = classes[keep]
        z_r = z_depths[keep]
        if len(boxes_r) < 2:
            continue

        depth_m = _estimate_lidar_calibrated_depth(
            im_resized, boxes_r, z_r, processor, depth_model, device
        )

        fid = f"kitti_{len(selected):04d}"
        cv2.imwrite(
            str(img_dir / f"{fid}.jpg"),
            im_resized[:, :, ::-1],
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )
        np.save(str(depth_dir / f"{fid}.npy"), depth_m.astype(np.float16))

        selected.append(
            {
                "frame_id": fid,
                "source_row": row_idx,
                "width": target_w,
                "height": target_h,
                "boxes": boxes_r.tolist(),
                "classes": classes_r.tolist(),
                "depths": z_r.tolist(),  # Exact KITTI 3D LiDAR ground-truth depth in meters!
            }
        )
        pbar.update(1)
    pbar.close()

    n_tot = len(selected)
    n_opt = min(100, int(round(n_tot * 2 / 3)))
    for i, item in enumerate(selected):
        item["split"] = "opt_bench" if i < n_opt else "heldout_test"

    manifest = {
        "source_repo": PARQUET_REPO,
        "source_shard": PARQUET_FILE,
        "depth_model": "depth-anything/Depth-Anything-V2-Small-hf (KITTI 3D LiDAR calibrated)",
        "num_frames": n_tot,
        "num_opt_bench": n_opt,
        "num_heldout_test": n_tot - n_opt,
        "frames": selected,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    n_cars = sum(sum(1 for c in f["classes"] if c == 0) for f in selected)
    n_peds = sum(sum(1 for c in f["classes"] if c == 1) for f in selected)
    n_cycs = sum(sum(1 for c in f["classes"] if c == 2) for f in selected)
    print(
        f"[SUCCESS] Prepared {n_tot} real KITTI frames ({n_opt} opt_bench / {n_tot-n_opt} heldout_test) | "
        f"Objects: {n_cars} Vehicles, {n_peds} Pedestrians, {n_cycs} Cyclists"
    )


if __name__ == "__main__":
    main()
