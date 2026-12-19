"""Reproduce the CPU simulator labels for paper Fig. 2 without detector inference.

Run python check_gallery.py /path/to/original-project > gallery_values.json
Requires numpy, scipy, opencv-python and pyyaml plus the original PA-SAMIS
repository and KITTI subset. Sources are the gallery section of
scripts/generate_figures_and_tables.py and the frame loader in
pa_samis/simulation/dataset_loader.py. No files in the project are changed.
"""
import json
from pathlib import Path
import sys
import cv2
import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(root):
    sys.path.insert(0, str(root))
    from pa_samis.priors.naturalistic_prior import NaturalisticPrior
    from pa_samis.simulation.physical_degradation import (
        PhysicalScenarioSimulator, SceneFrame, compute_safety_weights,
    )
    raw = root / "results" / "raw"
    data = root / "data" / "kitti_subset"
    frame = read(raw / "exp1_moea.json")["ensemble_frame_ids"][0]
    assert frame == "kitti_0088"
    # Same conversion as load_kitti_subset, but no torch or detector imports.
    entry = next(s for s in read(data / "manifest.json")["frames"] if s["frame_id"] == frame)
    img_path = data / "images" / (frame + ".jpg")
    bgr = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    depth = np.load(data / "depth" / (frame + ".npy")).astype(np.float32)
    h, w = rgb.shape[:2]
    if depth.shape != (h, w):
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
    boxes = np.asarray(entry["boxes"], dtype=np.float32).reshape(-1, 4)
    classes = np.asarray(entry["classes"], dtype=np.int32).reshape(-1)
    depths = np.asarray(entry["depths"], dtype=np.float32).reshape(-1)
    weights, primary_idx = compute_safety_weights(boxes, depths, classes, w, h)
    scene = SceneFrame(frame, rgb, depth, boxes, classes, depths, weights, primary_idx)
    prior = NaturalisticPrior.from_yaml(str(root / "configs" / "simulator_16d.yaml"))
    simulator = PhysicalScenarioSimulator(deterministic_seed=2026)
    exp3 = read(raw / "exp3_cross_arch.json")
    result = {
        "frame_id": frame, "cpu_seed": 2026,
        "depth_m": {"min": float(depth.min()), "max": float(depth.max()),
                    "cmap": "turbo", "vmin": 3, "vmax": 65},
    }
    for panel, arch, offset in [
        ("c", "YOLO11m (CNN)", 11), ("d", "RT-DETR-L (Transformer)", 19)
    ]:
        y = np.asarray(exp3[arch]["best_critical_y"])
        p = prior.x_to_dict(prior.y_to_x(y))
        _, aux = simulator.render(scene, p, noise_seed_offset=offset)
        result[panel] = {
            "architecture": arch, "noise_seed_offset": offset,
            "fog_beta": float(p["fog_beta"]), "glare_intensity": float(p["glare_intensity"]),
            "realized_occ": float(aux["realized_occ"]),
            "visibility_score": float(aux["visibility_score"]),
        }
    return result


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()), indent=2))
