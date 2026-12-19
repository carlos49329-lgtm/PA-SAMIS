"""Re-evaluate Appendix B's FP32 and filtered-label controls with local weights.

Run from the repository root. The KITTI Parquet shard must be cached locally.
Only the supplementary counts are written. Main results are never overwritten.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from data.download_kitti_subset import KITTI_STR_TO_TRAFFIC, _decode_image
from pa_samis.perception.metrics import compute_iou_matrix
from scripts.refresh_patched_stage2 import refresh_exp6_clean35


def excluded_boxes(test_ids):
    source = json.loads(Path("data/kitti_subset/manifest.json").read_text(encoding="utf-8"))
    shard = hf_hub_download(repo_id=source["source_repo"], filename=source["source_shard"],
                            repo_type="dataset", local_files_only=True)
    table = pq.read_table(shard, columns=["image", "label"])
    omitted = {}
    for frame in source["frames"]:
        name = frame["frame_id"]
        if name not in test_ids:
            continue
        i = frame["source_row"]
        w, h = _decode_image(table["image"][i].as_py()).size
        raw = [row["bbox"] for row in table["label"][i].as_py()
               if row["type"] in KITTI_STR_TO_TRAFFIC]
        boxes = np.array(raw, dtype=np.float32)
        boxes[:, ::2] = boxes[:, ::2].clip(0, w-1) * (frame["width"]/w)
        boxes[:, 1::2] = boxes[:, 1::2].clip(0, h-1) * (frame["height"]/h)
        iou = compute_iou_matrix(np.array(frame["boxes"], dtype=np.float32), boxes)
        matched = iou > 0.999
        if not np.all(matched.sum(1) == 1) or np.any(matched.sum(0) > 1):
            raise ValueError(f"Ambiguous mapping to the original annotations in {name}")
        omitted[name] = boxes[~matched.any(axis=0)]
    if set(omitted) != set(test_ids):
        raise ValueError("Missing test images in manifest")
    return omitted


def ignore_overlaps(scene, det, excluded):
    """Preserve primary TP/FN assignments, ignoring only overlapping unmatched detections."""
    assigned = set()
    hits = set()
    iou = compute_iou_matrix(scene.gt_boxes, det.boxes)
    for j in np.argsort(-det.scores):
        target = int(np.argmax(iou[:, j]))
        if iou[target, j] >= 0.50 and target not in hits:
            hits.add(target)
            assigned.add(int(j))
    ignored = 0
    if len(excluded) and len(det.boxes):
        overlaps = compute_iou_matrix(excluded, det.boxes).max(axis=0)
        ignored = sum(int(j not in assigned and v >= 0.50) for j, v in enumerate(overlaps))
    return [len(hits), len(det.boxes)-len(hits)-ignored, len(scene.gt_boxes)-len(hits)]


def run():
    main = json.loads(Path("results/raw/exp6_hardening.json").read_text(encoding="utf-8"))
    ids = main["_protocol"]["test_frames"]
    dropped = excluded_boxes(ids)
    filtered = {}

    def record(key, condition, scene, det):
        rows = filtered.setdefault(key, {}).setdefault(condition, [])
        if ids[len(rows)] != scene.frame_id:
            raise ValueError("Frame order differs from the main protocol")
        rows.append(ignore_overlaps(scene, det, dropped[scene.frame_id]))

    original = refresh_exp6_clean35(on_prediction=record, localization_dtype="fp16")
    single = refresh_exp6_clean35(localization_dtype="fp32")
    for label, row in original.items():
        if row["frame_counts"] != main[label]["frame_counts"]:
            raise ValueError(f"{label} no longer reproduces the main FP16 run.")
        for item in (row, single[label]):
            if item["weights_sha256"] != main[label]["weights_sha256"]:
                raise ValueError(f"{label} checkpoint changed")
    return {
        "test_frames": ids,
        "excluded_traffic_boxes": sum(map(len, dropped.values())),
        "ignore_removed": filtered,
        "fp32": {v["key"]: v["frame_counts"] for v in single.values()},
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=Path("results/supplement/exp6_controls.json"))
    file = cli.parse_args().output
    if file.resolve() == Path("results/raw/exp6_hardening.json").resolve():
        cli.error("The main archive is reserved for the primary evaluation.")
    controls = run()
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(controls, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Saved {file}")
