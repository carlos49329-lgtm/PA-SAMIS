"""Unified Wrapper for Heterogeneous Autonomous Driving Object Detectors.

Supports three distinct detection paradigms on CUDA GPU:
  1. Single-stage anchor-free CNN: YOLO11m / YOLOv8m (via Ultralytics)
  2. End-to-end Vision Transformer: RT-DETR-L (via Ultralytics)
  3. Two-stage region-proposal CNN: Faster R-CNN ResNet50-FPN-v2 (via TorchVision)

Maps COCO labels onto unified KITTI traffic taxonomy:
  0: Vehicle (car, bus, truck)
  1: Pedestrian (person)
  2: Cyclist (bicycle, motorcycle)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch


# COCO class ID -> unified KITTI traffic class ID
COCO_TO_TRAFFIC: Dict[int, int] = {
    2: 0,   # car
    5: 0,   # bus
    7: 0,   # truck
    0: 1,   # person -> Pedestrian
    1: 2,   # bicycle -> Cyclist
    3: 2,   # motorcycle -> Cyclist
}

# TorchVision Faster R-CNN uses 1-indexed COCO category IDs
TV_COCO_TO_TRAFFIC: Dict[int, int] = {
    3: 0,   # car
    6: 0,   # bus
    8: 0,   # truck
    1: 1,   # person
    2: 2,   # bicycle
    4: 2,   # motorcycle
}


@dataclass
class DetectionOutput:
    boxes: np.ndarray    # M x 4 float32 [x1, y1, x2, y2]
    scores: np.ndarray   # M float32 confidence in [0, 1]
    classes: np.ndarray  # M int32 in {0, 1, 2}


class BaseDetector:
    name: str

    def predict(self, image_rgb: np.ndarray, conf_thresh: float = 0.20) -> DetectionOutput:
        raise NotImplementedError

    def predict_gpu_tensor(
        self, batch_rgb_cuda: torch.Tensor, conf_thresh: float = 0.20
    ) -> List[DetectionOutput]:
        """Direct zero-copy CUDA FP16 batch inference for YOLO detectors."""
        if not self.is_rtdetr and self.use_half:
            h, w = int(batch_rgb_cuda.shape[2]), int(batch_rgb_cuda.shape[3])
            results = self.model.predict(
                batch_rgb_cuda.half(),
                imgsz=(h, w),
                conf=conf_thresh,
                half=True,
                verbose=False,
                device=self.device,
            )
            return [self._parse_result(r) for r in results]
        imgs_np = [
            batch_rgb_cuda[i].detach().cpu().numpy().transpose(1, 2, 0)
            for i in range(batch_rgb_cuda.shape[0])
        ]
        return self.predict_batch(imgs_np, conf_thresh=conf_thresh)

    def predict_batch(
        self, images_rgb: List[np.ndarray], conf_thresh: float = 0.20
    ) -> List[DetectionOutput]:
        return [self.predict(im, conf_thresh=conf_thresh) for im in images_rgb]


class UltralyticsDetector(BaseDetector):
    """Wrapper for YOLO11m / YOLOv8m / RT-DETR-L via Ultralytics."""

    def __init__(
        self,
        model_name: str = "yolo11m.pt",
        device: Optional[str] = None,
        imgsz: int = 640,
        *, half: Optional[bool] = None,
    ) -> None:
        from ultralytics import RTDETR, YOLO

        self.name = model_name.replace(".pt", "")
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.imgsz = int(imgsz)
        if "rtdetr" in model_name.lower():
            self.model = RTDETR(model_name)
        else:
            self.model = YOLO(model_name)
        self.model.to(self.device)
        self.use_half = "cuda" in str(self.device) and half is not False
        self.is_rtdetr = "rtdetr" in model_name.lower()
        # Ultralytics caches its backend on the first predict call. Subsequent calls
        # use the same precision as warm-up, even if a caller changes the half flag.
        dummy = np.zeros((192, 640, 3), dtype=np.uint8)
        _ = self.model.predict(
            dummy, imgsz=self.imgsz, conf=0.25, half=self.use_half, verbose=False, device=self.device
        )

    def inference_backend(self) -> dict:
        """Verify the initialized PyTorch backend before publishing precision metadata."""
        backend = self.model.predictor.model
        weight_dtype = next(backend.model.parameters()).dtype
        expected_dtype = torch.float16 if self.use_half else torch.float32
        if bool(backend.fp16) != self.use_half or weight_dtype != expected_dtype:
            raise RuntimeError(
                f"Expected {expected_dtype} for {self.name}, found "
                f"backend.fp16={backend.fp16}, weight dtype={weight_dtype}"
            )
        return {"fp16": bool(backend.fp16), "weight_dtype": str(weight_dtype)}

    @staticmethod
    def _parse_result(res) -> DetectionOutput:
        if res.boxes is None or len(res.boxes) == 0:
            return DetectionOutput(
                boxes=np.zeros((0, 4), dtype=np.float32),
                scores=np.zeros((0,), dtype=np.float32),
                classes=np.zeros((0,), dtype=np.int32),
            )
        xyxy = res.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
        confs = res.boxes.conf.detach().cpu().numpy().astype(np.float32)
        clss = res.boxes.cls.detach().cpu().numpy().astype(np.int32)
        keep_boxes, keep_scores, keep_clss = [], [], []
        for b, s, c in zip(xyxy, confs, clss):
            mapped = COCO_TO_TRAFFIC.get(int(c), -1)
            if mapped >= 0:
                keep_boxes.append(b)
                keep_scores.append(s)
                keep_clss.append(mapped)
        if not keep_boxes:
            return DetectionOutput(
                boxes=np.zeros((0, 4), dtype=np.float32),
                scores=np.zeros((0,), dtype=np.float32),
                classes=np.zeros((0,), dtype=np.int32),
            )
        return DetectionOutput(
            boxes=np.asarray(keep_boxes, dtype=np.float32),
            scores=np.asarray(keep_scores, dtype=np.float32),
            classes=np.asarray(keep_clss, dtype=np.int32),
        )

    def predict(self, image_rgb: np.ndarray, conf_thresh: float = 0.20) -> DetectionOutput:
        # Ultralytics expects BGR uint8 numpy arrays
        img_u8 = np.clip(image_rgb * 255.0, 0, 255).astype(np.uint8)
        img_bgr = img_u8[:, :, ::-1].copy()
        res = self.model.predict(
            img_bgr,
            imgsz=self.imgsz,
            conf=conf_thresh,
            half=self.use_half,
            verbose=False,
            device=self.device,
        )[0]
        return self._parse_result(res)

    def predict_gpu_tensor(
        self, batch_rgb_cuda: torch.Tensor, conf_thresh: float = 0.20
    ) -> List[DetectionOutput]:
        """Direct zero-copy CUDA FP16 batch inference for YOLO detectors."""
        if not self.is_rtdetr and self.use_half:
            h, w = int(batch_rgb_cuda.shape[2]), int(batch_rgb_cuda.shape[3])
            results = self.model.predict(
                batch_rgb_cuda.half(),
                imgsz=(h, w),
                conf=conf_thresh,
                half=True,
                verbose=False,
                device=self.device,
            )
            return [self._parse_result(r) for r in results]
        imgs_np = [
            batch_rgb_cuda[i].detach().cpu().numpy().transpose(1, 2, 0)
            for i in range(batch_rgb_cuda.shape[0])
        ]
        return self.predict_batch(imgs_np, conf_thresh=conf_thresh)

    def predict_batch(
        self, images_rgb: List[np.ndarray], conf_thresh: float = 0.20
    ) -> List[DetectionOutput]:
        # Direct CUDA path for equally sized, stride-aligned RGB tensors.
        if (
            not self.is_rtdetr
            and self.use_half
            and len(images_rgb) > 0
            and all(im.shape == images_rgb[0].shape for im in images_rgb)
            and images_rgb[0].shape[0] % 32 == 0
            and images_rgb[0].shape[1] % 32 == 0
        ):
            h, w = images_rgb[0].shape[:2]
            arr = np.stack([im.transpose(2, 0, 1) for im in images_rgb], axis=0)
            tensor = torch.from_numpy(arr).to(self.device, dtype=torch.float16, non_blocking=True)
            results = self.model.predict(
                tensor,
                imgsz=(h, w),
                conf=conf_thresh,
                half=True,
                verbose=False,
                device=self.device,
            )
            return [self._parse_result(r) for r in results]

        imgs_bgr = [
            np.clip(im * 255.0, 0, 255).astype(np.uint8)[:, :, ::-1].copy()
            for im in images_rgb
        ]
        results = self.model.predict(
            imgs_bgr,
            imgsz=self.imgsz,
            conf=conf_thresh,
            half=self.use_half,
            verbose=False,
            device=self.device,
        )
        return [self._parse_result(r) for r in results]


class FasterRCNNDetector(BaseDetector):
    """Two-stage Faster R-CNN ResNet50-FPN-v2 detector via TorchVision."""

    def __init__(self, device: Optional[str] = None) -> None:
        from torchvision.models.detection import (
            FasterRCNN_ResNet50_FPN_V2_Weights,
            fasterrcnn_resnet50_fpn_v2,
        )

        self.name = "fasterrcnn_fpnv2"
        self.device = torch.device(
            device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        self.model = fasterrcnn_resnet50_fpn_v2(weights=weights).to(self.device)
        self.model.eval()
        # Warm-up
        with torch.no_grad():
            dummy = torch.zeros((3, 384, 640), dtype=torch.float32, device=self.device)
            _ = self.model([dummy])

    @torch.no_grad()
    def predict_gpu_tensor(
        self, batch_rgb_cuda: torch.Tensor, conf_thresh: float = 0.20
    ) -> List[DetectionOutput]:
        """Batched zero-copy CUDA AMP-FP16 inference for TorchVision Faster R-CNN."""
        imgs = [batch_rgb_cuda[i].to(self.device, dtype=torch.float32) for i in range(batch_rgb_cuda.shape[0])]
        with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
            outputs = self.model(imgs)
        parsed = []
        for out in outputs:
            boxes = out["boxes"].detach().cpu().numpy().astype(np.float32)
            scores = out["scores"].detach().cpu().numpy().astype(np.float32)
            labels = out["labels"].detach().cpu().numpy().astype(np.int32)
            kb, ks, kc = [], [], []
            for b, s, c in zip(boxes, scores, labels):
                if s < conf_thresh:
                    continue
                mapped = TV_COCO_TO_TRAFFIC.get(int(c), -1)
                if mapped >= 0:
                    kb.append(b)
                    ks.append(s)
                    kc.append(mapped)
            if not kb:
                parsed.append(
                    DetectionOutput(
                        boxes=np.zeros((0, 4), dtype=np.float32),
                        scores=np.zeros((0,), dtype=np.float32),
                        classes=np.zeros((0,), dtype=np.int32),
                    )
                )
            else:
                parsed.append(
                    DetectionOutput(
                        boxes=np.asarray(kb, dtype=np.float32),
                        scores=np.asarray(ks, dtype=np.float32),
                        classes=np.asarray(kc, dtype=np.int32),
                    )
                )
        return parsed

    @torch.no_grad()
    def predict(self, image_rgb: np.ndarray, conf_thresh: float = 0.20) -> DetectionOutput:
        tensor = torch.from_numpy(image_rgb.transpose(2, 0, 1).copy()).to(
            self.device, dtype=torch.float32
        )
        out = self.model([tensor])[0]
        boxes = out["boxes"].detach().cpu().numpy().astype(np.float32)
        scores = out["scores"].detach().cpu().numpy().astype(np.float32)
        labels = out["labels"].detach().cpu().numpy().astype(np.int32)

        keep_boxes, keep_scores, keep_clss = [], [], []
        for b, s, c in zip(boxes, scores, labels):
            if s < conf_thresh:
                continue
            mapped = TV_COCO_TO_TRAFFIC.get(int(c), -1)
            if mapped >= 0:
                keep_boxes.append(b)
                keep_scores.append(s)
                keep_clss.append(mapped)
        if not keep_boxes:
            return DetectionOutput(
                boxes=np.zeros((0, 4), dtype=np.float32),
                scores=np.zeros((0,), dtype=np.float32),
                classes=np.zeros((0,), dtype=np.int32),
            )
        return DetectionOutput(
            boxes=np.asarray(keep_boxes, dtype=np.float32),
            scores=np.asarray(keep_scores, dtype=np.float32),
            classes=np.asarray(keep_clss, dtype=np.int32),
        )


def build_detector(arch: str, weights_path: Optional[str] = None) -> BaseDetector:
    arch_low = arch.lower()
    if arch_low in ("yolo11m", "yolo11s", "yolov8m", "yolov8s"):
        return UltralyticsDetector(model_name=weights_path or f"{arch_low}.pt")
    if arch_low in ("rtdetr-l", "rtdetr_l", "rtdetr"):
        return UltralyticsDetector(model_name=weights_path or "rtdetr-l.pt")
    if arch_low in ("fasterrcnn", "fasterrcnn_fpnv2", "faster_rcnn"):
        return FasterRCNNDetector()
    raise ValueError(f"Unsupported detector architecture: {arch}")
