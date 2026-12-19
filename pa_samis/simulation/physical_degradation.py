"""Depth-conditioned image perturbations for the 16-variable scenario model.

The CPU renderer generates training and replay images. The GPU renderer evaluates
scenarios in batches for search and probability estimation. Both apply foreground
occlusion, scattering, rain, exposure, glare, blur and sensor noise. Rain fields,
mask discretization and visibility filtering differ between the two renderers.
Vehicle speed and lead deceleration enter the braking score, outside the renderer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class SceneFrame:
    """Single real driving frame with dense depth map and annotated ground-truth objects."""

    frame_id: str
    image_rgb: np.ndarray        # H x W x 3, float32 in [0, 1]
    depth_meters: np.ndarray     # H x W, KITTI cache clipped to [2.5, 80.0] m
    gt_boxes: np.ndarray         # N x 4, [x1, y1, x2, y2] in pixels
    gt_classes: np.ndarray       # N, int: 0=Car/Vehicle, 1=Pedestrian, 2=Cyclist
    gt_depths: np.ndarray        # N, KITTI object z coordinates in meters
    gt_weights: np.ndarray       # N, float32 safety-corridor importance weights (sum=1)
    primary_target_idx: int      # Index of highest-risk ego-corridor target


def compute_safety_weights(
    boxes: np.ndarray,
    depths: np.ndarray,
    classes: np.ndarray,
    img_w: int,
    img_h: int,
) -> Tuple[np.ndarray, int]:
    """Compute ego-corridor safety importance weight for each ground-truth traffic object.

    Closer objects near the horizontal ego lane corridor (u ~ 0.5) and vulnerable road
    users (pedestrians/cyclists) receive higher risk weight.
    """
    n = len(boxes)
    if n == 0:
        return np.zeros((0,), dtype=np.float32), -1

    cx = 0.5 * (boxes[:, 0] + boxes[:, 2]) / max(img_w, 1)
    lateral_factor = np.exp(-0.5 * ((cx - 0.5) / 0.24) ** 2)
    depth_clamped = np.clip(depths, 3.0, 80.0)
    dist_factor = 1.0 / (depth_clamped / 10.0)
    # VRU (pedestrian/cyclist) receives 1.35x safety multiplier
    vru_factor = np.where(classes >= 1, 1.35, 1.0)
    raw = lateral_factor * dist_factor * vru_factor
    raw = np.maximum(raw, 1e-4)
    weights = (raw / np.sum(raw)).astype(np.float32)
    primary_idx = int(np.argmax(weights))
    return weights, primary_idx


def _make_motion_blur_kernel(length: float, angle_deg: float = 0.0) -> Optional[np.ndarray]:
    k = int(round(length))
    if k < 3:
        return None
    if k % 2 == 0:
        k += 1
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    if abs(angle_deg) > 1e-3:
        rot = cv2.getRotationMatrix2D((k / 2.0, k / 2.0), angle_deg, 1.0)
        kernel = cv2.warpAffine(kernel, rot, (k, k))
    s = float(np.sum(kernel))
    if s <= 1e-6:
        return None
    return kernel / s


def compute_sotif_visibility(clean_rgb: np.ndarray, degraded_rgb: np.ndarray) -> float:
    """Compute the study's visibility proxy from SSIM and Sobel retention.

    This image similarity score and the feasibility thresholds are modeling
    choices. They have not been calibrated to human judgments.
    """
    c_gray = cv2.cvtColor(clean_rgb.astype(np.float32), cv2.COLOR_RGB2GRAY)
    d_gray = cv2.cvtColor(degraded_rgb.astype(np.float32), cv2.COLOR_RGB2GRAY)

    # Downsample slightly for fast, consistent structural SSIM (~0.4 ms)
    h, w = c_gray.shape
    scale_w = min(w, 320)
    scale_h = max(1, int(round(h * scale_w / w)))
    c_s = cv2.resize(c_gray, (scale_w, scale_h), interpolation=cv2.INTER_AREA)
    d_s = cv2.resize(d_gray, (scale_w, scale_h), interpolation=cv2.INTER_AREA)

    c1, c2 = 0.01**2, 0.03**2
    mu_x = cv2.GaussianBlur(c_s, (7, 7), 1.5)
    mu_y = cv2.GaussianBlur(d_s, (7, 7), 1.5)
    sigma_x2 = np.maximum(cv2.GaussianBlur(c_s * c_s, (7, 7), 1.5) - mu_x * mu_x, 0.0)
    sigma_y2 = np.maximum(cv2.GaussianBlur(d_s * d_s, (7, 7), 1.5) - mu_y * mu_y, 0.0)
    sigma_xy = cv2.GaussianBlur(c_s * d_s, (7, 7), 1.5) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x2 + sigma_y2 + c2)
    )
    ssim_val = float(np.clip(np.mean(ssim_map), 0.0, 1.0))

    # Gradient / structural edge retention
    gx_c = cv2.Sobel(c_s, cv2.CV_32F, 1, 0, ksize=3)
    gy_c = cv2.Sobel(c_s, cv2.CV_32F, 0, 1, ksize=3)
    gx_d = cv2.Sobel(d_s, cv2.CV_32F, 1, 0, ksize=3)
    gy_d = cv2.Sobel(d_s, cv2.CV_32F, 0, 1, ksize=3)
    mag_c = np.sqrt(gx_c * gx_c + gy_c * gy_c)
    mag_d = np.sqrt(gx_d * gx_d + gy_d * gy_d)
    edge_corr = float(
        np.clip(
            (np.sum(mag_c * mag_d) + 1e-4)
            / (np.sqrt(np.sum(mag_c * mag_c) * np.sum(mag_d * mag_d)) + 1e-4),
            0.0,
            1.0,
        )
    )
    edge_ratio = float(np.clip(np.mean(mag_d) / (np.mean(mag_c) + 1e-4), 0.0, 1.0))
    edge_ret = 0.5 * edge_corr + 0.5 * min(edge_ratio, 1.0)
    return float(np.clip(0.60 * ssim_val + 0.40 * edge_ret, 0.0, 1.0))


class PhysicalScenarioSimulator:
    """16D physics-grounded autonomous driving sensor-weather-occlusion renderer."""

    def __init__(self, deterministic_seed: int = 2026) -> None:
        self.base_seed = int(deterministic_seed)
        self._grid_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}

    def _get_norm_grid(self, h: int, w: int) -> Tuple[np.ndarray, np.ndarray]:
        key = (h, w)
        if key not in self._grid_cache:
            uu = np.linspace(0.0, 1.0, w, dtype=np.float32)
            vv = np.linspace(0.0, 1.0, h, dtype=np.float32)
            u_grid, v_grid = np.meshgrid(uu, vv)
            self._grid_cache[key] = (u_grid, v_grid)
        return self._grid_cache[key]

    def _apply_depth_ordered_occlusion(
        self,
        img: np.ndarray,
        scene: SceneFrame,
        occ_u_offset: float,
        occ_v_offset: float,
        occ_coverage: float,
    ) -> Tuple[np.ndarray, float]:
        """Render a physically depth-ordered foreground obstacle (Z-buffer clipped).

        Places a realistic vertical/vehicle-like dark-textured roadside/foreground
        occluder at depth slightly closer than the primary critical target, clipped
        against any scene pixels already closer than the occluder.
        """
        if occ_coverage <= 0.02 or scene.primary_target_idx < 0:
            return img, 0.0

        h, w, _ = img.shape
        box = scene.gt_boxes[scene.primary_target_idx]
        x1, y1, x2, y2 = box
        bw = max(x2 - x1, 8.0)
        bh = max(y2 - y1, 8.0)
        target_depth = float(scene.gt_depths[scene.primary_target_idx])
        occ_depth = max(1.5, target_depth * 0.78)

        # Size the foreground occluder to match requested coverage ratio smoothly
        scale = np.sqrt(np.clip(occ_coverage, 0.0, 0.55))
        ow = max(6.0, bw * scale * 1.15)
        oh = max(8.0, bh * scale * 1.25)

        cx = 0.5 * (x1 + x2) + occ_u_offset * bw * 1.6
        cy = 0.5 * (y1 + y2) + occ_v_offset * bh * 1.4

        ox1 = int(np.clip(round(cx - 0.5 * ow), 0, w - 1))
        ox2 = int(np.clip(round(cx + 0.5 * ow), ox1 + 1, w))
        oy1 = int(np.clip(round(cy - 0.5 * oh), 0, h - 1))
        oy2 = int(np.clip(round(cy + 0.5 * oh), oy1 + 1, h))

        # Z-buffer visibility mask: occluder only hides pixels behind occ_depth
        patch_depth = scene.depth_meters[oy1:oy2, ox1:ox2]
        z_mask = (patch_depth >= occ_depth).astype(np.float32)
        if np.sum(z_mask) < 4:
            return img, 0.0

        # Smooth antialiased edge + natural vertical metallic/shadow shading
        ph, pw = z_mask.shape
        yy = np.linspace(0.0, 1.0, ph, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, pw, dtype=np.float32)[None, :]
        # Realistic shadowed urban occluder (adjacent truck/pillar/van silhouette)
        base_tone = 0.14 + 0.12 * (1.0 - yy) + 0.05 * np.sin(np.pi * xx)
        tex = np.stack([base_tone * 0.95, base_tone * 0.98, base_tone * 1.05], axis=-1)
        # Soft feathering on boundary (2 px)
        alpha = cv2.GaussianBlur(z_mask, (5, 5), 1.0)[..., None] * 0.94

        out = img.copy()
        out[oy1:oy2, ox1:ox2] = (1.0 - alpha) * out[oy1:oy2, ox1:ox2] + alpha * tex

        # Compute realized fractional overlap with primary target bounding box
        ix1 = max(int(round(x1)), ox1)
        iy1 = max(int(round(y1)), oy1)
        ix2 = min(int(round(x2)), ox2)
        iy2 = min(int(round(y2)), oy2)
        if ix2 > ix1 and iy2 > iy1:
            sub_mask = z_mask[iy1 - oy1 : iy2 - oy1, ix1 - ox1 : ix2 - ox1]
            realized_occ = float(np.sum(sub_mask) / max(bw * bh, 1.0))
        else:
            realized_occ = 0.0
        return out, float(np.clip(realized_occ, 0.0, 1.0))

    @staticmethod
    def _draw_raindrops(h: int, w: int, rain_density: float, rng: np.random.Generator):
        if rain_density <= 0.03:
            return None
        n_drops = int(40 + 480 * (rain_density ** 1.35))
        xs = rng.integers(0, w, size=n_drops)
        ys = rng.integers(0, h, size=n_drops)
        intens = rng.uniform(0.35, 0.85, size=n_drops)
        return xs, ys, intens

    def _apply_rain_streaks(
        self,
        img: np.ndarray,
        depth_m: np.ndarray,
        rain_density: float,
        rain_angle: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Apply slanted rain streaks and a depth-dependent veil."""
        h, w, _ = img.shape
        drops = self._draw_raindrops(h, w, rain_density, rng)
        if drops is None:
            return img
        canvas = np.zeros((h, w), dtype=np.float32)
        streak_len = 8.0 + 16.0 * rain_density
        rad = np.deg2rad(rain_angle)
        dx = int(round(np.sin(rad) * streak_len))
        dy = int(round(np.cos(rad) * streak_len))

        xs, ys, intens = drops
        for x0, y0, val in zip(xs, ys, intens):
            cv2.line(canvas, (int(x0), int(y0)), (int(x0 + dx), int(y0 + dy)), float(val), 1, cv2.LINE_AA)
        streaks = cv2.GaussianBlur(canvas, (3, 3), 0.7)
        depth_veil = np.clip(1.0 - np.exp(-0.015 * rain_density * depth_m), 0.0, 0.38)
        rain_layer = np.clip(streaks * (0.55 + 0.55 * rain_density) + 0.28 * depth_veil, 0.0, 0.80)[..., None]
        rain_color = np.array([0.82, 0.85, 0.90], dtype=np.float32)[None, None, :]
        return np.clip(img * (1.0 - 0.45 * rain_layer) + rain_layer * rain_color * 0.78, 0.0, 1.0)

    def _apply_glare_psf(
        self,
        img: np.ndarray,
        glare_u: float,
        glare_v: float,
        glare_intensity: float,
    ) -> np.ndarray:
        if glare_intensity <= 0.02:
            return img
        h, w, _ = img.shape
        # Smooth optical PSF computed at quarter resolution and upsampled linearly (~0.3 ms)
        sh, sw = max(24, h // 4), max(40, w // 4)
        u_grid, v_grid = self._get_norm_grid(sh, sw)
        du = (u_grid - glare_u) * (w / max(h, 1))
        dv = v_grid - glare_v
        r2 = du * du + dv * dv
        core = np.exp(-r2 / (2.0 * (0.065 ** 2)))
        halo = np.exp(-r2 / (2.0 * (0.28 ** 2)))
        theta = np.arctan2(dv, du + 1e-6)
        rays = (0.5 + 0.5 * np.cos(6.0 * theta)) ** 4 * np.exp(-r2 / (2.0 * (0.20 ** 2)))
        psf_s = (glare_intensity * (0.85 * core + 0.42 * halo + 0.22 * rays)).astype(np.float32)
        psf = cv2.resize(psf_s, (w, h), interpolation=cv2.INTER_LINEAR)
        tint = np.array([1.00, 0.95, 0.86], dtype=np.float32)[None, None, :]
        return np.clip(img + psf[..., None] * tint, 0.0, 1.0)

    def render(
        self,
        scene: SceneFrame,
        params: Dict[str, float],
        noise_seed_offset: int = 0,
        *,
        noise_reference_rain_density: Optional[float] = None,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Render a driving frame with the CPU model.

        In the archived protocol, each paired comparison reused standard-normal
        noise drawn after the reference image's raindrops. Supplying that image's
        rain density reproduces the same draw independently of execution order.
        The default uses this image's rain density.

        Returns:
            degraded_rgb: H x W x 3 float32 in [0, 1]
            aux_info: realized_occ, visibility_score, effective_visibility_m
        """
        rng = np.random.default_rng(self.base_seed + noise_seed_offset)
        img = scene.image_rgb.copy()

        # 1. Depth-ordered geometric foreground occlusion (applied before atmospheric scattering)
        img, realized_occ = self._apply_depth_ordered_occlusion(
            img=img,
            scene=scene,
            occ_u_offset=params["occ_u_offset"],
            occ_v_offset=params["occ_v_offset"],
            occ_coverage=params["occ_coverage"],
        )

        # 2. Koschmieder atmospheric scattering law (depth-conditioned fog/haze)
        beta = max(0.0, float(params["fog_beta"]))
        airlight = float(params["fog_airlight"])
        if beta > 1e-4:
            trans = np.exp(-beta * scene.depth_meters).astype(np.float32)[..., None]
            img = img * trans + airlight * (1.0 - trans)

        # 3. Wind-driven rain streaks + depth rain veil
        img = self._apply_rain_streaks(
            img=img,
            depth_m=scene.depth_meters,
            rain_density=float(params["rain_density"]),
            rain_angle=float(params["rain_angle"]),
            rng=rng,
        )

        # 4. Low-light exposure attenuation (256-entry LUT ~0.2 ms) + contrast compression
        gamma = float(params["illumination_gamma"])
        if abs(gamma - 1.0) > 1e-3:
            lut = np.power(np.linspace(0.0, 1.0, 256, dtype=np.float32), gamma)
            idx_u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
            img = lut[idx_u8]
        c_gain = float(params["contrast_shift"])
        if abs(c_gain - 1.0) > 1e-3:
            mean_val = float(np.mean(img))
            img = np.clip((img - mean_val) * c_gain + mean_val, 0.0, 1.0)

        # 5. Optical glare / lens flare PSF
        img = self._apply_glare_psf(
            img=img,
            glare_u=float(params["glare_u"]),
            glare_v=float(params["glare_v"]),
            glare_intensity=float(params["glare_intensity"]),
        )

        # 6. Fast directional camera ego-motion blur (separable 1D horizontal/slanted box blur ~0.8 ms)
        blur_len = float(params["blur_length"])
        if blur_len >= 2.5:
            kx = max(3, int(round(blur_len)) | 1)
            ky = max(1, int(round(blur_len * 0.18 * abs(np.sin(np.deg2rad(float(params["rain_angle"])))))) | 1)
            img = cv2.blur(img, (kx, ky))

        # 7. Signal-dependent Gaussian sensor noise
        sigma_n = float(params["sensor_noise_sigma"])
        if sigma_n > 1e-4:
            h, w, _ = img.shape
            if noise_reference_rain_density is not None:
                rng = np.random.default_rng(self.base_seed + noise_seed_offset)
                self._draw_raindrops(h, w, noise_reference_rain_density, rng)
            n_base = rng.standard_normal((h, w, 3), dtype=np.float32)
            noise_std = np.sqrt((sigma_n * 0.65) ** 2 + (sigma_n * 0.80) ** 2 * np.clip(img, 0.0, 1.0))
            img = np.clip(img + n_base * noise_std, 0.0, 1.0)

        vis_score = compute_sotif_visibility(scene.image_rgb, img)
        eff_vis_m = float(3.912 / max(beta, 1e-3))

        aux = {
            "realized_occ": realized_occ,
            "visibility_score": vis_score,
            "effective_visibility_m": min(eff_vis_m, 1000.0),
        }
        return img.astype(np.float32), aux

    def prepare_gpu_ensemble(self, scenes: List[SceneFrame], device: str = "cuda:0") -> dict:
        """Pre-cache clean RGB frames, metric depth maps, and Sobel/noise tensors on CUDA GPU."""
        import torch
        import torch.nn.functional as F

        dev = torch.device(device)
        imgs = torch.stack(
            [torch.from_numpy(s.image_rgb.transpose(2, 0, 1).copy()) for s in scenes], dim=0
        ).to(dev, dtype=torch.float32)  # (K, 3, H, W)
        depths = torch.stack(
            [torch.from_numpy(s.depth_meters.copy()).unsqueeze(0) for s in scenes], dim=0
        ).to(dev, dtype=torch.float32)  # (K, 1, H, W)

        k, _, h, w = imgs.shape
        gen = torch.Generator(device=dev).manual_seed(self.base_seed + 1337)
        noise_base = torch.randn((k, 3, h, w), generator=gen, device=dev, dtype=torch.float32)

        # Precompute the downsampled clean grayscale and Sobel magnitude for GPU visibility.
        c_gray = 0.299 * imgs[:, 0:1] + 0.587 * imgs[:, 1:2] + 0.114 * imgs[:, 2:3]
        sh, sw = 96, 320
        c_s = F.interpolate(c_gray, size=(sh, sw), mode="area")
        sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=dev, dtype=torch.float32).view(1, 1, 3, 3)
        sy = sx.transpose(2, 3)
        gx_c = F.conv2d(c_s, sx, padding=1)
        gy_c = F.conv2d(c_s, sy, padding=1)
        mag_c = torch.sqrt(gx_c * gx_c + gy_c * gy_c + 1e-8)

        # Precompute normalized grid for glare PSF on GPU
        uu = torch.linspace(0.0, 1.0, w, device=dev, dtype=torch.float32)
        vv = torch.linspace(0.0, 1.0, h, device=dev, dtype=torch.float32)
        v_grid, u_grid = torch.meshgrid(vv, uu, indexing="ij")

        return {
            "device": dev,
            "scenes": scenes,
            "imgs": imgs,
            "depths": depths,
            "noise_base": noise_base,
            "c_s": c_s,
            "mag_c": mag_c,
            "sobel_x": sx,
            "sobel_y": sy,
            "u_grid": u_grid,
            "v_grid": v_grid,
            "h": h,
            "w": w,
        }

    def render_ensemble_gpu(self, cache: dict, params: Dict[str, float]):
        """Vectorized CUDA rendering of all K scenes (~2.5 ms total for K=3 on RTX 4060)."""
        import torch
        import torch.nn.functional as F

        dev = cache["device"]
        scenes: List[SceneFrame] = cache["scenes"]
        img = cache["imgs"].clone()      # (K, 3, H, W)
        depths = cache["depths"]         # (K, 1, H, W)
        k, _, h, w = img.shape

        # 1. Depth-ordered Z-buffer geometric foreground occlusion (vectorized per scene on GPU)
        occ_cov = float(params["occ_coverage"])
        occ_u = float(params["occ_u_offset"])
        occ_v = float(params["occ_v_offset"])
        realized_occs: List[float] = []
        if occ_cov > 0.02:
            scale = float(np.sqrt(np.clip(occ_cov, 0.0, 0.60)))
            for s_i, sc in enumerate(scenes):
                if sc.primary_target_idx < 0:
                    realized_occs.append(0.0)
                    continue
                x1, y1, x2, y2 = sc.gt_boxes[sc.primary_target_idx]
                bw, bh = max(float(x2 - x1), 8.0), max(float(y2 - y1), 8.0)
                t_depth = float(sc.gt_depths[sc.primary_target_idx])
                occ_depth = max(1.5, t_depth * 0.78)
                ow, oh = max(6.0, bw * scale * 1.15), max(8.0, bh * scale * 1.25)
                cx = 0.5 * (x1 + x2) + occ_u * bw * 1.6
                cy = 0.5 * (y1 + y2) + occ_v * bh * 1.4
                ox1 = int(np.clip(round(cx - 0.5 * ow), 0, w - 1))
                ox2 = int(np.clip(round(cx + 0.5 * ow), ox1 + 1, w))
                oy1 = int(np.clip(round(cy - 0.5 * oh), 0, h - 1))
                oy2 = int(np.clip(round(cy + 0.5 * oh), oy1 + 1, h))

                z_mask = (depths[s_i, 0, oy1:oy2, ox1:ox2] >= occ_depth).float()
                if z_mask.sum().item() < 4:
                    realized_occs.append(0.0)
                    continue
                ph, pw = oy2 - oy1, ox2 - ox1
                yy = torch.linspace(0.0, 1.0, ph, device=dev).view(ph, 1)
                base_tone = 0.14 + 0.12 * (1.0 - yy)
                tex = torch.stack([base_tone * 0.95, base_tone * 0.98, base_tone * 1.05], dim=0).expand(3, ph, pw)
                alpha = (z_mask * 0.94).unsqueeze(0)
                img[s_i, :, oy1:oy2, ox1:ox2] = (1.0 - alpha) * img[s_i, :, oy1:oy2, ox1:ox2] + alpha * tex

                ix1, iy1 = max(int(round(x1)), ox1), max(int(round(y1)), oy1)
                ix2, iy2 = min(int(round(x2)), ox2), min(int(round(y2)), oy2)
                if ix2 > ix1 and iy2 > iy1:
                    sub = z_mask[iy1 - oy1 : iy2 - oy1, ix1 - ox1 : ix2 - ox1]
                    realized_occs.append(float(np.clip(sub.sum().item() / max(bw * bh, 1.0), 0.0, 1.0)))
                else:
                    realized_occs.append(0.0)
        else:
            realized_occs = [0.0] * k

        # 2. Koschmieder atmospheric scattering law (exact GPU exp)
        beta = max(0.0, float(params["fog_beta"]))
        airlight = float(params["fog_airlight"])
        if beta > 1e-4:
            trans = torch.exp(-beta * depths)
            img = img * trans + airlight * (1.0 - trans)

        # 3. Wind-driven precipitation rain streaks + depth rain veil (vectorized GPU)
        rain_d = float(params["rain_density"])
        if rain_d > 0.03:
            rain_ang = float(params["rain_angle"])
            # Periodic angled streak field + sparse dropout modulated by cached noise
            rad = float(np.deg2rad(rain_ang))
            coord = cache["u_grid"] * np.cos(rad) * 140.0 - cache["v_grid"] * np.sin(rad) * 140.0
            phase = cache["u_grid"] * np.sin(rad) * 18.0 + cache["v_grid"] * np.cos(rad) * 18.0
            stripes = torch.pow(0.5 + 0.5 * torch.sin(coord + 0.8 * torch.sin(phase)), 14.0)
            drop_gate = (cache["noise_base"][:, 0:1] > (1.35 - 1.15 * rain_d)).float()
            streaks = F.avg_pool2d(stripes.view(1, 1, h, w) * drop_gate, kernel_size=3, stride=1, padding=1)
            depth_veil = torch.clamp(1.0 - torch.exp(-0.015 * rain_d * depths), 0.0, 0.38)
            rain_layer = torch.clamp(streaks * (0.9 + 1.1 * rain_d) + 0.28 * depth_veil, 0.0, 0.80)
            rain_col = torch.tensor([0.82, 0.85, 0.90], device=dev).view(1, 3, 1, 1)
            img = torch.clamp(img * (1.0 - 0.45 * rain_layer) + rain_layer * rain_col * 0.78, 0.0, 1.0)

        # 4. Low-light gamma exposure + atmospheric contrast compression
        gamma = float(params["illumination_gamma"])
        if abs(gamma - 1.0) > 1e-3:
            img = torch.pow(torch.clamp(img, 1e-6, 1.0), gamma)
        c_gain = float(params["contrast_shift"])
        if abs(c_gain - 1.0) > 1e-3:
            mu_im = img.mean(dim=(1, 2, 3), keepdim=True)
            img = torch.clamp((img - mu_im) * c_gain + mu_im, 0.0, 1.0)

        # 5. Two-scale optical lens flare / glare PSF
        g_int = float(params["glare_intensity"])
        if g_int > 0.02:
            gu, gv = float(params["glare_u"]), float(params["glare_v"])
            du = (cache["u_grid"] - gu) * (w / max(h, 1))
            dv = cache["v_grid"] - gv
            r2 = du * du + dv * dv
            core = torch.exp(-r2 / (2.0 * (0.065 ** 2)))
            halo = torch.exp(-r2 / (2.0 * (0.28 ** 2)))
            theta = torch.atan2(dv, du + 1e-6)
            rays = torch.pow(0.5 + 0.5 * torch.cos(6.0 * theta), 4.0) * torch.exp(-r2 / (2.0 * (0.20 ** 2)))
            psf = (g_int * (0.85 * core + 0.42 * halo + 0.22 * rays)).view(1, 1, h, w)
            tint = torch.tensor([1.00, 0.95, 0.86], device=dev).view(1, 3, 1, 1)
            img = torch.clamp(img + psf * tint, 0.0, 1.0)

        # 6. Directional camera ego-motion blur (fast GPU 1D/anisotropic pooling)
        blur_len = float(params["blur_length"])
        if blur_len >= 2.5:
            kx = max(3, int(round(blur_len)) | 1)
            ky = max(1, int(round(blur_len * 0.18 * abs(np.sin(np.deg2rad(float(params["rain_angle"])))))) | 1)
            img = F.avg_pool2d(img, kernel_size=(ky, kx), stride=1, padding=(ky // 2, kx // 2))

        # 7. Signal-dependent Gaussian sensor noise
        sigma_n = float(params["sensor_noise_sigma"])
        if sigma_n > 1e-4:
            n_std = torch.sqrt((sigma_n * 0.65) ** 2 + (sigma_n * 0.80) ** 2 * torch.clamp(img, 0.0, 1.0))
            img = torch.clamp(img + cache["noise_base"] * n_std, 0.0, 1.0)

        # 8. Study-defined GPU visibility proxy based on SSIM and Sobel edge retention
        d_gray = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]
        d_s = F.interpolate(d_gray, size=(96, 320), mode="area")
        c_s = cache["c_s"]
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        mu_x = F.avg_pool2d(c_s, 7, stride=1, padding=3)
        mu_y = F.avg_pool2d(d_s, 7, stride=1, padding=3)
        s_x2 = torch.clamp(F.avg_pool2d(c_s * c_s, 7, stride=1, padding=3) - mu_x * mu_x, min=0.0)
        s_y2 = torch.clamp(F.avg_pool2d(d_s * d_s, 7, stride=1, padding=3) - mu_y * mu_y, min=0.0)
        s_xy = F.avg_pool2d(c_s * d_s, 7, stride=1, padding=3) - mu_x * mu_y
        ssim_per = (((2 * mu_x * mu_y + c1) * (2 * s_xy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (s_x2 + s_y2 + c2))).clamp(0.0, 1.0).mean(dim=(1, 2, 3))

        gx_d = F.conv2d(d_s, cache["sobel_x"], padding=1)
        gy_d = F.conv2d(d_s, cache["sobel_y"], padding=1)
        mag_d = torch.sqrt(gx_d * gx_d + gy_d * gy_d + 1e-8)
        mag_c = cache["mag_c"]
        num = (mag_c * mag_d).sum(dim=(1, 2, 3)) + 1e-4
        den = torch.sqrt((mag_c * mag_c).sum(dim=(1, 2, 3)) * (mag_d * mag_d).sum(dim=(1, 2, 3))) + 1e-4
        e_corr = (num / den).clamp(0.0, 1.0)
        e_rat = (mag_d.mean(dim=(1, 2, 3)) / (mag_c.mean(dim=(1, 2, 3)) + 1e-4)).clamp(0.0, 1.0)
        vis_per = (0.60 * ssim_per + 0.40 * (0.5 * e_corr + 0.5 * e_rat)).clamp(0.0, 1.0).detach().cpu().numpy()

        eff_vis_m = min(float(3.912 / max(beta, 1e-3)), 1000.0)
        aux_list = [
            {
                "realized_occ": realized_occs[i],
                "visibility_score": float(vis_per[i]),
                "effective_visibility_m": eff_vis_m,
            }
            for i in range(k)
        ]
        return img, aux_list
