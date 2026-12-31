"""Spectral archival document restoration: shading flatten, Beer-Lambert OD unmixing, periodic & glyph repair."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from .config import ensure_parent


def _load_rgb_f32(path: str) -> tuple[np.ndarray, tuple[float, float] | None]:
    with Image.open(path) as im:
        dpi = im.info.get("dpi")
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return arr, dpi


def _save_rgb_f32(arr: np.ndarray, path: str, dpi: tuple[float, float] | None = None) -> str:
    out = ensure_parent(path)
    u8 = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    im = Image.fromarray(u8, mode="RGB")
    save_kw: dict[str, Any] = {}
    if dpi:
        save_kw["dpi"] = dpi
    if out.suffix.lower() in (".jpg", ".jpeg"):
        save_kw["quality"] = 98
        save_kw["subsampling"] = 0
    im.save(out, **save_kw)
    return str(out)


def shading_flatten(
    image_path: str,
    output_path: str,
    method: str = "morph_bg",
    bg_sigma: float = 45.0,
    crease_sigma: float = 12.0,
    target_paper_rgb: list[int] | None = None,
    strength: float = 0.9,
    preserve_mask_path: str | None = None,
) -> dict[str, Any]:
    """Remove 3D crease shading, uneven lighting, and paper yellowing via reflectance-shading separation."""
    rgb, dpi = _load_rgb_f32(image_path)
    target = np.array(target_paper_rgb or [250, 244, 234], dtype=np.float32) / 255.0

    if method == "morph_bg":
        k = max(5, int(round(crease_sigma)))
        if k % 2 == 0:
            k += 1
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        dilated = cv2.dilate(rgb, se)
        illum_coarse = np.stack(
            [gaussian_filter(dilated[:, :, c], sigma=bg_sigma) for c in range(3)], axis=2
        )
        illum_mid = np.stack(
            [gaussian_filter(dilated[:, :, c], sigma=max(2.0, crease_sigma * 0.6)) for c in range(3)],
            axis=2,
        )
        lum_mid = 0.299 * illum_mid[:, :, 0] + 0.587 * illum_mid[:, :, 1] + 0.114 * illum_mid[:, :, 2]
        lum_coarse = (
            0.299 * illum_coarse[:, :, 0]
            + 0.587 * illum_coarse[:, :, 1]
            + 0.114 * illum_coarse[:, :, 2]
        )
        crease_ratio = np.clip(lum_mid / np.maximum(lum_coarse, 0.05), 0.55, 1.35)[:, :, None]
        illum = np.clip(illum_coarse * crease_ratio, 0.12, 1.0)
    elif method == "retinex":
        illum = np.zeros_like(rgb)
        for s in (bg_sigma * 0.3, bg_sigma, bg_sigma * 2.5):
            illum += np.stack([gaussian_filter(rgb[:, :, c], sigma=s) for c in range(3)], axis=2) / 3.0
        illum = np.clip(illum, 0.15, 1.0)
    else:
        illum = np.stack([gaussian_filter(rgb[:, :, c], sigma=bg_sigma) for c in range(3)], axis=2)
        illum = np.clip(illum, 0.15, 1.0)

    flattened = np.clip((rgb / illum) * target[None, None, :], 0.0, 1.0)
    out_rgb = rgb * (1.0 - strength) + flattened * strength

    if preserve_mask_path:
        with Image.open(preserve_mask_path) as m_im:
            mask = np.asarray(m_im.convert("L"), dtype=np.float32) / 255.0
        if mask.shape != rgb.shape[:2]:
            mask = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        out_rgb = out_rgb * (1.0 - mask[:, :, None]) + rgb * mask[:, :, None]

    saved = _save_rgb_f32(out_rgb, output_path, dpi)
    return {
        "output_path": saved,
        "method": method,
        "bg_sigma": bg_sigma,
        "crease_sigma": crease_sigma,
        "target_paper_rgb": target_paper_rgb or [250, 244, 234],
        "strength": strength,
    }


def ink_unmix_od(
    image_path: str,
    output_dir: str,
    paper_rgb: list[float],
    ink_samples_rgb: dict[str, list[float]],
) -> dict[str, Any]:
    """Beer-Lambert Optical Density color unmixing via Non-Negative Least Squares.

    Separates overlapping inks (background pattern, stamps, typography, handwriting)
    into independent optical density channels and reconstructed RGB layers.
    """
    rgb, dpi = _load_rgb_f32(image_path)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    paper = np.clip(np.array(paper_rgb, dtype=np.float32) / 255.0, 0.05, 1.0)
    od = -np.log(np.clip(rgb / paper[None, None, :], 1e-4, 1.5))
    od = np.maximum(od, 0.0)

    names = list(ink_samples_rgb.keys())
    basis = []
    for name in names:
        sample = np.clip(np.array(ink_samples_rgb[name], dtype=np.float32) / 255.0, 1e-4, 0.999)
        vec = np.maximum(-np.log(np.clip(sample / paper, 1e-4, 1.0)), 1e-5)
        vec = vec / (np.linalg.norm(vec) + 1e-8)
        basis.append(vec)
    M = np.stack(basis, axis=1)

    h, w, _ = rgb.shape
    od_flat = od.reshape(-1, 3)

    if len(names) <= 3:
        pinv = np.linalg.pinv(M)
        C = np.maximum(od_flat @ pinv.T, 0.0)
    else:
        MtM = M.T @ M
        MtY = od_flat @ M
        L = float(np.linalg.norm(MtM, 2)) + 1e-6
        C = np.zeros((od_flat.shape[0], len(names)), dtype=np.float32)
        for _ in range(40):
            grad = C @ MtM - MtY
            C = np.maximum(C - grad / L, 0.0)

    C = C.reshape(h, w, len(names))
    saved_layers: dict[str, dict[str, Any]] = {}
    for i, name in enumerate(names):
        density = C[:, :, i]
        layer_od = density[:, :, None] * M[:, i][None, None, :]
        layer_rgb = np.clip(paper[None, None, :] * np.exp(-layer_od), 0.0, 1.0)
        layer_path = out_root / f"layer_{name}.png"
        _save_rgb_f32(layer_rgb, str(layer_path), dpi)

        dens_u8 = np.clip(density / max(float(np.percentile(density, 99.5)), 0.1) * 255.0, 0, 255).astype(np.uint8)
        dens_path = out_root / f"density_{name}.png"
        Image.fromarray(dens_u8, mode="L").save(dens_path)

        saved_layers[name] = {
            "rgb_layer": str(layer_path),
            "density_map": str(dens_path),
            "mean_density": round(float(density.mean()), 4),
            "p99_density": round(float(np.percentile(density, 99)), 4),
        }

    return {
        "output_dir": str(out_root),
        "paper_rgb": paper_rgb,
        "layers": saved_layers,
    }


def periodic_pattern_reconstruct(
    image_path: str,
    damage_mask_path: str,
    clean_tile_roi: list[int],
    output_path: str,
    period_x: float,
    period_y: float,
    feather_px: int = 7,
    blend_mode: str = "feather",
) -> dict[str, Any]:
    """Reconstruct damaged periodic archival patterns strictly inside damage_mask via phase-locked tiling."""
    rgb, dpi = _load_rgb_f32(image_path)
    h, w, _ = rgb.shape
    with Image.open(damage_mask_path) as m_im:
        mask = np.asarray(m_im.convert("L"), dtype=np.float32) / 255.0
    if mask.shape != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)

    x1, y1, x2, y2 = clean_tile_roi
    px = max(4, int(round(period_x)))
    py = max(4, int(round(period_y)))
    roi_patch = rgb[y1:y2, x1:x2]
    nx = max(1, roi_patch.shape[1] // px)
    ny = max(1, roi_patch.shape[0] // py)
    tile_acc = np.zeros((py, px, 3), dtype=np.float64)
    count = 0
    for iy in range(ny):
        for ix in range(nx):
            sub = roi_patch[iy * py : (iy + 1) * py, ix * px : (ix + 1) * px]
            if sub.shape[:2] == (py, px):
                tile_acc += sub
                count += 1
    tile = (tile_acc / max(count, 1)).astype(np.float32)

    reps_y = h // py + 3
    reps_x = w // px + 3
    tiled = np.tile(tile, (reps_y, reps_x, 1))
    off_y = (py - (y1 % py)) % py
    off_x = (px - (x1 % px)) % px
    canvas = tiled[off_y : off_y + h, off_x : off_x + w]

    valid = mask < 0.1
    if valid.sum() > px * py * 4:
        rb_img = (rgb[:, :, 0] - rgb[:, :, 2]).astype(np.float32)
        rb_tile = (tile[:, :, 0] - tile[:, :, 2]).astype(np.float32)
        cy, cx = min(h - py - 1, max(py, y1)), min(w - px - 1, max(px, x1))
        search = rb_img[max(0, cy - py) : min(h, cy + 2 * py), max(0, cx - px) : min(w, cx + 2 * px)]
        if search.shape[0] > py and search.shape[1] > px:
            res = cv2.matchTemplate(search, rb_tile, cv2.TM_CCOEFF_NORMED)
            _, _, _, max_loc = cv2.minMaxLoc(res)
            best_x = max(0, cx - px) + max_loc[0]
            best_y = max(0, cy - py) + max_loc[1]
            off_y = (py - (best_y % py)) % py
            off_x = (px - (best_x % px)) % px
            canvas = tiled[off_y : off_y + h, off_x : off_x + w]

    if blend_mode == "poisson":
        src_u8 = np.clip(canvas * 255.0, 0, 255).astype(np.uint8)
        dst_u8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
        m_u8 = (mask > 0.5).astype(np.uint8) * 255
        ys, xs = np.where(m_u8 > 0)
        if len(xs) > 0:
            center = (int((xs.min() + xs.max()) // 2), int((ys.min() + ys.max()) // 2))
            blended = cv2.seamlessClone(src_u8, dst_u8, m_u8, center, cv2.NORMAL_CLONE)
            out_rgb = blended.astype(np.float32) / 255.0
        else:
            out_rgb = rgb
    else:
        if feather_px > 0:
            k = feather_px if feather_px % 2 == 1 else feather_px + 1
            alpha = cv2.GaussianBlur(mask, (k, k), 0)
        else:
            alpha = mask
        alpha = np.clip(alpha, 0.0, 1.0)[:, :, None]
        out_rgb = rgb * (1.0 - alpha) + canvas * alpha

    saved = _save_rgb_f32(out_rgb, output_path, dpi)
    return {
        "output_path": saved,
        "tile_period": [px, py],
        "averaged_tiles": count,
        "phase_offset": [int(off_x), int(off_y)],
        "masked_pct": round(float((mask > 0.1).mean() * 100.0), 2),
    }


def glyph_donor_repair(
    image_path: str,
    output_path: str,
    donor_box: list[int],
    target_pos: list[int],
    ink_darkness_thresh: float = 0.78,
    opacity: float = 0.92,
    auto_align_radius: int = 4,
) -> dict[str, Any]:
    """Repair abraded printed glyphs by transferring dark ink strictly from an intact donor glyph on the same scan."""
    rgb, dpi = _load_rgb_f32(image_path)
    dx1, dy1, dx2, dy2 = donor_box
    tx, ty = target_pos
    dw, dh = dx2 - dx1, dy2 - dy1

    donor = rgb[dy1:dy2, dx1:dx2]
    donor_gray = 0.299 * donor[:, :, 0] + 0.587 * donor[:, :, 1] + 0.114 * donor[:, :, 2]
    local_bg = float(np.percentile(donor_gray, 90))
    ink_alpha = np.clip((local_bg * ink_darkness_thresh - donor_gray) / max(local_bg * 0.35, 0.05), 0.0, 1.0)
    ink_alpha = cv2.GaussianBlur(ink_alpha.astype(np.float32), (3, 3), 0.5)

    best_tx, best_ty = tx, ty
    if auto_align_radius > 0:
        r = auto_align_radius
        sy1, sy2 = max(0, ty - r), min(rgb.shape[0], ty + dh + r)
        sx1, sx2 = max(0, tx - r), min(rgb.shape[1], tx + dw + r)
        search = rgb[sy1:sy2, sx1:sx2]
        if search.shape[0] >= dh and search.shape[1] >= dw:
            s_gray = 1.0 - (0.299 * search[:, :, 0] + 0.587 * search[:, :, 1] + 0.114 * search[:, :, 2])
            d_inv = 1.0 - donor_gray
            res = cv2.matchTemplate(s_gray.astype(np.float32), d_inv.astype(np.float32), cv2.TM_CCOEFF_NORMED)
            _, _, _, max_loc = cv2.minMaxLoc(res)
            best_tx = sx1 + max_loc[0]
            best_ty = sy1 + max_loc[1]

    out = rgb.copy()
    patch = out[best_ty : best_ty + dh, best_tx : best_tx + dw]
    alpha = (ink_alpha * opacity)[:, :, None]
    transferred = np.minimum(patch, donor)
    out[best_ty : best_ty + dh, best_tx : best_tx + dw] = patch * (1.0 - alpha) + transferred * alpha

    saved = _save_rgb_f32(out, output_path, dpi)
    return {
        "output_path": saved,
        "donor_box": donor_box,
        "aligned_target_pos": [int(best_tx), int(best_ty)],
        "size": [dw, dh],
    }
