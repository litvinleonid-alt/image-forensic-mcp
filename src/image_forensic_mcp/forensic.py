"""Forensic image inspection, 2D FFT periodicity analysis, and quantitative diff auditing."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from .config import ensure_parent, find_binary


def _estimate_noise_mad(gray: np.ndarray) -> float:
    """Fast Immerkaer/Donoho-Johnstone high-frequency noise sigma estimate."""
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    conv = cv2.filter2D(gray.astype(np.float64), cv2.CV_64F, kernel)
    sigma = np.median(np.abs(conv)) / (0.6745 * np.sqrt(36.0))
    return float(sigma)


def inspect_image(image_path: str, include_exiftool: bool = True) -> dict[str, Any]:
    p = Path(image_path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    with Image.open(p) as im:
        w, h = im.size
        mode = im.mode
        fmt = im.format
        dpi = im.info.get("dpi")
        has_icc = "icc_profile" in im.info
        arr = np.asarray(im)

    if arr.ndim == 2:
        gray = arr
        ch_means = [round(float(arr.mean()), 2)]
        ch_stds = [round(float(arr.std()), 2)]
        ch_p05 = [round(float(np.percentile(arr, 5)), 2)]
        ch_p95 = [round(float(np.percentile(arr, 95)), 2)]
    else:
        rgb = arr[:, :, :3]
        gray = cv2.cvtColor(rgb.astype(np.uint8) if rgb.dtype != np.uint8 else rgb, cv2.COLOR_RGB2GRAY)
        ch_means = [round(float(rgb[:, :, c].mean()), 2) for c in range(rgb.shape[2])]
        ch_stds = [round(float(rgb[:, :, c].std()), 2) for c in range(rgb.shape[2])]
        ch_p05 = [round(float(np.percentile(rgb[:, :, c], 5)), 2) for c in range(rgb.shape[2])]
        ch_p95 = [round(float(np.percentile(rgb[:, :, c], 95)), 2) for c in range(rgb.shape[2])]

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    noise_sigma = round(_estimate_noise_mad(gray), 3)

    phys_mm = None
    if dpi and isinstance(dpi, tuple) and dpi[0] and dpi[1]:
        phys_mm = [round(w / float(dpi[0]) * 25.4, 2), round(h / float(dpi[1]) * 25.4, 2)]

    result: dict[str, Any] = {
        "path": str(p),
        "file_bytes": p.stat().st_size,
        "width": w,
        "height": h,
        "mode": mode,
        "dtype": str(arr.dtype),
        "format": fmt,
        "dpi": [float(d) for d in dpi] if isinstance(dpi, tuple) else dpi,
        "physical_mm": phys_mm,
        "has_icc_profile": has_icc,
        "channel_mean": ch_means,
        "channel_std": ch_stds,
        "channel_p05": ch_p05,
        "channel_p95": ch_p95,
        "sharpness_laplacian_var": round(lap_var, 2),
        "noise_sigma_mad": noise_sigma,
    }

    if include_exiftool:
        et = find_binary("exiftool")
        if et:
            try:
                out = subprocess.check_output(
                    [et, "-j", "-n", str(p)],
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=20,
                )
                parsed = json.loads(out)
                if parsed:
                    result["exiftool"] = parsed[0]
            except Exception as exc:
                result["exiftool_error"] = str(exc)

    return result


def fft_periodicity(
    image_path: str,
    roi: list[int] | None = None,
    channel_mode: str = "r_minus_b",
    top_k: int = 10,
    spectrum_out: str | None = None,
) -> dict[str, Any]:
    with Image.open(image_path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float64)
    if roi:
        x1, y1, x2, y2 = roi
        arr = arr[y1:y2, x1:x2]
    h, w, _ = arr.shape

    if channel_mode == "r_minus_b":
        sig = arr[:, :, 0] - arr[:, :, 2]
    elif channel_mode == "b_minus_g":
        sig = arr[:, :, 2] - arr[:, :, 1]
    elif channel_mode == "gray":
        sig = arr.mean(axis=2)
    else:
        sig = arr[:, :, 0] - arr[:, :, 2]

    sig = sig - sig.mean()
    win = np.outer(np.hanning(h), np.hanning(w))
    spec = np.abs(np.fft.fftshift(np.fft.fft2(sig * win)))
    cy, cx = h // 2, w // 2
    spec_masked = spec.copy()
    spec_masked[max(0, cy - 4) : cy + 5, max(0, cx - 4) : cx + 5] = 0.0

    dilated = cv2.dilate(spec_masked, np.ones((7, 7), np.uint8))
    local_max = (spec_masked == dilated) & (spec_masked > 0)
    ys, xs = np.where(local_max)
    mags = spec_masked[ys, xs]
    order = np.argsort(mags)[::-1][:top_k]

    peaks = []
    for idx in order:
        dy = int(ys[idx] - cy)
        dx = int(xs[idx] - cx)
        px_y = round(h / abs(dy), 3) if dy != 0 else None
        px_x = round(w / abs(dx), 3) if dx != 0 else None
        peaks.append(
            {
                "dy": dy,
                "dx": dx,
                "period_y_px": px_y,
                "period_x_px": px_x,
                "magnitude": round(float(mags[idx]), 2),
            }
        )

    if spectrum_out:
        log_spec = np.log1p(spec)
        log_spec = (log_spec / max(float(log_spec.max()), 1e-9) * 255).astype(np.uint8)
        color_spec = cv2.cvtColor(cv2.applyColorMap(log_spec, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        Image.fromarray(color_spec).save(ensure_parent(spectrum_out))

    return {
        "roi_size": [w, h],
        "channel_mode": channel_mode,
        "peaks": peaks,
        "spectrum_out": spectrum_out,
    }


def diff_audit(
    original_path: str,
    restored_path: str,
    heatmap_out: str | None = None,
    side_by_side_out: str | None = None,
) -> dict[str, Any]:
    with Image.open(original_path) as im_a:
        a = np.asarray(im_a.convert("RGB"), dtype=np.uint8)
    with Image.open(restored_path) as im_b:
        b = np.asarray(im_b.convert("RGB"), dtype=np.uint8)
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)

    diff = np.abs(a.astype(np.float32) - b.astype(np.float32))
    diff_gray = diff.mean(axis=2)
    ssim_val = float(structural_similarity(a, b, channel_axis=2, data_range=255))
    psnr_val = float("inf") if np.array_equal(a, b) else float(peak_signal_noise_ratio(a, b, data_range=255))

    pct_changed_gt5 = float((diff_gray > 5.0).mean() * 100.0)
    pct_changed_gt20 = float((diff_gray > 20.0).mean() * 100.0)
    pct_changed_gt50 = float((diff_gray > 50.0).mean() * 100.0)

    if heatmap_out:
        hm = np.clip(diff_gray * 3.0, 0, 255).astype(np.uint8)
        hm_color = cv2.cvtColor(cv2.applyColorMap(hm, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        Image.fromarray(hm_color).save(ensure_parent(heatmap_out))

    if side_by_side_out:
        h, w, _ = a.shape
        if w > h * 1.3:
            canvas = np.vstack([a, np.full((8, w, 3), 255, dtype=np.uint8), b])
        else:
            canvas = np.hstack([a, np.full((h, 8, 3), 255, dtype=np.uint8), b])
        Image.fromarray(canvas).save(ensure_parent(side_by_side_out))

    return {
        "original": original_path,
        "restored": restored_path,
        "shape": [int(a.shape[1]), int(a.shape[0])],
        "ssim": round(ssim_val, 5),
        "psnr_db": round(psnr_val, 3) if np.isfinite(psnr_val) else "inf",
        "mean_abs_diff": round(float(diff_gray.mean()), 3),
        "p95_abs_diff": round(float(np.percentile(diff_gray, 95)), 3),
        "max_abs_diff": round(float(diff_gray.max()), 2),
        "pct_pixels_diff_gt5": round(pct_changed_gt5, 2),
        "pct_pixels_diff_gt20": round(pct_changed_gt20, 2),
        "pct_pixels_diff_gt50": round(pct_changed_gt50, 2),
        "heatmap_out": heatmap_out,
        "side_by_side_out": side_by_side_out,
    }


def make_comparison_grid(
    original_path: str,
    restored_path: str,
    crops: dict[str, list[int]],
    output_path: str,
    max_crop_width: int = 900,
) -> dict[str, Any]:
    with Image.open(original_path) as im_a:
        a = im_a.convert("RGB")
    with Image.open(restored_path) as im_b:
        b = im_b.convert("RGB")
    if a.size != b.size:
        b = b.resize(a.size, Image.Resampling.LANCZOS)

    rows = []
    label_h = 28
    gap = 12
    for name, box in crops.items():
        x1, y1, x2, y2 = box
        ca = a.crop((x1, y1, x2, y2))
        cb = b.crop((x1, y1, x2, y2))
        if ca.width > max_crop_width:
            scale = max_crop_width / ca.width
            new_sz = (max_crop_width, max(1, int(ca.height * scale)))
            ca = ca.resize(new_sz, Image.Resampling.LANCZOS)
            cb = cb.resize(new_sz, Image.Resampling.LANCZOS)
        row_w = ca.width * 2 + gap
        row_h = ca.height + label_h
        row = Image.new("RGB", (row_w, row_h), (245, 245, 245))
        draw = ImageDraw.Draw(row)
        draw.text((8, 6), f"ORIGINAL: {name} [{x1},{y1},{x2},{y2}]", fill=(20, 20, 20))
        draw.text((ca.width + gap + 8, 6), f"RESTORED: {name}", fill=(0, 100, 0))
        row.paste(ca, (0, label_h))
        row.paste(cb, (ca.width + gap, label_h))
        rows.append(row)

    total_w = max(r.width for r in rows)
    total_h = sum(r.height for r in rows) + gap * (len(rows) - 1)
    grid = Image.new("RGB", (total_w, total_h), (230, 230, 230))
    y = 0
    for r in rows:
        grid.paste(r, (0, y))
        y += r.height + gap

    out = ensure_parent(output_path)
    grid.save(out)
    return {"output_path": str(out), "grid_size": [total_w, total_h], "num_crops": len(rows)}


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def batch_inspect(
    input_dir: str,
    pattern: str = "*",
    include_exiftool: bool = False,
    include_fft: bool = False,
    max_files: int = 200,
) -> dict[str, Any]:
    """Inspect a directory of scans and return per-file metrics plus aggregated QA statistics."""
    root = Path(input_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"Input directory not found: {input_dir}")

    candidates = [
        p for p in sorted(root.glob(pattern)) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ][: max(1, int(max_files))]

    items: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    sharpness_vals: list[float] = []
    noise_vals: list[float] = []

    for fp in candidates:
        try:
            report = inspect_image(str(fp), include_exiftool=include_exiftool)
            if include_fft:
                fft_res = fft_periodicity(str(fp), top_k=3)
                report["fft_top_peaks"] = fft_res["peaks"]
            sharpness_vals.append(float(report["sharpness_laplacian_var"]))
            noise_vals.append(float(report["noise_sigma_mad"]))
            items.append(report)
        except Exception as exc:
            errors.append({"path": str(fp), "error": str(exc)})

    summary: dict[str, Any] = {
        "input_dir": str(root),
        "files_inspected": len(items),
        "files_failed": len(errors),
        "mean_sharpness": round(float(np.mean(sharpness_vals)), 2) if sharpness_vals else None,
        "min_sharpness": round(float(np.min(sharpness_vals)), 2) if sharpness_vals else None,
        "mean_noise_sigma": round(float(np.mean(noise_vals)), 3) if noise_vals else None,
        "max_noise_sigma": round(float(np.max(noise_vals)), 3) if noise_vals else None,
        "items": items,
        "errors": errors,
    }
    return summary
