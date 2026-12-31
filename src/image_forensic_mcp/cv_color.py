"""Composable OpenCV/scikit-image filter chains, multi-layer PSD I/O, SVG vectorization, and OCR."""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from skimage.restoration import richardson_lucy

from .config import ensure_parent, find_binary


def cv_filter_chain(
    image_path: str,
    output_path: str,
    operations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Execute a composable chain of OpenCV / scikit-image filters."""
    with Image.open(image_path) as im:
        dpi = im.info.get("dpi")
        img = np.asarray(im.convert("RGB"), dtype=np.uint8)

    applied = []
    for op in operations:
        name = op.get("op")
        if name == "bilateral":
            img = cv2.bilateralFilter(
                img,
                int(op.get("d", 7)),
                float(op.get("sigma_color", 35)),
                float(op.get("sigma_space", 35)),
            )
        elif name == "nlmeans":
            bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            den = cv2.fastNlMeansDenoisingColored(
                bgr,
                None,
                float(op.get("h", 5)),
                float(op.get("h_color", 5)),
                int(op.get("template_window", 7)),
                int(op.get("search_window", 21)),
            )
            img = cv2.cvtColor(den, cv2.COLOR_BGR2RGB)
        elif name == "unsharp":
            sigma = float(op.get("sigma", 1.2))
            amount = float(op.get("amount", 0.6))
            thresh = float(op.get("threshold", 2.0))
            f = img.astype(np.float32)
            blur = cv2.GaussianBlur(f, (0, 0), sigma)
            diff = f - blur
            mask = (np.abs(diff) >= thresh).astype(np.float32)
            img = np.clip(f + amount * diff * mask, 0, 255).astype(np.uint8)
        elif name == "clahe_lab":
            lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
            g = int(op.get("tile_grid", 8))
            clahe = cv2.createCLAHE(clipLimit=float(op.get("clip_limit", 1.8)), tileGridSize=(g, g))
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        elif name == "levels":
            b = float(op.get("in_black", 0))
            w = float(op.get("in_white", 255))
            gamma = float(op.get("gamma", 1.0))
            f = np.clip((img.astype(np.float32) - b) / max(w - b, 1.0), 0.0, 1.0)
            f = np.power(f, 1.0 / max(gamma, 0.05))
            img = np.clip(f * 255.0 + 0.5, 0, 255).astype(np.uint8)
        elif name == "white_balance_grayworld":
            strength = float(op.get("strength", 0.5))
            f = img.astype(np.float32)
            means = f.mean(axis=(0, 1))
            avg = means.mean()
            gains = avg / np.maximum(means, 1.0)
            wb = np.clip(f * gains[None, None, :], 0, 255)
            img = np.clip(f * (1.0 - strength) + wb * strength, 0, 255).astype(np.uint8)
        elif name == "richardson_lucy":
            psf_sigma = float(op.get("psf_sigma", 0.9))
            iters = int(op.get("iterations", 8))
            k = max(5, int(round(psf_sigma * 6)) | 1)
            ax = np.arange(k) - k // 2
            xx, yy = np.meshgrid(ax, ax)
            psf = np.exp(-(xx**2 + yy**2) / (2.0 * psf_sigma**2))
            psf /= psf.sum()
            f = img.astype(np.float64) / 255.0
            out_ch = [richardson_lucy(f[:, :, c], psf, num_iter=iters, clip=True) for c in range(3)]
            img = np.clip(np.stack(out_ch, axis=2) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        elif name == "deskew":
            angle = float(op.get("angle_deg", 0.0))
            h, w = img.shape[:2]
            M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
            img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        elif name == "resize":
            w, h = int(op["width"]), int(op["height"])
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LANCZOS4)
        elif name == "crop":
            img = img[int(op["y1"]) : int(op["y2"]), int(op["x1"]) : int(op["x2"])]
        elif name == "median":
            k = int(op.get("ksize", 3))
            if k % 2 == 0:
                k += 1
            img = cv2.medianBlur(img, k)
        else:
            raise ValueError(f"Unsupported cv op: {name}")
        applied.append(name)

    out = ensure_parent(output_path)
    save_kw = {"dpi": dpi} if dpi else {}
    Image.fromarray(img).save(out, **save_kw)
    return {"output_path": str(out), "applied": applied, "shape": [int(img.shape[1]), int(img.shape[0])]}


def psd_inspect_extract(psd_path: str, extract_dir: str | None = None) -> dict[str, Any]:
    from psd_tools import PSDImage

    psd = PSDImage.open(psd_path)
    layers_info = []
    out_dir = Path(extract_dir) if extract_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    for idx, layer in enumerate(psd.descendants()):
        info: dict[str, Any] = {
            "index": idx,
            "name": layer.name,
            "kind": str(layer.kind),
            "visible": bool(layer.visible),
            "opacity": int(layer.opacity),
            "blend_mode": str(layer.blend_mode),
            "bbox": list(layer.bbox),
        }
        if out_dir and not layer.is_group():
            try:
                comp = layer.composite()
                if comp is not None:
                    safe_name = "".join(c if c.isalnum() or c in "._-" else "_" for c in layer.name)
                    fp = out_dir / f"{idx:02d}_{safe_name}.png"
                    comp.save(fp)
                    info["extracted"] = str(fp)
            except Exception as exc:
                info["extract_error"] = str(exc)
        layers_info.append(info)

    return {
        "psd_path": psd_path,
        "width": psd.width,
        "height": psd.height,
        "depth": psd.depth,
        "color_mode": str(psd.color_mode),
        "layers": layers_info,
    }


def psd_build_multilayer(
    layers: list[dict[str, Any]],
    output_psd: str,
    width: int | None = None,
    height: int | None = None,
    depth: int = 8,
) -> dict[str, Any]:
    """Assemble a native multi-layer Adobe Photoshop .PSD file using pytoshop."""
    from pytoshop import enums
    from pytoshop.user import nested_layers

    blend_map = {
        "normal": enums.BlendMode.normal,
        "multiply": enums.BlendMode.multiply,
        "screen": enums.BlendMode.screen,
        "overlay": enums.BlendMode.overlay,
        "darken": enums.BlendMode.darken,
        "lighten": enums.BlendMode.lighten,
        "soft_light": enums.BlendMode.soft_light,
    }

    if not layers:
        raise ValueError("layers list must not be empty")

    if width is None or height is None:
        with Image.open(layers[0]["path"]) as im0:
            width, height = im0.size

    psd_layers = []
    for spec in reversed(layers):
        with Image.open(spec["path"]) as raw_im:
            im = raw_im.convert("RGBA")
        if im.size != (width, height):
            im = im.resize((width, height), Image.Resampling.LANCZOS)
        arr = np.asarray(im, dtype=np.uint8)
        if depth == 16:
            arr16 = arr.astype(np.uint16) * 257
            channels = {
                enums.ChannelId.red: arr16[:, :, 0],
                enums.ChannelId.green: arr16[:, :, 1],
                enums.ChannelId.blue: arr16[:, :, 2],
                enums.ChannelId.transparency: arr16[:, :, 3],
            }
        else:
            channels = {
                enums.ChannelId.red: arr[:, :, 0],
                enums.ChannelId.green: arr[:, :, 1],
                enums.ChannelId.blue: arr[:, :, 2],
                enums.ChannelId.transparency: arr[:, :, 3],
            }

        bmode = blend_map.get(str(spec.get("blend_mode", "normal")).lower(), enums.BlendMode.normal)
        psd_layers.append(
            nested_layers.Image(
                name=str(spec["name"]),
                visible=bool(spec.get("visible", True)),
                opacity=int(spec.get("opacity", 255)),
                blend_mode=bmode,
                top=0,
                left=0,
                bottom=height,
                right=width,
                channels=channels,
            )
        )

    psd = nested_layers.nested_layers_to_psd(
        psd_layers,
        color_mode=enums.ColorMode.rgb,
        depth=depth,
        compression=enums.Compression.zip,
    )
    out = ensure_parent(output_psd)
    with open(out, "wb") as fd:
        psd.write(fd)
    return {
        "output_psd": str(out),
        "width": width,
        "height": height,
        "depth": depth,
        "num_layers": len(layers),
        "bytes": out.stat().st_size,
    }


def vectorize_raster(
    image_path: str,
    output_svg: str,
    colormode: str = "color",
    filter_speckle: int = 4,
    color_precision: int = 6,
    layer_difference: int = 16,
    mode: str = "spline",
) -> dict[str, Any]:
    import vtracer

    out = ensure_parent(output_svg)
    clustering = "binary" if colormode == "binary" else "color-cluster"
    cfg = vtracer.Config(
        clustering=clustering,
        hierarchical="stacked",
        mode=mode,
        filter_speckle=filter_speckle,
        color_precision=color_precision,
        layer_difference=layer_difference,
        corner_threshold=60,
        length_threshold=4.0,
        max_iterations=10,
        splice_threshold=45,
        path_precision=3,
    )
    cfg.convert_file(str(image_path), str(out))
    return {"output_svg": str(out), "bytes": out.stat().st_size}


def ocr_document(image_path: str, engine: str = "rapidocr", lang: str = "eng") -> dict[str, Any]:
    if engine == "rapidocr":
        from rapidocr_onnxruntime import RapidOCR

        ocr = RapidOCR()
        result, _ = ocr(str(image_path))
        lines = []
        if result:
            for box, text, score in result:
                lines.append({"text": text, "confidence": round(float(score), 4), "box": box})
        return {"engine": "rapidocr", "lines": lines, "full_text": "\n".join(x["text"] for x in lines)}
    if engine == "tesseract":
        tess = find_binary("tesseract")
        if not tess:
            raise RuntimeError("tesseract executable not found in IMAGE_MCP_BIN_DIR or PATH")
        out = subprocess.check_output(
            [tess, str(image_path), "stdout", "-l", lang, "--psm", "6"],
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        return {"engine": "tesseract", "lang": lang, "full_text": out.strip()}
    raise ValueError(f"Unknown OCR engine: {engine}")
