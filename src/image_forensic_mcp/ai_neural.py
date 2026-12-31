"""Optional local neural restoration (LaMa ONNX, Spandrel, BiRefNet, CodeFormer) and opt-in cloud GPU burst."""
from __future__ import annotations

import logging
import os
import sys
import time
import types
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .config import ensure_parent, resolve_model_path

_LAMA_SESSION = None
_SPANDREL_CACHE: dict[str, Any] = {}


def _get_lama_session():
    global _LAMA_SESSION
    if _LAMA_SESSION is None:
        import onnxruntime as ort

        model_path = resolve_model_path("lama_fp32.onnx")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, os.cpu_count() or 4)
        _LAMA_SESSION = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
    return _LAMA_SESSION


def _run_lama_patch(crop_rgb: np.ndarray, crop_mask_u8: np.ndarray) -> np.ndarray:
    sess = _get_lama_session()
    inp_img = sess.get_inputs()[0]
    inp_msk = sess.get_inputs()[1]
    ch, cw = crop_rgb.shape[:2]
    shape = inp_img.shape
    target_h = shape[2] if isinstance(shape[2], int) else ((ch + 7) // 8) * 8
    target_w = shape[3] if isinstance(shape[3], int) else ((cw + 7) // 8) * 8

    interp = cv2.INTER_AREA if max(cw, ch) > max(target_w, target_h) else cv2.INTER_CUBIC
    img_res = cv2.resize(crop_rgb, (target_w, target_h), interpolation=interp)
    msk_res = cv2.resize(crop_mask_u8, (target_w, target_h), interpolation=cv2.INTER_NEAREST)

    x_img = (img_res.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
    x_msk = (msk_res > 127).astype(np.float32)[None, None, ...]

    out = sess.run(None, {inp_img.name: x_img, inp_msk.name: x_msk})[0]
    pred = out[0].transpose(1, 2, 0)
    if pred.max() <= 1.5:
        pred = pred * 255.0
    pred_u8 = np.clip(pred + 0.5, 0, 255).astype(np.uint8)
    if (pred_u8.shape[0], pred_u8.shape[1]) != (ch, cw):
        pred_u8 = cv2.resize(pred_u8, (cw, ch), interpolation=cv2.INTER_CUBIC)
    return pred_u8


def ai_lama_inpaint(
    image_path: str,
    mask_path: str,
    output_path: str,
    pad_px: int = 96,
    max_crop_side: int = 512,
    feather_px: int = 3,
) -> dict[str, Any]:
    """Run LaMa ONNX inpainting strictly around masked connected components so unmasked pixels remain untouched."""
    del max_crop_side
    with Image.open(image_path) as im:
        dpi = im.info.get("dpi")
        img_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    with Image.open(mask_path) as m_im:
        mask = np.asarray(m_im.convert("L"), dtype=np.uint8)
    h, w, _ = img_rgb.shape
    if mask.shape != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

    bin_mask = (mask > 127).astype(np.uint8) * 255
    if bin_mask.max() == 0:
        out = ensure_parent(output_path)
        Image.fromarray(img_rgb).save(out, **({"dpi": dpi} if dpi else {}))
        return {"output_path": str(out), "regions_inpainted": 0}

    result = img_rgb.copy()
    group_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    grouped = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, group_k)
    num_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)

    regions_done = 0
    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if bw * bh == 0:
            continue
        x1 = max(0, x - pad_px)
        y1 = max(0, y - pad_px)
        x2 = min(w, x + bw + pad_px)
        y2 = min(h, y + bh + pad_px)

        crop_img = result[y1:y2, x1:x2]
        crop_m = bin_mask[y1:y2, x1:x2]
        pred = _run_lama_patch(crop_img, crop_m)

        alpha = crop_m.astype(np.float32) / 255.0
        if feather_px > 0:
            k = feather_px if feather_px % 2 == 1 else feather_px + 1
            alpha = np.maximum(alpha, cv2.GaussianBlur(alpha, (k, k), 0))
            alpha = np.clip(alpha, 0.0, 1.0)
        alpha3 = alpha[:, :, None]
        blended = (crop_img.astype(np.float32) * (1.0 - alpha3) + pred.astype(np.float32) * alpha3).clip(0, 255).astype(np.uint8)
        result[y1:y2, x1:x2] = blended
        regions_done += 1

    out = ensure_parent(output_path)
    Image.fromarray(result).save(out, **({"dpi": dpi} if dpi else {}))
    return {"output_path": str(out), "regions_inpainted": regions_done, "backend": "lama-onnx-cpu"}


def ai_spandrel_restore(
    image_path: str,
    model_name_or_path: str,
    output_path: str,
    tile_size: int = 256,
    tile_overlap: int = 32,
) -> dict[str, Any]:
    """Universal Spandrel runner (SwinIR, Real-ESRGAN, NAFNet, Restormer, HAT, DAT, SPAN) with Hanning tile blending."""
    import spandrel
    import torch

    model_path = resolve_model_path(model_name_or_path)
    key = str(model_path)
    if key not in _SPANDREL_CACHE:
        m = spandrel.ModelLoader(device=torch.device("cpu")).load_from_file(model_path)
        m.eval()
        _SPANDREL_CACHE[key] = m
    model = _SPANDREL_CACHE[key]
    scale = int(getattr(model, "scale", 1))

    with Image.open(image_path) as im:
        dpi = im.info.get("dpi")
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0

    h, w, _ = arr.shape
    out_h, out_w = h * scale, w * scale
    acc = np.zeros((out_h, out_w, 3), dtype=np.float64)
    w_acc = np.zeros((out_h, out_w, 1), dtype=np.float64)

    step = max(16, tile_size - tile_overlap)
    ys = list(range(0, max(1, h - tile_size + 1), step))
    if not ys or ys[-1] + tile_size < h:
        ys.append(max(0, h - tile_size))
    xs = list(range(0, max(1, w - tile_size + 1), step))
    if not xs or xs[-1] + tile_size < w:
        xs.append(max(0, w - tile_size))

    with torch.no_grad():
        for y in ys:
            for x in xs:
                y2 = min(h, y + tile_size)
                x2 = min(w, x + tile_size)
                patch = arr[y:y2, x:x2]
                t = torch.from_numpy(patch.transpose(2, 0, 1)).unsqueeze(0).float()
                pred = model(t).squeeze(0).clamp(0.0, 1.0).numpy().transpose(1, 2, 0)
                ph, pw = pred.shape[:2]
                wy = np.hanning(ph) if ph > 4 else np.ones(ph)
                wx = np.hanning(pw) if pw > 4 else np.ones(pw)
                win = np.maximum(np.outer(wy, wx), 0.05)[:, :, None]
                acc[y * scale : y * scale + ph, x * scale : x * scale + pw] += pred * win
                w_acc[y * scale : y * scale + ph, x * scale : x * scale + pw] += win

    out_rgb = np.clip(acc / np.maximum(w_acc, 1e-6), 0.0, 1.0)
    out = ensure_parent(output_path)
    out_dpi = (dpi[0] * scale, dpi[1] * scale) if dpi else None
    Image.fromarray((out_rgb * 255.0 + 0.5).astype(np.uint8)).save(out, **({"dpi": out_dpi} if out_dpi else {}))
    arch = getattr(model, "architecture", None)
    return {
        "output_path": str(out),
        "model": model_path.name,
        "architecture": arch.name if arch else "unknown",
        "scale": scale,
        "output_size": [out_w, out_h],
    }


def ai_segment(
    image_path: str,
    output_path: str,
    model_name: str = "birefnet-general",
    only_mask: bool = False,
) -> dict[str, Any]:
    """Precision foreground segmentation & alpha matting via rembg / BiRefNet ONNX."""
    from rembg import new_session, remove

    session = new_session(model_name, providers=["CPUExecutionProvider"])
    with Image.open(image_path) as im:
        res = remove(im, session=session, only_mask=only_mask)
    out = ensure_parent(output_path)
    res.save(out)
    return {"output_path": str(out), "model": model_name, "only_mask": only_mask, "size": list(res.size)}


def ai_face_codeformer(
    face_image_path: str,
    output_path: str,
    fidelity_weight: float = 0.90,
) -> dict[str, Any]:
    """Fidelity-locked CodeFormer portrait restoration (requires codeformer.pth and codeformer_arch on PYTHONPATH)."""
    import torch

    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda fn: fn  # type: ignore[attr-defined]

    if "basicsr" not in sys.modules:
        b_mod = types.ModuleType("basicsr")
        u_mod = types.ModuleType("basicsr.utils")
        r_mod = types.ModuleType("basicsr.utils.registry")

        class _DummyReg:
            def register(self, obj=None, suffix=None):
                del suffix
                if obj is None:
                    return lambda fn: fn
                return obj

        u_mod.get_root_logger = lambda: logging.getLogger("codeformer")  # type: ignore[attr-defined]
        r_mod.ARCH_REGISTRY = _DummyReg()  # type: ignore[attr-defined]
        b_mod.utils = u_mod  # type: ignore[attr-defined]
        sys.modules["basicsr"] = b_mod
        sys.modules["basicsr.utils"] = u_mod
        sys.modules["basicsr.utils.registry"] = r_mod

    arch_dir = os.environ.get("IMAGE_MCP_ARCH_DIR")
    if arch_dir and arch_dir not in sys.path:
        sys.path.insert(0, arch_dir)
    from codeformer_arch import CodeFormer  # type: ignore[import-not-found]

    weights_path = resolve_model_path("codeformer.pth")
    net = CodeFormer(
        dim_embd=512,
        codebook_size=1024,
        n_head=8,
        n_layers=9,
        connect_list=["32", "64", "128", "256"],
    )
    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    state = ckpt.get("params_ema", ckpt.get("params", ckpt))
    net.load_state_dict(state, strict=True)
    net.eval()

    with Image.open(face_image_path) as im:
        orig_sz = im.size
        dpi = im.info.get("dpi")
        arr = np.asarray(im.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

    t = torch.from_numpy((arr * 2.0 - 1.0).transpose(2, 0, 1)).unsqueeze(0).float()
    with torch.no_grad():
        out_t = net(t, w=float(fidelity_weight), adain=True)[0]
    out_np = ((out_t.squeeze(0).clamp(-1.0, 1.0).numpy().transpose(1, 2, 0) + 1.0) * 0.5 * 255.0).astype(np.uint8)
    out_im = Image.fromarray(out_np).resize(orig_sz, Image.Resampling.LANCZOS)
    out = ensure_parent(output_path)
    out_im.save(out, **({"dpi": dpi} if dpi else {}))
    return {"output_path": str(out), "fidelity_weight": fidelity_weight, "size": list(orig_sz)}


def cloud_replicate_run(
    model_version: str,
    inputs: dict[str, Any],
    output_path: str,
    allow_generative: bool = False,
) -> dict[str, Any]:
    """Optional Cloud GPU burst via REPLICATE_API_TOKEN (explicit allow_generative=True required)."""
    if not allow_generative:
        raise PermissionError(
            "Cloud generative GPU burst requires explicit allow_generative=True. "
            "Disabled by default for deterministic/archival workflows."
        )
    token = os.environ.get("REPLICATE_API_TOKEN", "").strip()
    if not token:
        raise RuntimeError("REPLICATE_API_TOKEN environment variable is not set")
    import httpx

    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    with httpx.Client(timeout=120.0) as client:
        r = client.post(
            "https://api.replicate.com/v1/predictions",
            headers=headers,
            json={"version": model_version, "input": inputs},
        )
        r.raise_for_status()
        pred = r.json()
        poll_url = pred["urls"]["get"]
        while pred["status"] not in ("succeeded", "failed", "canceled"):
            time.sleep(2.5)
            pred = client.get(poll_url, headers=headers).json()
        if pred["status"] != "succeeded":
            raise RuntimeError(f"Replicate failed: {pred.get('error')}")
        out_url = pred["output"][0] if isinstance(pred["output"], list) else pred["output"]
        img_bytes = client.get(out_url).content
    out = ensure_parent(output_path)
    out.write_bytes(img_bytes)
    return {"output_path": str(out), "prediction_id": pred["id"], "bytes": len(img_bytes)}
