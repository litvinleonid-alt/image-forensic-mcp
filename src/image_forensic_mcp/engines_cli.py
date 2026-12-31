"""Safe shell=False CLI adapters for G'MIC, ImageMagick, libvips, ExifTool, Inkscape, RawPy, and PyMuPDF."""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .config import ensure_parent, ensure_vips_dll_path, find_binary


def _run_safe(cmd: list[str], timeout: int = 180) -> dict[str, Any]:
    proc = subprocess.run(
        cmd,
        shell=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    return {
        "returncode": proc.returncode,
        "stdout": proc.stdout[-4000:],
        "stderr": proc.stderr[-4000:],
        "command": cmd,
    }


def gmic_run(input_path: str, commands: list[str], output_path: str, timeout: int = 180) -> dict[str, Any]:
    """Run any G'MIC scientific filter chain safely with shell=False."""
    gmic = find_binary("gmic")
    if not gmic:
        raise RuntimeError("gmic executable not found in IMAGE_MCP_BIN_DIR or PATH")
    out = ensure_parent(output_path)
    cmd = [gmic, str(input_path), *commands, "-output", str(out)]
    res = _run_safe(cmd, timeout=timeout)
    if res["returncode"] != 0:
        raise RuntimeError(f"G'MIC failed (rc={res['returncode']}): {res['stderr']}")
    res["output_path"] = str(out)
    return res


def magick_run(args: list[str], timeout: int = 180) -> dict[str, Any]:
    """Run ImageMagick 7 Q16-HDRI with explicit safe argument list (zero shell injection)."""
    magick = find_binary("magick")
    if not magick:
        raise RuntimeError("magick executable not found in IMAGE_MCP_BIN_DIR or PATH")
    res = _run_safe([magick, *args], timeout=timeout)
    if res["returncode"] != 0:
        raise RuntimeError(f"ImageMagick failed (rc={res['returncode']}): {res['stderr']}")
    return res


def exiftool_op(image_path: str, args: list[str] | None = None) -> dict[str, Any]:
    et = find_binary("exiftool")
    if not et:
        raise RuntimeError("exiftool executable not found in IMAGE_MCP_BIN_DIR or PATH")
    cmd = [et, *(args or ["-j", "-G1", "-a", "-s"]), str(image_path)]
    res = _run_safe(cmd, timeout=60)
    if res["returncode"] != 0:
        raise RuntimeError(f"ExifTool failed: {res['stderr']}")
    if not args or "-j" in args:
        try:
            res["parsed"] = json.loads(res["stdout"])
        except Exception:
            pass
    return res


def vips_process(
    input_path: str,
    output_path: str,
    resize_scale: float | None = None,
    sharpen_sigma: float | None = None,
    icc_output_profile: str | None = None,
    colorspace: str | None = None,
    bit_depth_16: bool = False,
    dpi: float | None = None,
) -> dict[str, Any]:
    """High-speed 16-bit/gigapixel libvips processing (pyvips with automatic vips CLI fallback)."""
    out = ensure_parent(output_path)
    try:
        ensure_vips_dll_path()
        import pyvips

        im = pyvips.Image.new_from_file(str(input_path), access="sequential")
        if resize_scale is not None and abs(resize_scale - 1.0) > 1e-6:
            im = im.resize(resize_scale, kernel="lanczos3")
        if colorspace:
            im = im.colourspace(colorspace)
        if icc_output_profile:
            im = im.icc_transform(icc_output_profile, embedded=True)
        if sharpen_sigma and sharpen_sigma > 0:
            im = im.sharpen(sigma=sharpen_sigma)
        if bit_depth_16 and im.format == "uchar":
            im = (im.cast("ushort") * 257).cast("ushort")
        if dpi and dpi > 0:
            px_per_mm = dpi / 25.4
            im = im.copy(xres=px_per_mm, yres=px_per_mm)
        im.write_to_file(str(out))
        return {
            "backend": "pyvips",
            "output_path": str(out),
            "width": im.width,
            "height": im.height,
            "bands": im.bands,
            "format": str(im.format),
        }
    except Exception:
        vips_exe = find_binary("vips")
        if not vips_exe:
            raise
        cur = str(input_path)
        with tempfile.TemporaryDirectory() as td:
            step_i = 0

            def _next_tmp() -> str:
                nonlocal step_i
                step_i += 1
                return str(Path(td) / f"s{step_i}.v")

            if resize_scale is not None and abs(resize_scale - 1.0) > 1e-6:
                nxt = _next_tmp()
                _run_safe([vips_exe, "resize", cur, nxt, str(resize_scale), "--kernel", "lanczos3"])
                cur = nxt
            if colorspace:
                nxt = _next_tmp()
                _run_safe([vips_exe, "colourspace", cur, nxt, colorspace])
                cur = nxt
            if icc_output_profile:
                nxt = _next_tmp()
                _run_safe([vips_exe, "icc_transform", cur, nxt, icc_output_profile, "--embedded"])
                cur = nxt
            if sharpen_sigma and sharpen_sigma > 0:
                nxt = _next_tmp()
                _run_safe([vips_exe, "sharpen", cur, nxt, "--sigma", str(sharpen_sigma)])
                cur = nxt
            if bit_depth_16:
                nxt = _next_tmp()
                r1 = _run_safe([vips_exe, "linear", cur, nxt, "257", "0"])
                if r1["returncode"] != 0:
                    raise RuntimeError(f"vips linear failed: {r1['stderr']}")
                nxt2 = _next_tmp()
                r2 = _run_safe([vips_exe, "cast", nxt, nxt2, "ushort"])
                if r2["returncode"] != 0:
                    raise RuntimeError(f"vips cast failed: {r2['stderr']}")
                cur = nxt2
            res = _run_safe([vips_exe, "copy", cur, str(out)])
            if res["returncode"] != 0:
                raise RuntimeError(f"vips CLI failed: {res['stderr']}")
        from PIL import Image

        with Image.open(out) as check_im:
            w, h = check_im.size
            mode = check_im.mode
        return {"backend": "vips-cli", "output_path": str(out), "width": w, "height": h, "mode": mode}


def inkscape_op(args: list[str], timeout: int = 120) -> dict[str, Any]:
    ink = find_binary("inkscape")
    if not ink:
        raise RuntimeError("inkscape executable not found in IMAGE_MCP_BIN_DIR or PATH")
    res = _run_safe([ink, *args], timeout=timeout)
    if res["returncode"] != 0:
        raise RuntimeError(f"Inkscape failed: {res['stderr']}")
    return res


def raw_develop(
    raw_path: str,
    output_path: str,
    use_camera_wb: bool = True,
    output_bps: int = 16,
    no_auto_bright: bool = False,
) -> dict[str, Any]:
    import imageio.v3 as iio
    import rawpy

    with rawpy.imread(raw_path) as raw:
        rgb = raw.postprocess(
            use_camera_wb=use_camera_wb,
            output_bps=output_bps,
            no_auto_bright=no_auto_bright,
        )
    out = ensure_parent(output_path)
    iio.imwrite(str(out), rgb)
    return {"output_path": str(out), "shape": list(rgb.shape), "dtype": str(rgb.dtype)}


def pdf_rasterize(
    pdf_path: str,
    output_dir: str,
    dpi: int = 300,
    pages: list[int] | None = None,
) -> dict[str, Any]:
    import fitz

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_path)
    saved = []
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    target_pages = pages if pages else list(range(1, len(doc) + 1))
    for pno in target_pages:
        if 1 <= pno <= len(doc):
            pix = doc[pno - 1].get_pixmap(matrix=mat, alpha=False)
            fp = out_dir / f"page_{pno:03d}_{dpi}dpi.png"
            pix.save(str(fp))
            saved.append(str(fp))
    doc.close()
    return {"pdf": pdf_path, "dpi": dpi, "pages_rendered": saved}


def images_to_archival_pdf(
    image_paths: list[str],
    output_pdf: str,
    dpi: float = 600.0,
) -> dict[str, Any]:
    import fitz
    from PIL import Image

    doc = fitz.open()
    for p in image_paths:
        with Image.open(p) as im:
            w, h = im.size
        w_pt = w / dpi * 72.0
        h_pt = h / dpi * 72.0
        page = doc.new_page(width=w_pt, height=h_pt)
        page.insert_image(fitz.Rect(0, 0, w_pt, h_pt), filename=str(p))
    out = ensure_parent(output_pdf)
    doc.save(str(out), deflate=True)
    doc.close()
    return {"output_pdf": str(out), "num_pages": len(image_paths), "dpi": dpi}
