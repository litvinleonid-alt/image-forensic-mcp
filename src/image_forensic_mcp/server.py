"""FastMCP server exposing 24 forensic imaging, spectral restoration, and CLI/neural tools."""
from __future__ import annotations

from typing import Any

from fastmcp import FastMCP

from . import ai_neural, config, cv_color, engines_cli, forensic, spectral_doc

mcp = FastMCP(
    name="image-forensic-mcp",
    instructions=(
        "Deterministic local + optional hybrid imaging and archival document restoration MCP server: "
        "OpenCV, SciPy, scikit-image, 2D FFT periodicity analysis, Beer-Lambert optical density ink unmixing, "
        "intrinsic reflectance-shading flattening, phase-locked periodic pattern reconstruction, SSIM/PSNR diff "
        "auditing, and safe shell=False wrappers for G'MIC, ImageMagick 7, libvips, ExifTool, Inkscape, RawPy, "
        "PyMuPDF, PSD multi-layer I/O, VTracer, RapidOCR/Tesseract, LaMa ONNX, Spandrel, and BiRefNet."
    ),
)


@mcp.tool()
def img_capabilities() -> dict[str, Any]:
    """List detected optional CLI engines and locally configured AI model weights."""
    bins = {}
    for k in ("magick", "vips", "gmic", "exiftool", "inkscape", "ffmpeg", "tesseract", "pdftoppm", "gs", "upscayl"):
        bins[k] = config.find_binary(k)
    return {"binaries": bins, "models": config.list_available_models()}


@mcp.tool()
def img_inspect(image_path: str, include_exiftool: bool = True) -> dict[str, Any]:
    """Deep forensic inspection: dimensions, dtype, DPI, physical mm, ICC, channel stats, MAD noise sigma, sharpness, and ExifTool metadata."""
    return forensic.inspect_image(image_path, include_exiftool=include_exiftool)


@mcp.tool()
def img_batch_inspect(
    input_dir: str,
    pattern: str = "*",
    include_exiftool: bool = False,
    include_fft: bool = False,
    max_files: int = 200,
) -> dict[str, Any]:
    """Batch-inspect a directory of archival scans and return aggregated QA sharpness/noise statistics and per-file reports."""
    return forensic.batch_inspect(
        input_dir,
        pattern=pattern,
        include_exiftool=include_exiftool,
        include_fft=include_fft,
        max_files=max_files,
    )


@mcp.tool()
def img_fft_analyze(
    image_path: str,
    roi: list[int] | None = None,
    channel_mode: str = "r_minus_b",
    top_k: int = 10,
    spectrum_out: str | None = None,
) -> dict[str, Any]:
    """Analyze 2D FFT spatial frequencies to measure periodic background lattices, halftone screens, or moire."""
    return forensic.fft_periodicity(
        image_path, roi=roi, channel_mode=channel_mode, top_k=top_k, spectrum_out=spectrum_out
    )


@mcp.tool()
def img_diff_audit(
    original_path: str,
    restored_path: str,
    heatmap_out: str | None = None,
    side_by_side_out: str | None = None,
) -> dict[str, Any]:
    """Compute SSIM, PSNR, pixel-drift statistics, false-color diff heatmap, and side-by-side comparison."""
    return forensic.diff_audit(
        original_path, restored_path, heatmap_out=heatmap_out, side_by_side_out=side_by_side_out
    )


@mcp.tool()
def img_comparison_grid(
    original_path: str,
    restored_path: str,
    crops: dict[str, list[int]],
    output_path: str,
    max_crop_width: int = 900,
) -> dict[str, Any]:
    """Generate a high-resolution labeled Before/After 1:1 inspection grid across multiple ROIs."""
    return forensic.make_comparison_grid(
        original_path, restored_path, crops=crops, output_path=output_path, max_crop_width=max_crop_width
    )


@mcp.tool()
def doc_shading_flatten(
    image_path: str,
    output_path: str,
    method: str = "morph_bg",
    bg_sigma: float = 45.0,
    crease_sigma: float = 12.0,
    target_paper_rgb: list[int] | None = None,
    strength: float = 0.9,
    preserve_mask_path: str | None = None,
) -> dict[str, Any]:
    """Remove 3D paper creases, uneven illumination, fold shadows, and age yellowing while keeping fine ink intact."""
    return spectral_doc.shading_flatten(
        image_path,
        output_path,
        method=method,
        bg_sigma=bg_sigma,
        crease_sigma=crease_sigma,
        target_paper_rgb=target_paper_rgb,
        strength=strength,
        preserve_mask_path=preserve_mask_path,
    )


@mcp.tool()
def doc_ink_unmix(
    image_path: str,
    output_dir: str,
    paper_rgb: list[float],
    ink_samples_rgb: dict[str, list[float]],
) -> dict[str, Any]:
    """Beer-Lambert Optical Density color unmixing into independent physical ink layers (paper, background, stamps, typography)."""
    return spectral_doc.ink_unmix_od(
        image_path, output_dir, paper_rgb=paper_rgb, ink_samples_rgb=ink_samples_rgb
    )


@mcp.tool()
def doc_periodic_reconstruct(
    image_path: str,
    damage_mask_path: str,
    clean_tile_roi: list[int],
    output_path: str,
    period_x: float,
    period_y: float,
    feather_px: int = 7,
    blend_mode: str = "feather",
) -> dict[str, Any]:
    """Reconstruct damaged periodic archival patterns strictly inside damage_mask using phase-locked tiling from clean_tile_roi."""
    return spectral_doc.periodic_pattern_reconstruct(
        image_path,
        damage_mask_path,
        clean_tile_roi,
        output_path,
        period_x=period_x,
        period_y=period_y,
        feather_px=feather_px,
        blend_mode=blend_mode,
    )


@mcp.tool()
def doc_glyph_donor_repair(
    image_path: str,
    output_path: str,
    donor_box: list[int],
    target_pos: list[int],
    ink_darkness_thresh: float = 0.78,
    opacity: float = 0.92,
    auto_align_radius: int = 4,
) -> dict[str, Any]:
    """Repair an abraded letterpress character by cloning dark ink strictly from an intact donor glyph on the same scan."""
    return spectral_doc.glyph_donor_repair(
        image_path,
        output_path,
        donor_box=donor_box,
        target_pos=target_pos,
        ink_darkness_thresh=ink_darkness_thresh,
        opacity=opacity,
        auto_align_radius=auto_align_radius,
    )


@mcp.tool()
def gmic_filter(input_path: str, commands: list[str], output_path: str) -> dict[str, Any]:
    """Execute a G'MIC scientific filter chain safely (shell=False)."""
    return engines_cli.gmic_run(input_path, commands, output_path)


@mcp.tool()
def magick_pipeline(args: list[str]) -> dict[str, Any]:
    """Run ImageMagick 7 Q16-HDRI with explicit safe argument list (zero shell injection)."""
    return engines_cli.magick_run(args)


@mcp.tool()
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
    """Fast 16-bit / gigapixel libvips pipeline (Lanczos3, ICC/CMYK color management, sharpening, DPI)."""
    return engines_cli.vips_process(
        input_path,
        output_path,
        resize_scale=resize_scale,
        sharpen_sigma=sharpen_sigma,
        icc_output_profile=icc_output_profile,
        colorspace=colorspace,
        bit_depth_16=bit_depth_16,
        dpi=dpi,
    )


@mcp.tool()
def exiftool_metadata(image_path: str, args: list[str] | None = None) -> dict[str, Any]:
    """Read, copy, or edit EXIF/IPTC/XMP/ICC metadata via ExifTool."""
    return engines_cli.exiftool_op(image_path, args=args)


@mcp.tool()
def inkscape_cli(args: list[str]) -> dict[str, Any]:
    """Run headless Inkscape CLI operations (SVG/PDF/EPS/PNG export, tracing, layout)."""
    return engines_cli.inkscape_op(args)


@mcp.tool()
def raw_develop(
    raw_path: str,
    output_path: str,
    use_camera_wb: bool = True,
    output_bps: int = 16,
    no_auto_bright: bool = False,
) -> dict[str, Any]:
    """Develop camera RAW/DNG/CR2/NEF/ARW into 16-bit lossless TIFF/PNG via RawPy."""
    return engines_cli.raw_develop(
        raw_path, output_path, use_camera_wb=use_camera_wb, output_bps=output_bps, no_auto_bright=no_auto_bright
    )


@mcp.tool()
def pdf_rasterize(pdf_path: str, output_dir: str, dpi: int = 300, pages: list[int] | None = None) -> dict[str, Any]:
    """Render PDF pages to high-DPI PNGs via PyMuPDF."""
    return engines_cli.pdf_rasterize(pdf_path, output_dir, dpi=dpi, pages=pages)


@mcp.tool()
def pdf_build_archival(image_paths: list[str], output_pdf: str, dpi: float = 600.0) -> dict[str, Any]:
    """Build exact-physical-scale lossless archival PDF from high-DPI images."""
    return engines_cli.images_to_archival_pdf(image_paths, output_pdf, dpi=dpi)


@mcp.tool()
def cv_filter_chain(image_path: str, output_path: str, operations: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply composable OpenCV/skimage filters (bilateral, nlmeans, unsharp, clahe_lab, levels, white_balance_grayworld, richardson_lucy, deskew, resize, crop, median)."""
    return cv_color.cv_filter_chain(image_path, output_path, operations=operations)


@mcp.tool()
def psd_inspect(psd_path: str, extract_dir: str | None = None) -> dict[str, Any]:
    """Inspect and optionally extract all layers of a Photoshop PSD/PSB file."""
    return cv_color.psd_inspect_extract(psd_path, extract_dir=extract_dir)


@mcp.tool()
def psd_build_multilayer(
    layers: list[dict[str, Any]],
    output_psd: str,
    width: int | None = None,
    height: int | None = None,
    depth: int = 8,
) -> dict[str, Any]:
    """Assemble a native Adobe Photoshop multi-layer .PSD (8-bit or 16-bit) with named layers, blend modes, and alpha channels."""
    return cv_color.psd_build_multilayer(layers, output_psd, width=width, height=height, depth=depth)


@mcp.tool()
def vectorize_svg(
    image_path: str,
    output_svg: str,
    colormode: str = "color",
    filter_speckle: int = 4,
    color_precision: int = 6,
    layer_difference: int = 16,
    mode: str = "spline",
) -> dict[str, Any]:
    """Convert raster image to clean scalable SVG using Rust VTracer."""
    return cv_color.vectorize_raster(
        image_path,
        output_svg,
        colormode=colormode,
        filter_speckle=filter_speckle,
        color_precision=color_precision,
        layer_difference=layer_difference,
        mode=mode,
    )


@mcp.tool()
def ocr_read(image_path: str, engine: str = "rapidocr", lang: str = "eng") -> dict[str, Any]:
    """Extract text and bounding boxes using RapidOCR ONNX or Tesseract."""
    return cv_color.ocr_document(image_path, engine=engine, lang=lang)


@mcp.tool()
def ai_lama_inpaint(
    image_path: str,
    mask_path: str,
    output_path: str,
    pad_px: int = 128,
    max_crop_side: int = 1024,
    feather_px: int = 3,
) -> dict[str, Any]:
    """LaMa ONNX Fourier-convolution inpainting strictly inside masked defect zones."""
    return ai_neural.ai_lama_inpaint(
        image_path, mask_path, output_path, pad_px=pad_px, max_crop_side=max_crop_side, feather_px=feather_px
    )


@mcp.tool()
def ai_spandrel_restore(
    image_path: str,
    model_name_or_path: str,
    output_path: str,
    tile_size: int = 256,
    tile_overlap: int = 32,
) -> dict[str, Any]:
    """Run any Spandrel-compatible neural restoration/upscaling model with smooth Hanning tile blending."""
    return ai_neural.ai_spandrel_restore(
        image_path, model_name_or_path, output_path, tile_size=tile_size, tile_overlap=tile_overlap
    )


@mcp.tool()
def ai_segment(
    image_path: str,
    output_path: str,
    model_name: str = "birefnet-general",
    only_mask: bool = False,
) -> dict[str, Any]:
    """Precision foreground segmentation / alpha matting using BiRefNet or rembg ONNX models."""
    return ai_neural.ai_segment(image_path, output_path, model_name=model_name, only_mask=only_mask)


@mcp.tool()
def ai_face_restore(
    face_image_path: str,
    output_path: str,
    fidelity_weight: float = 0.90,
) -> dict[str, Any]:
    """Fidelity-locked CodeFormer portrait restoration."""
    return ai_neural.ai_face_codeformer(face_image_path, output_path, fidelity_weight=fidelity_weight)


@mcp.tool()
def cloud_gpu_burst(
    model_version: str,
    inputs: dict[str, Any],
    output_path: str,
    allow_generative: bool = False,
) -> dict[str, Any]:
    """Optional cloud GPU burst via Replicate API (explicit allow_generative=True required)."""
    return ai_neural.cloud_replicate_run(
        model_version, inputs, output_path, allow_generative=allow_generative
    )


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
