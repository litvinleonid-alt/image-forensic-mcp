"""End-to-end tests for image-forensic-mcp using synthetic archival/periodic test images."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from image_forensic_mcp import ai_neural, config, cv_color, forensic, server, spectral_doc


def _make_synthetic_periodic_scan(path: Path, size: tuple[int, int] = (256, 256)) -> Path:
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Warm archival paper with uneven shading + periodic 16px lattice in R-B channel
    shading = 0.72 + 0.25 * (xx / w)
    lattice = 0.5 + 0.5 * np.sin(2.0 * np.pi * xx / 16.0) * np.cos(2.0 * np.pi * yy / 16.0)
    r = np.clip((245.0 - 35.0 * lattice) * shading, 0, 255)
    g = np.clip((238.0 - 20.0 * lattice) * shading, 0, 255)
    b = np.clip((224.0 - 5.0 * lattice) * shading, 0, 255)
    arr = np.stack([r, g, b], axis=2).astype(np.uint8)
    im = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(im)
    # Blue ink stamp rectangle + dark black typography block
    draw.rectangle((40, 40, 95, 95), fill=(45, 70, 180))
    draw.rectangle((140, 140, 195, 195), fill=(25, 25, 25))
    im.save(path, dpi=(300.0, 300.0))
    return path


def test_inspect_image_metrics(tmp_path: Path) -> None:
    img_path = _make_synthetic_periodic_scan(tmp_path / "scan.png")
    info = forensic.inspect_image(str(img_path), include_exiftool=False)
    assert info["width"] == 256
    assert info["height"] == 256
    assert info["mode"] == "RGB"
    assert info["physical_mm"] == [21.67, 21.67]
    assert info["sharpness_laplacian_var"] > 0
    assert info["noise_sigma_mad"] >= 0


def test_fft_periodicity_detects_16px_lattice(tmp_path: Path) -> None:
    img_path = _make_synthetic_periodic_scan(tmp_path / "lattice.png")
    spec_path = tmp_path / "spectrum.png"
    res = forensic.fft_periodicity(str(img_path), channel_mode="r_minus_b", top_k=6, spectrum_out=str(spec_path))
    assert spec_path.exists()
    periods = [p["period_x_px"] for p in res["peaks"] if p["period_x_px"] is not None]
    assert any(abs(px - 16.0) < 0.6 for px in periods), f"Expected ~16px period, got {periods}"


def test_diff_audit_and_comparison_grid(tmp_path: Path) -> None:
    img_a = _make_synthetic_periodic_scan(tmp_path / "a.png")
    img_b = tmp_path / "b.png"
    with Image.open(img_a) as im:
        arr = np.asarray(im, dtype=np.uint8).copy()
    arr[10:60, 10:60] = 255
    Image.fromarray(arr).save(img_b)

    same = forensic.diff_audit(str(img_a), str(img_a))
    assert same["ssim"] == 1.0
    assert same["mean_abs_diff"] == 0.0

    hm = tmp_path / "heatmap.png"
    sbs = tmp_path / "side_by_side.png"
    diff = forensic.diff_audit(str(img_a), str(img_b), heatmap_out=str(hm), side_by_side_out=str(sbs))
    assert diff["ssim"] < 0.99
    assert diff["pct_pixels_diff_gt20"] > 0.0
    assert hm.exists() and sbs.exists()

    grid_out = tmp_path / "grid.png"
    grid = forensic.make_comparison_grid(
        str(img_a), str(img_b), crops={"top_left": [0, 0, 96, 96], "center": [80, 80, 176, 176]}, output_path=str(grid_out)
    )
    assert grid_out.exists()
    assert grid["num_crops"] == 2


def test_shading_flatten_reduces_illumination_gradient(tmp_path: Path) -> None:
    img_path = _make_synthetic_periodic_scan(tmp_path / "uneven.png")
    out_path = tmp_path / "flat.png"
    res = spectral_doc.shading_flatten(str(img_path), str(out_path), method="morph_bg", bg_sigma=25.0, crease_sigma=9.0)
    assert Path(res["output_path"]).exists()

    before = np.asarray(Image.open(img_path), dtype=np.float32)
    after = np.asarray(Image.open(out_path), dtype=np.float32)
    # Bottom clean strip (y in [210, 250]) should have much lower horizontal luminance drift after flattening
    drift_before = abs(float(before[210:250, 210:250].mean()) - float(before[210:250, 5:45].mean()))
    drift_after = abs(float(after[210:250, 210:250].mean()) - float(after[210:250, 5:45].mean()))
    assert drift_after < drift_before


def test_beer_lambert_ink_unmix(tmp_path: Path) -> None:
    img_path = _make_synthetic_periodic_scan(tmp_path / "inks.png")
    out_dir = tmp_path / "layers"
    res = spectral_doc.ink_unmix_od(
        str(img_path),
        str(out_dir),
        paper_rgb=[240, 234, 222],
        ink_samples_rgb={"blue_stamp": [45, 70, 180], "black_text": [25, 25, 25]},
    )
    assert set(res["layers"].keys()) == {"blue_stamp", "black_text"}
    for info in res["layers"].values():
        assert Path(info["rgb_layer"]).exists()
        assert Path(info["density_map"]).exists()
        assert info["p99_density"] > 0


def test_periodic_reconstruct_and_glyph_donor_repair(tmp_path: Path) -> None:
    img_path = _make_synthetic_periodic_scan(tmp_path / "damaged.png")
    mask_path = tmp_path / "mask.png"
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[100:132, 100:132] = 255
    Image.fromarray(mask, mode="L").save(mask_path)

    rec_out = tmp_path / "reconstructed.png"
    rec = spectral_doc.periodic_pattern_reconstruct(
        str(img_path),
        str(mask_path),
        clean_tile_roi=[16, 192, 112, 240],
        output_path=str(rec_out),
        period_x=16,
        period_y=16,
        feather_px=5,
    )
    assert Path(rec["output_path"]).exists()
    assert rec["tile_period"] == [16, 16]
    assert rec["averaged_tiles"] >= 1

    glyph_out = tmp_path / "glyph_repaired.png"
    rep = spectral_doc.glyph_donor_repair(
        str(img_path),
        str(glyph_out),
        donor_box=[145, 145, 175, 175],
        target_pos=[10, 10],
        auto_align_radius=2,
    )
    assert Path(rep["output_path"]).exists()
    assert rep["size"] == [30, 30]


def test_cv_filter_chain_and_validation(tmp_path: Path) -> None:
    img_path = _make_synthetic_periodic_scan(tmp_path / "src.png")
    out_path = tmp_path / "filtered.png"
    res = cv_color.cv_filter_chain(
        str(img_path),
        str(out_path),
        operations=[
            {"op": "bilateral", "d": 5},
            {"op": "unsharp", "sigma": 1.0, "amount": 0.4},
            {"op": "clahe_lab", "clip_limit": 1.5},
            {"op": "levels", "in_black": 5, "in_white": 250, "gamma": 1.0},
            {"op": "white_balance_grayworld", "strength": 0.3},
            {"op": "median", "ksize": 3},
            {"op": "resize", "width": 128, "height": 128},
        ],
    )
    assert Path(res["output_path"]).exists()
    assert res["shape"] == [128, 128]
    assert len(res["applied"]) == 7

    with pytest.raises(ValueError, match="Unsupported cv op"):
        cv_color.cv_filter_chain(str(img_path), str(out_path), operations=[{"op": "nonexistent"}])


def test_config_and_generative_safety_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_model = tmp_path / "demo_upscaler.onnx"
    fake_model.write_bytes(b"fake")
    monkeypatch.setenv("IMAGE_MCP_MODELS_DIR", str(tmp_path))
    assert "demo_upscaler.onnx" in config.list_available_models()
    assert config.resolve_model_path("demo_upscaler") == fake_model

    with pytest.raises(PermissionError, match="allow_generative=True"):
        ai_neural.cloud_replicate_run("model:v1", {}, str(tmp_path / "out.png"), allow_generative=False)

    caps = server.img_capabilities.fn() if hasattr(server.img_capabilities, "fn") else server.img_capabilities()
    assert "binaries" in caps and "models" in caps


def test_batch_inspect_directory(tmp_path: Path) -> None:
    _make_synthetic_periodic_scan(tmp_path / "page_001.png")
    _make_synthetic_periodic_scan(tmp_path / "page_002.png")
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")

    summary = forensic.batch_inspect(str(tmp_path), pattern="page_*.png", include_exiftool=False, include_fft=True)
    assert summary["files_inspected"] == 2
    assert summary["files_failed"] == 0
    assert summary["mean_sharpness"] is not None and summary["mean_sharpness"] > 0
    assert summary["mean_noise_sigma"] is not None
    assert len(summary["items"][0]["fft_top_peaks"]) >= 1


def test_16bit_tiff_roundtrip_inspection(tmp_path: Path) -> None:
    grad_16 = np.linspace(0, 65535, 128 * 128, dtype=np.uint16).reshape(128, 128)
    tiff_path = tmp_path / "archival_16bit.tif"
    Image.fromarray(grad_16).save(tiff_path, dpi=(600.0, 600.0))

    info = forensic.inspect_image(str(tiff_path), include_exiftool=False)
    assert info["width"] == 128
    assert info["height"] == 128
    assert "16" in info["dtype"]
    assert info["channel_p95"][0] > 60000
    assert info["channel_p05"][0] < 5000
