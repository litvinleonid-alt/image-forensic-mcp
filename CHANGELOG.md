# Changelog

## [1.1.0] - 2026-12-31

### Added
- `img_batch_inspect` MCP tool and `forensic.batch_inspect()` for multi-page archival QA summaries (mean/min sharpness, noise sigma, optional FFT peaks).
- MCP Registry metadata (`server.json`), Smithery configuration (`smithery.yaml`), and Glama ownership manifest (`glama.json`).
- Synthetic 16-bit TIFF (`uint16`) round-trip inspection test coverage in CI.

### Changed
- Migrated `pyproject.toml` license metadata to PEP 639 (`license = "MIT"`).

## [1.0.0] - 2026-12-31

### Added
- FastMCP server exposing 24 deterministic imaging, forensic inspection, spectral archival restoration, CLI engine, and optional neural tools.
- 2D FFT periodicity peak finder, Immerkaer/MAD noise estimator, SSIM/PSNR diff audit + heatmaps + 1:1 ROI comparison grids.
- Beer-Lambert Optical Density color unmixing (vectorized NNLS) and intrinsic reflectance-shading flattening.
- Phase-locked periodic lattice reconstruction and darken-only donor glyph repair.
- Cross-platform environment-driven discovery (`IMAGE_MCP_BIN_DIR`, `IMAGE_MCP_MODELS_DIR`, `IMAGE_MCP_MANIFEST`, `REPLICATE_API_TOKEN`).
- End-to-end `pytest` test suite on synthetic test images and GitHub Actions CI matrix.
