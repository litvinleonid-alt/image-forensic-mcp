# Changelog

## [1.0.0] - 2026-12-31

### Added
- FastMCP server exposing 24 deterministic imaging, forensic inspection, spectral archival restoration, CLI engine, and optional neural tools.
- 2D FFT periodicity peak finder, Immerkaer/MAD noise estimator, SSIM/PSNR diff audit + heatmaps + 1:1 ROI comparison grids.
- Beer-Lambert Optical Density color unmixing (vectorized NNLS) and intrinsic reflectance-shading flattening.
- Phase-locked periodic lattice reconstruction and darken-only donor glyph repair.
- Cross-platform environment-driven discovery (`IMAGE_MCP_BIN_DIR`, `IMAGE_MCP_MODELS_DIR`, `IMAGE_MCP_MANIFEST`, `REPLICATE_API_TOKEN`).
- End-to-end `pytest` test suite on synthetic test images and GitHub Actions CI matrix.
