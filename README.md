# image-forensic-mcp

[![CI](https://github.com/litvinleonid-alt/image-forensic-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/litvinleonid-alt/image-forensic-mcp/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/image-forensic-mcp.svg)](https://pypi.org/project/image-forensic-mcp/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![MCP Server](https://img.shields.io/badge/MCP-FastMCP%2025%20Tools-blueviolet.svg)](https://modelcontextprotocol.io/)
[![Glama MCP](https://glama.ai/mcp/servers/litvinleonid-alt/image-forensic-mcp/badges/score.svg)](https://glama.ai/mcp/servers/litvinleonid-alt/image-forensic-mcp)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Local **Model Context Protocol (MCP)** server providing **25 deterministic scientific imaging, forensic inspection, archival document restoration, and optional hybrid neural/CLI tools** for AI coding and research agents (Codex, Claude Desktop, Cursor, Antigravity, etc.).

Unlike generative image wrappers that silently hallucinate details, `image-forensic-mcp` prioritizes **verifiable, mathematically grounded, pixel-audited pipelines** with quantitative SSIM/PSNR diff auditing and strict non-generative defaults.

## Key Tool Groups (25 MCP Tools)

| Category | Tools | Algorithms & Backends |
|---|---|---|
| **Forensic Inspection & Audit** | `img_capabilities`, `img_inspect`, `img_batch_inspect`, `img_fft_analyze`, `img_diff_audit`, `img_comparison_grid` | Immerkaer/MAD noise sigma, Laplacian sharpness, multi-page batch QA summary, 2D Hanning-windowed FFT periodicity peak finder, SSIM/PSNR diff heatmaps, 1:1 ROI comparison grids, ExifTool metadata |
| **Spectral Archival Restoration** | `doc_shading_flatten`, `doc_ink_unmix`, `doc_periodic_reconstruct`, `doc_glyph_donor_repair` | Intrinsic reflectance-shading separation ($I = S \cdot R$), Beer-Lambert Optical Density color unmixing via vectorized NNLS, phase-locked periodic lattice tiling, darken-only donor glyph repair |
| **Composable CV & Formats** | `cv_filter_chain`, `psd_inspect`, `psd_build_multilayer`, `vectorize_svg`, `ocr_read` | Bilateral, NL-Means, Unsharp, LAB CLAHE, Richardson-Lucy deconvolution, Gray-World WB, multi-layer 8/16-bit `.psd`, Rust VTracer SVG, RapidOCR / Tesseract |
| **Safe CLI Engines (`shell=False`)** | `gmic_filter`, `magick_pipeline`, `vips_process`, `exiftool_metadata`, `inkscape_cli`, `raw_develop`, `pdf_rasterize`, `pdf_build_archival` | Zero-shell-injection wrappers for G'MIC (500+ filters), ImageMagick 7 Q16-HDRI, 16-bit/gigapixel libvips, ExifTool, Inkscape, RawPy, PyMuPDF archival exact-DPI PDF |
| **Optional Local/Hybrid Neural** | `ai_lama_inpaint`, `ai_spandrel_restore`, `ai_segment`, `ai_face_restore`, `cloud_gpu_burst` | Auto-tiled LaMa ONNX CPU inpainting, universal Spandrel runner (SwinIR/Real-ESRGAN/NAFNet/HAT), BiRefNet/rembg alpha matting, fidelity-locked CodeFormer, opt-in Replicate API |

## Installation

Core installation (all forensic, FFT, spectral Beer-Lambert, and OpenCV tools work immediately):

```bash
pip install image-forensic-mcp
```

With optional extras:

```bash
pip install "image-forensic-mcp[pdf,psd,ocr,vector,raw]"
# Optional neural backends:
pip install "image-forensic-mcp[neural]"
```

From source:

```bash
git clone https://github.com/litvinleonid-alt/image-forensic-mcp.git
cd image-forensic-mcp
pip install -e ".[dev]"
pytest
```

## MCP Client Configuration

Add to your MCP client config (Codex CLI, Claude Desktop, Cursor, etc.):

```json
{
  "mcpServers": {
    "image-forensic-mcp": {
      "command": "image-forensic-mcp",
      "env": {
        "IMAGE_MCP_BIN_DIR": "/path/to/optional/cli/binaries",
        "IMAGE_MCP_MODELS_DIR": "/path/to/optional/onnx_and_pth_models"
      }
    }
  }
}
```

Or run directly via Python:

```bash
python -m image_forensic_mcp.server
```

## Environment Variables

| Variable | Purpose |
|---|---|
| `IMAGE_MCP_BIN_DIR` | Optional directory scanned for portable CLI binaries (`magick`, `vips`, `gmic`, `exiftool`, `inkscape`, `tesseract`) before falling back to `PATH` |
| `IMAGE_MCP_MANIFEST` | Optional JSON file mapping binary names to explicit executable paths |
| `IMAGE_MCP_MODELS_DIR` | One or more directories (separated by OS path separator) containing `.onnx`, `.pth`, `.safetensors` weights |
| `REPLICATE_API_TOKEN` | Optional API token used **only** when `cloud_gpu_burst(..., allow_generative=True)` is explicitly called |

## Architecture

```text
src/image_forensic_mcp/
├── __init__.py       # Package version & exports
├── config.py         # Cross-platform binary & model discovery via env/PATH
├── forensic.py       # Image inspection, MAD noise, 2D FFT periodicity, SSIM/PSNR diff audit, grids
├── spectral_doc.py   # Intrinsic shading flatten, Beer-Lambert OD NNLS ink unmixing, periodic & glyph repair
├── cv_color.py       # Composable OpenCV/skimage filter chains, PSD I/O, VTracer SVG, OCR
├── engines_cli.py    # Safe shell=False CLI adapters (G'MIC, ImageMagick, libvips, ExifTool, Inkscape, RawPy, PyMuPDF)
├── ai_neural.py      # Tiled LaMa ONNX, Spandrel, BiRefNet, CodeFormer, opt-in Replicate
└── server.py         # FastMCP server exposing all 24 tools
```

## MCP Registry & Online Inspection

- Official MCP Registry metadata: [`server.json`](server.json)
- Smithery manifest: [`smithery.yaml`](smithery.yaml)
- Glama listing: [image-forensic-mcp on Glama](https://glama.ai/mcp/servers/litvinleonid-alt/image-forensic-mcp) — browse the server's 25 tools, inspect quality scores, or test via [MCP Inspector](https://glama.ai/mcp/inspector).

## Contributing

Contributions, new deterministic restoration algorithms, and benchmark test cases are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## License

MIT — see [LICENSE](LICENSE).
