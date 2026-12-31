# Security Policy

## Reporting a Vulnerability

Please report security vulnerabilities privately via GitHub Security Advisories on this repository.

## Security Design Principles

- All external CLI integrations (`gmic`, `magick`, `vips`, `exiftool`, `inkscape`, `tesseract`) use `subprocess.run(..., shell=False)` with explicit argument vectors to prevent shell injection.
- Cloud generative API access (`cloud_gpu_burst`) is disabled by default unless `allow_generative=True` and `REPLICATE_API_TOKEN` are explicitly provided.
