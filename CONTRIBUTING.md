# Contributing to image-forensic-mcp

Contributions of deterministic restoration algorithms, spectral unmixing models, format adapters, and benchmark tests are welcome!

## Development Setup

```bash
git clone https://github.com/litvinleonid-alt/image-forensic-mcp.git
cd image-forensic-mcp
pip install -e ".[dev]"
pytest
```

## Guidelines

- Keep core dependencies light so `pip install image-forensic-mcp` installs cleanly on Linux, macOS, and Windows.
- Always invoke external CLI tools with `shell=False` and explicit argument lists.
- Never silently invoke generative cloud models; keep opt-in guards (`allow_generative=True`).
- Include deterministic synthetic-image tests for new tools.
