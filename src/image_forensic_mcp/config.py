"""Cross-platform binary, manifest, and local model discovery."""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

_VIPS_DLL_REGISTERED = False


def get_bin_dirs() -> list[Path]:
    raw = os.environ.get("IMAGE_MCP_BIN_DIR", "")
    return [Path(p) for p in raw.split(os.pathsep) if p.strip()]


def get_model_dirs() -> list[Path]:
    raw = os.environ.get("IMAGE_MCP_MODELS_DIR", "")
    return [Path(p) for p in raw.split(os.pathsep) if p.strip()]


def load_manifest() -> dict[str, str]:
    manifest_env = os.environ.get("IMAGE_MCP_MANIFEST", "")
    if not manifest_env:
        return {}
    mp = Path(manifest_env)
    if mp.exists():
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items()}
        except Exception:
            return {}
    return {}


def find_binary(name: str) -> str | None:
    manifest = load_manifest()
    p = manifest.get(name)
    if p and not p.startswith("ERROR:") and Path(p).exists():
        return p

    is_win = sys.platform == "win32"
    exe_names = {
        "magick": "magick.exe" if is_win else "magick",
        "vips": "vips.exe" if is_win else "vips",
        "gmic": "gmic.exe" if is_win else "gmic",
        "exiftool": "exiftool.exe" if is_win else "exiftool",
        "inkscape": "inkscape.exe" if is_win else "inkscape",
        "ffmpeg": "ffmpeg.exe" if is_win else "ffmpeg",
        "tesseract": "tesseract.exe" if is_win else "tesseract",
        "pdftoppm": "pdftoppm.exe" if is_win else "pdftoppm",
        "gs": "gswin64c.exe" if is_win else "gs",
        "upscayl": "upscayl-bin.exe" if is_win else "upscayl-bin",
    }
    target = exe_names.get(name, f"{name}.exe" if is_win else name)

    for bdir in get_bin_dirs():
        if bdir.exists():
            hits = list(bdir.rglob(target))
            if hits:
                return str(hits[0])

    return shutil.which(name) or shutil.which(target)


def ensure_vips_dll_path() -> bool:
    global _VIPS_DLL_REGISTERED
    if _VIPS_DLL_REGISTERED:
        return True
    vips_exe = find_binary("vips")
    if not vips_exe:
        return False
    vips_bin = str(Path(vips_exe).parent)
    if vips_bin not in os.environ.get("PATH", ""):
        os.environ["PATH"] = vips_bin + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(vips_bin)
        except Exception:
            pass
    _VIPS_DLL_REGISTERED = True
    return True


def list_available_models() -> dict[str, str]:
    found: dict[str, str] = {}
    for d in get_model_dirs():
        if not d.exists():
            continue
        for ext in ("*.pth", "*.pt", "*.safetensors", "*.onnx", "*.pkl", "*.ckpt"):
            for fp in d.glob(ext):
                if fp.name not in found:
                    found[fp.name] = str(fp)
    return found


def resolve_model_path(model_name_or_path: str) -> Path:
    p = Path(model_name_or_path)
    if p.exists():
        return p
    models = list_available_models()
    if model_name_or_path in models:
        return Path(models[model_name_or_path])
    low = model_name_or_path.lower()
    for k, v in models.items():
        if low in k.lower():
            return Path(v)
    raise FileNotFoundError(
        f"Model '{model_name_or_path}' not found. Set IMAGE_MCP_MODELS_DIR or pass an explicit path. "
        f"Available: {sorted(models.keys())}"
    )


def ensure_parent(path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
