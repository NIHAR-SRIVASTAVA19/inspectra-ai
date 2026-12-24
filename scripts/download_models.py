"""Download model files that are too large to commit (run once).

  docker compose run --rm --no-deps api python scripts/download_models.py

Piper voice (~63 MB) + SER model (~378 MB), saved in ./models. Files already there are kept.

Licences are recorded in docs/MODELS_AND_DATA.md.
"""
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPER_DIR = ROOT / "models" / "piper"
SER_DIR = ROOT / "models" / "ser"
SER_REPO = "Dpngtm/wav2vec2-emotion-recognition"
SER_FILES = ["config.json", "preprocessor_config.json", "model.safetensors"]
BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium"
FILES = ["en_US-lessac-medium.onnx", "en_US-lessac-medium.onnx.json"]


def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"already present: {dest.name}")
        return
    print(f"downloading {dest.name} ...", flush=True)
    partial = dest.with_name(dest.name + ".part")  # an interrupted download is never kept
    urllib.request.urlretrieve(url, partial)  # noqa: S310 - fixed https URL
    partial.replace(dest)
    print(f"  {dest.stat().st_size / 1e6:.1f} MB")


def warm_up_ocr() -> None:
    """RapidOCR downloads its models on first use; do it now so scanned PDFs work offline."""
    import numpy as np  # noqa: PLC0415
    from rapidocr import RapidOCR  # noqa: PLC0415

    RapidOCR(params={"Global.log_level": "warning"})(np.full((64, 64, 3), 255, np.uint8))


def main() -> int:
    PIPER_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        download(f"{BASE}/{name}", PIPER_DIR / name)
    SER_DIR.mkdir(parents=True, exist_ok=True)
    for name in SER_FILES:
        download(f"https://huggingface.co/{SER_REPO}/resolve/main/{name}", SER_DIR / name)
    print("OCR models (RapidOCR, ~31 MB)")
    warm_up_ocr()
    return 0


if __name__ == "__main__":
    sys.exit(main())
