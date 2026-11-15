"""Download voice models once while online; the agent then runs fully offline.

- Vosk small English model (~40 MB) for speech-to-text
- Piper en_US-lessac-medium voice (~63 MB) for text-to-speech

Usage:
    python scripts/download_voice_models.py
"""

from __future__ import annotations

import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

VOSK_URL = "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
VOSK_ZIP = MODELS / "vosk-model-small-en-us-0.15.zip"
VOSK_DIR = MODELS / "vosk"

PIPER_VOICE = "en_US-lessac-medium"
PIPER_BASE = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
    "en/en_US/lessac/medium"
)
PIPER_DIR = MODELS / "piper" / PIPER_VOICE


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.rename(dest)


def install_vosk() -> None:
    if VOSK_DIR.is_dir():
        print(f"[skip] Vosk model already present: {VOSK_DIR}")
        return
    _download(VOSK_URL, VOSK_ZIP)
    print(f"Extracting {VOSK_ZIP.name} ...")
    inner = "vosk-model-small-en-us-0.15"
    with zipfile.ZipFile(VOSK_ZIP) as zf:
        zf.extractall(MODELS)
    (MODELS / inner).rename(VOSK_DIR)
    VOSK_ZIP.unlink(missing_ok=True)
    print(f"[ok] Vosk model installed at {VOSK_DIR}")


def install_piper() -> None:
    if (PIPER_DIR / f"{PIPER_VOICE}.onnx").is_file():
        print(f"[skip] Piper voice already present: {PIPER_DIR}")
        return
    PIPER_DIR.mkdir(parents=True, exist_ok=True)
    for filename in (f"{PIPER_VOICE}.onnx", f"{PIPER_VOICE}.onnx.json"):
        _download(f"{PIPER_BASE}/{filename}?download=true", PIPER_DIR / filename)
    print(f"[ok] Piper voice installed at {PIPER_DIR}")


def main() -> int:
    MODELS.mkdir(exist_ok=True)
    try:
        install_vosk()
    except Exception as exc:  # noqa: BLE001 - report and continue
        print(f"[fail] Vosk download failed: {exc}", file=sys.stderr)
        result_vosk = False
    else:
        result_vosk = True

    try:
        install_piper()
    except Exception as exc:  # noqa: BLE001
        print(f"[fail] Piper download failed: {exc}", file=sys.stderr)
        result_piper = False
    else:
        result_piper = True

    if result_vosk and result_piper:
        print("All voice models ready.")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
