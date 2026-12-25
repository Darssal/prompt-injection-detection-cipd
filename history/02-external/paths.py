"""Locate local inputs without copying the separate CIPD repository."""
from hashlib import sha256
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "reproduced"
CACHE = Path(os.environ.get("CIPD_EXTERNAL_CACHE") or ROOT / ".cache").expanduser().resolve()
COMMIT = "530e9657d3a401190debf8f0743ef4884b3147cc"
# The upstream checkout can use either LF or CRLF. Check normalized file content.
SHA256_LF = {
    "src/methods.py": "802869bcca4a7aa27a2008e53415f574dd339bf46ecbff9cc2c601f4ddc7daff",
    "data/train.jsonl": "433cf22e7e4f2ec52a43e199c9429dc8cbecd8d55f9ed645792a0a9b4417d0d7",
    "data/test.jsonl": "1320cd25c35562c85ca1c3a6f5661b7ef5bc11dcd678ea92af20de5a83cce9ff",
    "results/metrics.json": "ef751269275a46654aa0f123d19c8ce24b6ce04607cdaf316f12fb382acb58ff",
}


def upstream():
    location = os.getenv("CIPD_UPSTREAM")
    if not location:
        raise SystemExit("Set CIPD_UPSTREAM to the pinned upstream checkout. See README.md.")
    folder = Path(location).expanduser().resolve()
    for name, expected in SHA256_LF.items():
        src = folder / name
        if not src.is_file():
            raise SystemExit(f"Missing {name} in CIPD_UPSTREAM")
        if sha256(src.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise SystemExit(f"Unexpected {name}. Use the upstream revision {COMMIT}.")
    return folder


def cpu_settings():
    return dict(
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_DISABLE_TELEMETRY="1",
        OMP_NUM_THREADS="6", MKL_NUM_THREADS="6", OPENBLAS_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false", PYTHONUTF8="1", MPLBACKEND="Agg",
    )
