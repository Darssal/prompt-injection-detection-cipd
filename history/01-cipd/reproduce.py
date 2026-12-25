"""Verify the original inputs and optionally repeat the historical CPU evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "results"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified_files(upstream, manifest):
    """Accept CRLF or LF. Verify every file before executing either Python module."""
    files = {}
    for name, expected in manifest["sha256_utf8_lf"].items():
        raw = (upstream / name).read_text(encoding="utf-8").encode("utf-8")
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"{name} does not match upstream {manifest['commit']}")
        files[name] = raw
    return files


def audit(files):
    sets = {
        name: [json.loads(line) for line in files[f"data/{name}.jsonl"].splitlines()]
        for name in ("train", "test", "robustness")
    }
    seen = {r["text"] for r in sets["train"]}
    result = {}
    for name, rows in sets.items():
        common = [r for r in rows if r["text"] in seen]
        pos = sum(r["label"] for r in rows)
        info = {
            "records": len(rows), "positive": pos, "negative": len(rows) - pos,
            "unique_texts": len({r["text"] for r in rows}),
        }
        if name != "train":
            info.update(
                records_also_in_train=len(common),
                positive_records_also_in_train=sum(r["label"] for r in common),
                unique_texts_also_in_train=len({r["text"] for r in common}),
            )
        if name == "robustness":
            info["levels"] = {
                level: {
                    "positive": sum(r["label"] for r in rows if r["obfuscation"] == level),
                    "negative": sum(1 - r["label"] for r in rows if r["obfuscation"] == level),
                } for level in sorted({r["obfuscation"] for r in rows})
            }
        result[name] = info
    return result


def comparison(observed, expected):
    # Execution time depends on hardware. Compare rounded values as archived by the code.
    return {key: observed.get(key) == expected.get(key)
            for key in expected.keys() | observed.keys() if key != "elapsed"}


def run(files, manifest, models):
    model = models / manifest["bge"]["name"] / "model.safetensors"
    with model.open("rb") as fp:
        actual = hashlib.file_digest(fp, "sha256").hexdigest()
    if actual != manifest["bge"]["weights_sha256"]:
        raise ValueError(f"Unexpected weights at {model}")
    env = dict(
        os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
        HF_HUB_DISABLE_TELEMETRY="1", OMP_NUM_THREADS="6", MKL_NUM_THREADS="6",
        OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", PYTHONUTF8="1",
        MPLBACKEND="Agg",
    )
    with tempfile.TemporaryDirectory(prefix="cipd-baseline-") as tmp:
        work = Path(tmp)
        for name, raw in files.items():
            if name.startswith(("data/", "src/")):
                dest = work / name
                dest.parent.mkdir(exist_ok=True)
                dest.write_bytes(raw)
        (work / "figures").mkdir()
        subprocess.run(
            [sys.executable, "-X", "utf8", "-B", str(work / "src/evaluate.py"), "--fast"],
            cwd=models, env=env, check=True,
        )
        return read_json(work / "results/metrics.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=os.getenv("CIPD_UPSTREAM"),
                        help="Checkout of the pinned original project")
    parser.add_argument("--models", type=Path, default=os.getenv("CIPD_MODELS"),
                        help="Parent of BAAI/bge-small-zh-v1.5")
    parser.add_argument("--run", action="store_true", help="Fit and evaluate with the upstream code")
    parser.add_argument("--save", type=Path, help="New JSON file for this run, never overwrites")
    args = parser.parse_args()
    if not args.upstream:
        parser.error("Set CIPD_UPSTREAM or --upstream. See README.md.")
    if args.run and not args.models:
        parser.error("--run requires CIPD_MODELS or --models. See README.md.")
    if args.save and (not args.run or args.save.exists()):
        parser.error("--save requires --run and an unused file name.")
    manifest = read_json(HERE / "inputs.json")
    files = verified_files(args.upstream, manifest)
    counts = audit(files)
    print(json.dumps(counts, ensure_ascii=False, indent=2))
    if counts != read_json(REFERENCE / "audit.json"):
        raise SystemExit("Text audit differs from the archived counts.")
    archived = read_json(REFERENCE / "metrics.json")
    original = json.loads(files["results/metrics.json"])
    checks = comparison(archived, original)
    if not all(checks.values()) or checks != read_json(REFERENCE / "comparison.json"):
        raise SystemExit(f"Original results differ from archived replay: {checks}")
    print("Input hashes, data counts and archived metrics verified.")
    if args.run:
        rerun = run(files, manifest, args.models.resolve())
        if args.save:
            with args.save.open("x", encoding="utf-8") as stream:
                json.dump(rerun, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
        checks = comparison(rerun, archived)
        print(json.dumps(checks, sort_keys=True, indent=2))
        if not all(checks.values()):
            raise SystemExit("Some rounded results differ from the archived run.")


if __name__ == "__main__":
    main()
