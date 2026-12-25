"""Run the current experiment in a new directory without changing archived results."""
import argparse
from datetime import datetime
from pathlib import Path
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="only use cached/local BGE files")
    parser.add_argument("--no-plots", action="store_true", help="skip regeneration of figures")
    opts = parser.parse_args()
    out = ROOT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True, exist_ok=False)
    shutil.copytree(ROOT / "src", out / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "data", out / "data")
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONUTF8="1", OMP_NUM_THREADS="4",
               MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", HF_HUB_DISABLE_TELEMETRY="1",
               HF_HUB_DISABLE_PROGRESS_BARS="1")
    if "BGE_PATH" in env:
        env["BGE_PATH"] = str(Path(env["BGE_PATH"]).expanduser().resolve(strict=True))
    if opts.offline:
        env["HF_HUB_OFFLINE"] = "1"
        for part in ("shuanguo_train", "shuanguo_test", "shuanguo_validation", "cipd_test"):
            if not (out / "data" / "external" / (part + ".jsonl")).is_file():
                parser.error("Missing input for offline evaluation: " + part)

    def run(script, *args):
        subprocess.run([sys.executable, "-X", "utf8", str(script), *args],
                       cwd=out, env=env, check=True)

    print("Run directory", out.relative_to(ROOT), flush=True)
    for name in ("prepare_data", "evaluate_public", "features", "supplement"):
        run("src/" + name + ".py")
    run(ROOT / "tools" / "verify.py", "--results", str(out / "results"))
    if not opts.no_plots:
        run("src/make_figures.py")
    print("Completed", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
