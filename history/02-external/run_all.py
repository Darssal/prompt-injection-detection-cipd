"""Re-run the transfer study, same-domain controls, plot and numerical checks."""
from pathlib import Path
import subprocess
import sys


from paths import upstream


if __name__ == "__main__":
    upstream()
    root = Path(__file__).resolve().parent
    for script in ("prepare_inputs.py", "evaluate_external.py",
                   "shuangsuo_control.py", "plot_results.py"):
        print(f"Running {script}", flush=True)
        subprocess.run([sys.executable, "-X", "utf8", "-B", "-u", str(root / script)], cwd=root, check=True)
    subprocess.run([sys.executable, "-X", "utf8", "-B", "verify.py", "reproduced"], cwd=root, check=True)
