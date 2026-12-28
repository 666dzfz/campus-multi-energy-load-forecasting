"""Rebuild ASU comparison files from the hourly inputs and fixed blend settings."""
import os
import subprocess
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import sys
from pathlib import Path

steps = [
    "verify_asu.py --inputs",
    "run_paper_multihorizon_batch.py --datasets main --suite fast",
    "run_four_horizon_leadweather_robust_frozen_validation.py",
    "run_h24_conservative_lead_validation.py",
    "run_h48_h72_h96_conservative_lead_validation.py",
    "run_paper_four_horizon_ablation_20261024.py --check-only",
    "run_same_weather_nlinear.py --check-only",
]
if __name__ == "__main__":
    for step in steps:
        print(step, flush=True)
        subprocess.check_call([sys.executable, "-c",
            "import torch,sys,runpy;sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name='__main__')"] + step.split(),
            cwd=str(Path(__file__).resolve().parent))
