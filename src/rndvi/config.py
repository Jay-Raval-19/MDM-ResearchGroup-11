import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("RNDVI_DATA", Path.home() / "rndvi-data"))
RUNS_DIR = REPO_ROOT / "runs"

if os.environ.get("RNDVI_GPU_FRACTION"):
    import torch
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(os.environ["RNDVI_GPU_FRACTION"]))

THRESHOLDS = {
    "direction": 0.90,
    "ratio_residual": 0.05,
    "margin": 0.10,
    "magnitude": 0.10,
}
