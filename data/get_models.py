import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rndvi.config import DATA_ROOT

REPOS = {
    "tiny-tl": "Prithvi-EO-2.0-tiny-TL",
    "100m-tl": "Prithvi-EO-2.0-100M-TL",
    "300m-tl": "Prithvi-EO-2.0-300M-TL",
    "300m": "Prithvi-EO-2.0-300M",
    "600m-tl": "Prithvi-EO-2.0-600M-TL",
    "600m": "Prithvi-EO-2.0-600M",
}


def main():
    from huggingface_hub import snapshot_download

    ap = argparse.ArgumentParser(description="Download Prithvi-EO-2.0 checkpoints into DATA_ROOT/models.")
    ap.add_argument("variants", nargs="*", choices=list(REPOS), default=[])
    wanted = ap.parse_args().variants or list(REPOS)
    for variant in wanted:
        snapshot_download(f"ibm-nasa-geospatial/{REPOS[variant]}", local_dir=DATA_ROOT / "models" / variant,
                          allow_patterns=["*.pt", "*.py", "config.json"])
        print("downloaded", variant, flush=True)


if __name__ == "__main__":
    main()
