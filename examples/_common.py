"""Small shared argument parser for the examples."""

import argparse
import json
from pathlib import Path


def parser(description, out):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--device", default="auto", help="auto | cuda | torch | torch-cpu | cpu")
    ap.add_argument("--scanner", default="dmi_5r", help="dmi_5r | omni_legend_32")
    ap.add_argument("--fast", action="store_true", help="small grid and few LORs (CPU try-out)")
    ap.add_argument("--out", default=out)
    return ap


def grid(args):
    """(shape, voxel_mm, n_lors) for the chosen speed."""
    if args.fast:
        return (64, 64, 30), (8.0, 8.0, 8.0), 200_000
    return (128, 128, 60), (4.0, 4.0, 4.0), 2_000_000


def save_json(out, name, data):
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / name).write_text(json.dumps(data, indent=2, default=float))
    print(json.dumps(data, indent=2, default=float))
