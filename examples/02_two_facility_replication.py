"""Two-facility porous phantom: reproduce archived DMI 5R frame F1 bit for bit and compare with the archive.

Needs the reference inputs (template_inputs.npz, mu_truth.npy, lor_codes.npy, metric VOIs) and the archived
results. See docs/source/evidence/reproduction.md. This wraps scripts/reproduce_reference_scan.py.
"""

import runpy
import sys
from pathlib import Path

script = Path(__file__).resolve().parents[1] / "scripts" / "reproduce_reference_scan.py"
sys.argv = [str(script), *sys.argv[1:]]
runpy.run_path(str(script), run_name="__main__")
