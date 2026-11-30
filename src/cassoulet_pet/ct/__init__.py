"""CT simulation (optional extra: needs a CUDA GPU, CuPy, ASTRA Toolbox, SpekPy and xraylib)."""

from .materials import MATERIALS, label_table_from_names, material_for, materials_json
from .simulator import simulate_ct
