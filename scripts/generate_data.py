#!/usr/bin/env python3
"""Generate synthetic school datasets for EquiLearn."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from equilearn.data_gen import generate_all_schools

if __name__ == "__main__":
    generate_all_schools(output_dir="data", n_samples=700)
