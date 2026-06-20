#!/usr/bin/env python3
"""Run the EquiLearn federated learning simulation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from equilearn.federated import run_federation

if __name__ == "__main__":
    run_federation(data_dir="data", model_dir="models", rounds=5)
