#!/usr/bin/env python3
"""Launch the EquiLearn Flask dashboard."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from equilearn.dashboard.app import app

if __name__ == "__main__":
    print("\n  EquiLearn Dashboard → http://localhost:5050\n")
    app.run(debug=True, port=5050)
