#!/usr/bin/env python3
"""Launch the EquiLearn Client Portal (institution-side)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from equilearn.client_portal.app import app

if __name__ == "__main__":
    print("\n  EquiLearn Client Portal → http://localhost:5051\n")
    app.run(debug=True, port=5051)
