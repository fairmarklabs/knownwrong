"""python -I -m unittest discover -s tests puts tests/ on sys.path, not the folder above it; add that folder so knownwrong imports."""
import os
import sys

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAYER not in sys.path:
    sys.path.insert(0, LAYER)
