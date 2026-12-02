"""
Some paths used in the package, for example to find the data folder. This is a separate file so that it can be
imported from anywhere in the package without creating circular imports.
"""
from pathlib import Path

# The root of the repository, as this file is bcviz/utils/paths.py
ROOT = Path(__file__).resolve().parents[2]

# Where downloaded and prepared data is kept. Read it as `paths.DATA_DIR` when it is needed, rather than importing the
# name itself, so the tests can point it at a temporary folder.
DATA_DIR = ROOT / "data"
