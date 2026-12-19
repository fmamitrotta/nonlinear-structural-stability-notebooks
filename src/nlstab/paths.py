"""Standard locations of the repository folders used by notebooks and modules.

The package is meant to be installed in editable mode (``pip install -e .``)
from a clone of the repository, so that ``REPO_ROOT`` points to the clone.
The analyses and figures folders can be relocated with the environment
variables ``NLSTAB_ANALYSES_DIR`` and ``NLSTAB_FIGURES_DIR``, e.g. to keep
the large Nastran outputs on another disk.
"""

import os

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))  # src/nlstab
REPO_ROOT = os.environ.get(
    "NLSTAB_REPO_ROOT", os.path.dirname(os.path.dirname(PACKAGE_DIR))
)  # root of the repository clone

DMAP_DIR = os.path.join(PACKAGE_DIR, "dmap")  # DMAP alters included in Nastran decks
DATA_DIR = os.path.join(REPO_ROOT, "data")  # third-party input data
STW_DATA_DIR = os.path.join(DATA_DIR, "stw")  # Simple Transonic Wing files

ANALYSES_DIR = os.environ.get(
    "NLSTAB_ANALYSES_DIR", os.path.join(REPO_ROOT, "analyses")
)  # Nastran and OpenMDAO outputs (not tracked; archived on data.bris)
FIGURES_DIR = os.environ.get(
    "NLSTAB_FIGURES_DIR", os.path.join(REPO_ROOT, "figures")
)  # figures exported by the notebooks (not tracked)
