"""nlstab: helpers for nonlinear structural stability analysis and optimization.

Utilities developed during F. M. A. Mitrotta's PhD at the University of
Bristol to set up and post-process MSC Nastran nonlinear analyses (SOL 105,
SOL 106, SOL 144) with pyNastran, and to run structural and aeroelastic
optimizations with OpenMDAO/MPhys.

Modules are imported explicitly, e.g. ``from nlstab import pynastran_utils``.
"""

__version__ = "1.0.0"
