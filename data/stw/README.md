# Simple Transonic Wing (STW) files

Files of the Simple Transonic Wing benchmark used by `nlstab.stw` and by the STW notebooks.

## Source and attribution

**Original material**: MDO Aeroelastic Benchmark, `STW-Files` folder, by Alasdair C. Gray and Joaquim R. R. A. Martins (MDO Lab, University of Michigan).
<https://github.com/MDOBenchmarks/MDOAeroelasticBenchmark/tree/main/STW-Files>

**Version**: the files were obtained from the authors in November 2024, before the public release. They correspond to upstream commit [`53058aa`](https://github.com/MDOBenchmarks/MDOAeroelasticBenchmark/tree/53058aa6dfb2429a76bfb2dd180990fbc1608cae/STW-Files) ("Add STW files", 2025-02-14).

**License**: Creative Commons Attribution 4.0 International ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

**Citation**: please cite the benchmark as indicated in the upstream repository (<https://mdobenchmarks.github.io/MDOAeroelasticBenchmark/>).

## Files

| File | Upstream path | Changes |
|---|---|---|
| `rae2822.dat` | `geometry/rae2822.dat` | None |
| `wing.igs` | `geometry/wing.igs` | None |
| `stw_wingbox.bdf` | — | Derived: wingbox mesh generated from `wing.igs` with `nlstab.stw.wingGeometry.create_base_bdf` (pyLayout) |
| `stw_wingbox.dcel` | — | Derived: wingbox geometry written by pyLayout together with `stw_wingbox.bdf` |

The Python modules adapted from the same source are in [`src/nlstab/stw/`](../../src/nlstab/stw):

| Module | Upstream path | Changes |
|---|---|---|
| `wingGeometry.py` | `geometry/wingGeometry.py` | Added mean aerodynamic chord, wingbox layout and base BDF generation, cross-sectional and material properties |
| `performanceCalc.py` | `performanceCalc.py` | None. The upstream file was updated after `53058aa`, e.g. to add the acceleration of gravity in the Breguet range equation |

Running `wingGeometry.create_base_bdf` regenerates `stw_wingbox.bdf` in this folder. It requires pyLayout, a non-public MDO Lab package that is not redistributed here (available from the MDO Lab on request).
