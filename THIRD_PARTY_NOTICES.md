# Third-party material

This repository includes or depends on material created by others. Their licenses and attribution requirements are listed below; the rest of the repository is covered by [LICENSE](LICENSE).

## Included in this repository

| Material | Location | Authors and source | License |
|---|---|---|---|
| Simple Transonic Wing files (airfoil, OML geometry) and derived wingbox mesh | [`data/stw/`](data/stw) | A. C. Gray, J. R. R. A. Martins, [MDO Aeroelastic Benchmark](https://github.com/MDOBenchmarks/MDOAeroelasticBenchmark/tree/main/STW-Files) | CC BY 4.0 |
| `wingGeometry.py` (modified) and `performanceCalc.py` | [`src/nlstab/stw/`](src/nlstab/stw) | A. C. Gray, [MDO Aeroelastic Benchmark](https://github.com/MDOBenchmarks/MDOAeroelasticBenchmark/tree/main/STW-Files) | CC BY 4.0 |
| uCRM-9 wingbox and 1 g aerodynamic forces (coarse) | [`data/ucrm-9/`](data/ucrm-9) | T. R. Brooks, G. K. W. Kenway, J. R. R. A. Martins, [Mendeley Data, DOI 10.17632/gpk4zn73xn.1](https://doi.org/10.17632/gpk4zn73xn.1) | CC BY 4.0 |
| uCRM-9 airfoil profiles | [`data/ucrm-9-profiles-taylor2020/`](data/ucrm-9-profiles-taylor2020) | J. D. Taylor, D. Hunsaker, Utah State University, [DOI 10.26078/8nv8-yj03](https://doi.org/10.26078/8nv8-yj03) | CC BY 4.0 |

Each folder contains a README with the full citation and the list of changes.

## Required but not included

| Material | Used by | How to obtain |
|---|---|---|
| Pazy wing finite element model (AePW3 Large Deflection Working Group) | Pazy wing side study | Download from [UM-A2SRL/AePW3-LDWG](https://github.com/UM-A2SRL/AePW3-LDWG); see [`data/pazy/README.md`](data/pazy/README.md) |
| pyLayout (MDO Lab) | `nlstab.stw.wingGeometry`, STW notebooks | Non-public package, available from the MDO Lab on request |
| MSC Nastran | All Nastran analyses | Commercial license from Hexagon |
