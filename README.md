# Nonlinear Structural Stability Notebooks

Research material developed during my PhD at the University of Bristol on **aeroelastic optimization with nonlinear structural stability constraints**: Jupyter notebooks documenting the research, notebooks reproducing the figures of the papers and of the thesis, and `nlstab`, a small Python package with the helpers used to set up, run and post-process MSC Nastran analyses (SOL 105, SOL 106, SOL 144) with pyNastran and OpenMDAO.

## Repository structure

| Folder | Content |
|---|---|
| [`notebooks/phd-log/`](notebooks/phd-log) | Numbered notebooks (00–24) following the progression of the research, plus [`side-studies/`](notebooks/phd-log/side-studies) |
| [`notebooks/papers/`](notebooks/papers) | One folder per publication, with its notebook and a README with citation and requirements |
| [`notebooks/thesis/`](notebooks/thesis) | Notebooks reproducing the figures of the thesis, one folder per chapter |
| [`notebooks/presentations/`](notebooks/presentations) | Notebooks producing the figures of conference talks and of the viva |
| [`notebooks/collaborations/`](notebooks/collaborations) | Comparison of Nastran and CUF results for the Simple Transonic Wing |
| [`src/nlstab/`](src/nlstab) | Python package with the helper modules and the DMAP alters |
| [`data/`](data) | Third-party input data, each folder with its source and license |
| [`scripts/`](scripts) | Figure scripts and repository maintenance scripts |
| [`patches/`](patches) | Local fixes to pyNastran needed to reproduce the environments |
| `analyses/` | Nastran and OpenMDAO outputs (not tracked; see [analyses/README.md](analyses/README.md)) |
| `figures/` | Figures exported by the notebooks (not tracked) |

## Installation

The notebooks were run in two conda environments:

| Environment | File | Used for |
|---|---|---|
| `phd-notebooks` (Windows) | [environment.yml](environment.yml) | PhD log, thesis, 2023–2024 papers, presentations up to 2024 |
| `aeroelastic-opt-benchmark` (Linux/WSL) | [environment-stw.yml](environment-stw.yml) | Simple Transonic Wing notebooks: `papers/2025-scitech-stw-aeroelastic`, `phd-log/side-studies/Analysis_of_the_Simple_Transonic_Wing_with_Gravity_Preload_and_Load-Factor-Scaled_Inertia`, `presentations/SciTech2025_Presentation`, `collaborations/stw-nastran-vs-cuf` |

```bash
git clone https://github.com/fmamitrotta/nonlinear-structural-stability-notebooks.git
cd nonlinear-structural-stability-notebooks
conda env create -f environment.yml        # or environment-stw.yml
conda activate phd-notebooks
```

The environment files install `nlstab` in editable mode (`pip install -e .`); pyNastran must be installed from source with the patch in [`patches/`](patches), as described at the top of each environment file. The exact package versions are in `environment-lock.yml` and `environment-stw-lock.yml`. The STW notebooks also need pyLayout, a non-public MDO Lab package.

To run Nastran analyses you need MSC Nastran and to set `NASTRAN_PATH` in [`src/nlstab/pynastran_utils.py`](src/nlstab/pynastran_utils.py) to the Nastran executable. Without Nastran, the notebooks can still be run with `run_flag=False`, reading the results from the `analyses/` folder (see [analyses/README.md](analyses/README.md) for how to obtain them).

## Notebooks

### PhD log

0. [Failed Attempt of the Nonlinear Buckling Analysis of the uCRM-9](https://nbviewer.org/github/fmamitrotta/nonlinear-structural-stability-notebooks/blob/main/notebooks/phd-log/00_Failed_Attempt_of_the_Nonlinear_Buckling_Analysis_of_the_uCRM-9.ipynb)
1. [Buckling Analysis of Euler's Column](https://nbviewer.org/github/fmamitrotta/nonlinear-structural-stability-notebooks/blob/main/notebooks/phd-log/01_Buckling_Analysis_of_Euler_Column.ipynb)
2. [Supercritical Pitchfork Bifurcation of Euler's Column](https://nbviewer.org/github/fmamitrotta/nonlinear-structural-stability-notebooks/blob/main/notebooks/phd-log/02_Supercritical_Pitchfork_Bifurcation_of_Euler_Column.ipynb)
3. [Equilibrium Diagram of a Thin Plate under Uniaxial Compression](https://nbviewer.org/github/fmamitrotta/nonlinear-structural-stability-notebooks/blob/main/notebooks/phd-log/03_Equilibrium_Diagram_of_a_Thin_Plate_under_Uniaxial_Compression.ipynb)
4. [Nonlinear Buckling Analysis of a Box Beam](https://nbviewer.org/github/fmamitrotta/nonlinear-structural-stability-notebooks/blob/main/notebooks/phd-log/04_Nonlinear_Buckling_Analysis_of_a_Box_Beam.ipynb)
5. [Sensitivity Study of SOL 106's Nonlinear Analysis Parameters](https://nbviewer.org/github/fmamitrotta/nonlinear-structural-stability-notebooks/blob/main/notebooks/phd-log/05_Sensitivity_Study_of_SOL_106_Nonlinear_Analysis_Parameters.ipynb)
6. [Verification of SOL 106's Nonlinear Buckling Method](https://nbviewer.org/github/fmamitrotta/nonlinear-structural-stability-notebooks/blob/main/notebooks/phd-log/06_Verification_of_SOL_106_Nonlinear_Buckling_Method.ipynb)
7. [Nonlinear Buckling Analysis of an Imperfect Euler's Column](https://nbviewer.org/github/fmamitrotta/nonlinear-structural-stability-notebooks/blob/main/notebooks/phd-log/07_Nonlinear_Buckling_Analysis_of_an_Imperfect_Euler_Column.ipynb)
8. [Nonlinear Buckling Analysis of a Box Beam Reinforced with Ribs](https://nbviewer.org/github/fmamitrotta/nonlinear-structural-stability-notebooks/blob/main/notebooks/phd-log/08_Nonlinear_Buckling_Analysis_of_a_Box_Beam_Reinforced_with_Ribs.ipynb)
9. [Verification of Shell Elements' Normal Vectors Consistency](https://nbviewer.org/github/fmamitrotta/nonlinear-structural-stability-notebooks/blob/main/notebooks/phd-log/09_Verification_of_Shell_Elements_Normal_Vectors_Consistency.ipynb)
10. [On the Mechanical Cause of the Box Beam's Broken Supercritical Pitchfork](https://nbviewer.org/github/fmamitrotta/nonlinear-structural-stability-notebooks/blob/main/notebooks/phd-log/10_On_the_Mechanical_Cause_of_the_Box_Beam_Broken_Supercritical_Pitchfork.ipynb)
11. [Equilibrium Diagram of a Box Beam under Uniaxial Compression](https://nbviewer.org/github/fmamitrotta/nonlinear-structural-stability-notebooks/blob/main/notebooks/phd-log/11_Equilibrium_Diagram_of_a_Box_Beam_Under_Uniaxial_Compression.ipynb)
12. [Nonlinear Buckling Analysis of a Box Beam Reinforced with Ribs and Stiffeners](https://nbviewer.org/github/fmamitrotta/nonlinear-structural-stability-notebooks/blob/main/notebooks/phd-log/12_Nonlinear_Buckling_Analysis_of_a_Box_Beam_Reinforced_with_Ribs_and_Stiffeners.ipynb)
13. [On the Correct Application of the Nonlinear Buckling Method](https://nbviewer.org/github/fmamitrotta/nonlinear-structural-stability-notebooks/blob/main/notebooks/phd-log/13_On_the_Correct_Application_of_the_Nonlinear_Buckling_Method.ipynb)
14. [Investigation of the Equilibrium Paths of the Unreinforced Box Beam](https://nbviewer.org/github/fmamitrotta/nonlinear-structural-stability-notebooks/blob/main/notebooks/phd-log/14_Investigation_of_the_Equilibrium_Paths_of_the_Unreinforced_Box_Beam.ipynb)
15. [Investigation of the Equilibrium Paths of the Box Beam Reinforced with Ribs](https://nbviewer.org/github/fmamitrotta/nonlinear-structural-stability-notebooks/blob/main/notebooks/phd-log/15_Investigation_of_the_Equilibrium_Paths_of_the_Box_Beam_Reinforced_with_Ribs.ipynb)
16. [Investigation of the Equilibrium Paths of the Box Beam Reinforced with Ribs and Stiffeners](https://nbviewer.org/github/fmamitrotta/nonlinear-structural-stability-notebooks/blob/main/notebooks/phd-log/16_Investigation_of_the_Equilibrium_Paths_of_the_Box_Beam_Reinforced_with_Ribs_and_Stiffeners.ipynb)
17. [Nonlinear Buckling Analysis of the uCRM-9](https://nbviewer.org/github/fmamitrotta/nonlinear-structural-stability-notebooks/blob/main/notebooks/phd-log/17_Nonlinear_Buckling_Analysis_of_the_uCRM-9.ipynb)
18. [Development and Nonlinear Structural Stability Analysis of a CRM-like Box Beam Model](https://nbviewer.org/github/fmamitrotta/nonlinear-structural-stability-notebooks/blob/main/notebooks/phd-log/18_Development_and_Nonlinear_Structural_Stability_Analysis_of_a_CRM-like_Box_Beam_Model.ipynb)
19. [One-variable Optimization of the CRM-like Box Beam](https://nbviewer.org/github/fmamitrotta/nonlinear-structural-stability-notebooks/blob/main/notebooks/phd-log/19_One-variable_Optimization_of_the_CRM-like_Box_Beam.ipynb)
20. [Two-variables Optimization of the CRM-like Box Beam](https://nbviewer.org/github/fmamitrotta/nonlinear-structural-stability-notebooks/blob/main/notebooks/phd-log/20_Two-variables_Optimization_of_the_CRM-like_Box_Beam.ipynb)
21. [Optimization of the CRM-like Box Beam under Distributed Load](https://nbviewer.org/github/fmamitrotta/nonlinear-structural-stability-notebooks/blob/main/notebooks/phd-log/21_Optimization_of_the_CRM-like_Box_Beam_under_Distributed_Load.ipynb)
22. [Optimization of the CRM-like Box Beam with Curved Skin](https://nbviewer.org/github/fmamitrotta/nonlinear-structural-stability-notebooks/blob/main/notebooks/phd-log/22_Optimization_of_the_CRM-like_Box_Beam_with_Curved_Skin.ipynb)
23. [Optimization of the CRM-like Box Beam under Combined Bending and Torsional Load](https://nbviewer.org/github/fmamitrotta/nonlinear-structural-stability-notebooks/blob/main/notebooks/phd-log/23_Optimization_of_the_CRM-like_Box_Beam_under_Combined_Bending_and_Torsional_Load.ipynb)
24. [Optimization of the CRM-like Box Beam under an Aerodynamic Load](https://nbviewer.org/github/fmamitrotta/nonlinear-structural-stability-notebooks/blob/main/notebooks/phd-log/24_Optimization_of_the_CRM-like_Box_Beam_under_an_Aerodynamic_Load.ipynb)

Exploratory studies that did not enter the main sequence are in [`notebooks/phd-log/side-studies/`](notebooks/phd-log/side-studies). They include the [post-paper analysis of the Simple Transonic Wing with gravity preload and load-factor-scaled inertia](notebooks/phd-log/side-studies/Analysis_of_the_Simple_Transonic_Wing_with_Gravity_Preload_and_Load-Factor-Scaled_Inertia.ipynb), developed after leaving Bristol and not part of the thesis. It checks a linearly optimized wingbox with a nonlinear analysis and finds it stable up to the target load; the nonlinear optimization was never run.

### Papers

| Folder | Publication |
|---|---|
| [`2023-raes-proof-of-concept`](notebooks/papers/2023-raes-proof-of-concept) | Proof of concept of a nonlinear structural stability constraint for aeroelastic optimisation, *The Aeronautical Journal*, 2025 (RAeS 8th Aircraft Structural Design Conference, 2023) |
| [`2024-scitech-constraint-development`](notebooks/papers/2024-scitech-constraint-development) | Development of a Nonlinear Structural Stability Constraint for Aeroelastic Optimization, AIAA SciTech 2024 Forum |
| [`2024-ifasd-load-introduction`](notebooks/papers/2024-ifasd-load-introduction) | Influence of Load Introduction Method on Wingbox Optimization with Nonlinear Structural Stability Constraints, IFASD 2024 |
| [`2024-icas-skin-curvature`](notebooks/papers/2024-icas-skin-curvature) | Influence of Skin Curvature on Wingbox Optimization with Nonlinear Structural Stability Constraints, ICAS 2024 |
| [`2025-scitech-stw-aeroelastic`](notebooks/papers/2025-scitech-stw-aeroelastic) | Preliminary Aeroelastic Optimization of the Simple Transonic Wing with Nonlinear Structural Stability Constraints, AIAA SciTech 2025 Forum (see the known issues in its README) |

### Thesis

| Folder | Chapter |
|---|---|
| [`ch01-introduction`](notebooks/thesis/ch01-introduction) | 1. Introduction |
| [`ch03-principles`](notebooks/thesis/ch03-principles) | 3. Principles of Nonlinear Structural Stability |
| [`ch04-crm-like-box-beam`](notebooks/thesis/ch04-crm-like-box-beam) | 4. Development and Nonlinear Analysis of the CRM-like Box Beam |
| [`ch05-structural-optimization`](notebooks/thesis/ch05-structural-optimization) | 5. Structural Optimization of the CRM-like Box Beam |
| [`ch06-towards-aeroelastic-optimization`](notebooks/thesis/ch06-towards-aeroelastic-optimization) | 6. Towards Aeroelastic Optimization with Nonlinear Structural Stability Constraints |

## Citation

If you use the code or other material of this repository, please cite it as described in [CITATION.cff](CITATION.cff), or cite the most relevant of the following works:

F. M. A. Mitrotta, A. Pirrera, T. Macquart, J. E. Cooper, A. Pereira do Prado and P. Higino Cabral. [_"Proof of concept of a nonlinear structural stability constraint for aeroelastic optimisation"_](https://doi.org/10.1017/aer.2024.151), _The Aeronautical Journal_, 129(1335), 1237–1264, 2025.

F. M. A. Mitrotta, A. Pirrera, T. Macquart, J. E. Cooper, A. Pereira do Prado and P. Higino Cabral. [_"Development of a Nonlinear Structural Stability Constraint for Aeroelastic Optimization"_](https://doi.org/10.2514/6.2024-2412), AIAA SciTech 2024 Forum, 2024.

F. M. A. Mitrotta, A. Pirrera, T. Macquart, J. E. Cooper, A. Pereira do Prado and P. Higino Cabral. [_"Influence of Load Introduction Method on Wingbox Optimization with Nonlinear Structural Stability Constraints"_](https://conf.ifasd2024.nl/proceedings/documents/31.pdf), International Forum on Aeroelasticity and Structural Dynamics, 2024.

F. M. A. Mitrotta, A. Pirrera, T. Macquart, J. E. Cooper, A. Pereira do Prado and P. Higino Cabral. [_"Influence of Skin Curvature on Wingbox Optimization with Nonlinear Structural Stability Constraints"_](https://www.icas.org/icas_archive/icas2024/data/papers/icas2024_0114_paper.pdf), 34th Congress of the International Council of the Aeronautical Sciences, 2024.

F. M. A. Mitrotta, A. Pirrera and J. E. Cooper. [_"Preliminary Aeroelastic Optimization of the Simple Transonic Wing with Nonlinear Structural Stability Constraints"_](https://doi.org/10.2514/6.2025-2811), AIAA SciTech 2025 Forum, 2025.

## Copyright and license

(c) 2022–2026 Francesco Mario Antonio Mitrotta.

All code is under the [BSD-3-Clause](https://spdx.org/licenses/BSD-3-Clause.html) license and all other content is under the Creative Commons Attribution [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license; see [LICENSE](LICENSE). Third-party material is distributed under its own license; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

[![License](https://img.shields.io/badge/License-BSD%203--Clause-blue.svg)](https://spdx.org/licenses/BSD-3-Clause.html) [![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
