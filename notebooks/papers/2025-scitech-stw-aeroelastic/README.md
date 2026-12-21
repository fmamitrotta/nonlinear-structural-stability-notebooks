# Preliminary Aeroelastic Optimization of the Simple Transonic Wing with Nonlinear Structural Stability Constraints

One notebook that documents the setup of the analyses and optimizations of, and reproduces the figures of:

- F. M. A. Mitrotta, A. Pirrera and J. E. Cooper, "Preliminary Aeroelastic Optimization of the Simple Transonic Wing with Nonlinear Structural Stability Constraints", AIAA SciTech 2025 Forum, 2025, AIAA 2025-2811, DOI [10.2514/6.2025-2811](https://doi.org/10.2514/6.2025-2811).

**Environment**: `aeroelastic-opt-benchmark` ([environment-stw.yml](../../../environment-stw.yml)), Linux or WSL, with pyLayout and MSC Nastran.

**Results needed** in `analyses/`: `Preliminary_Aeroelastic_Optimization_of_the_Simple_Trasonic_Wing_with_Nonlinear_Structural_Stability_Constraints` (about 34 GB). Input data: [`data/stw`](../../../data/stw). Figures are written to `figures/2025-scitech-stw-aeroelastic`.

The notebook runs in load mode: it reads the archived Nastran and optimization results and does not start any job. Note that it still rewrites the `.bdf` files in the analysis folder, so run it on a copy of the archive.

## Known issues

The notebook is kept as used for the paper, so that it reproduces the published results. Its setup has the issues listed below; the last section of the notebook, "Known issues and limitations", discusses them with numbers from these runs. They are addressed in a later journal publication, not here.

1. **Lift target too low.** The landing gross mass (LGM), which defines the lift required in the maneuvers, is computed with the *wingbox* mass instead of the *wing* mass. The wingbox mass from SOL 105 is connected directly to `lgm_comp.wingMass`, bypassing the benchmark's wing-mass regression (`elhamRegression`, $M_\mathrm{wing} = 10.147\,M_\mathrm{wingbox}^{0.8162}$). For the linearly optimized design the LGM used is 45,127 kg against 50,768 kg intended, so the effective load factors are about 2.22 and −0.89 instead of 2.5 and −1 (about 11% lower).
2. **Inertial load not scaled with the load factor.** The SOL 105 and SOL 106 analyses apply gravity at 1 g in both maneuvers.
3. **Safety factor on the aerodynamic loads only.** The 1.5 factor multiplies the aerodynamic loads but not the inertial ones, so the net vertical ultimate load is about 6% lower than intended in the 2.5 g pull-up and within about 1% in the −1 g push-down.
4. **Gravity and aerodynamic loads in a single SOL 106 subcase**, instead of a 1 g preload followed by the maneuver load.
5. **Optimizations not converged.** COBYLA (SciPy, through OpenMDAO 3.35) stopped at its iteration limit (400 linear, 50 nonlinear), so the reported designs are not optima.
6. **Aerodynamic load multiplier of 1.6** (instead of 1.5) in the re-analysis of the feasible nonlinear design, used to capture its instability.

The side study [`phd-log/side-studies/Semi-Aeroelastic_Optimization_of_the_Simple_Transonic_Wing`](../../phd-log/side-studies/Semi-Aeroelastic_Optimization_of_the_Simple_Transonic_Wing.ipynb) is a post-paper exploration of fixes for points 2 and 4.
