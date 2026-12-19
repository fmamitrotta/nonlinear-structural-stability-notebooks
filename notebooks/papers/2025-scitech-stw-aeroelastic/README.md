# Preliminary Aeroelastic Optimization of the Simple Transonic Wing with Nonlinear Structural Stability Constraints

Notebook reproducing the figures of:

- F. M. A. Mitrotta, A. Pirrera and J. E. Cooper, "Preliminary Aeroelastic Optimization of the Simple Transonic Wing with Nonlinear Structural Stability Constraints", AIAA SciTech 2025 Forum, 2025, AIAA 2025-2811, DOI [10.2514/6.2025-2811](https://doi.org/10.2514/6.2025-2811).

**Environment**: `aeroelastic-opt-benchmark` ([environment-stw.yml](../../../environment-stw.yml)), Linux or WSL, with pyLayout and MSC Nastran.

**Results needed** in `analyses/`: `Preliminary_Aeroelastic_Optimization_of_the_Simple_Trasonic_Wing_with_Nonlinear_Structural_Stability_Constraints`, `SciTech_2025`. Input data: [`data/stw`](../../../data/stw).

## Known issues

The notebook is kept as used for the paper, so that it reproduces the published results. Its setup has the following known issues; they are corrected in the follow-up journal work, not here.

1. **Lift target too low.** The landing gross mass (LGM), which defines the lift required in the maneuvers, is computed with the *wingbox* mass instead of the *wing* mass. The wingbox mass from SOL 105 is connected directly to `lgm_comp.wingMass`, bypassing the benchmark's wing-mass regression (`elhamRegression`, $M_\mathrm{wing} = 10.147\,M_\mathrm{wingbox}^{0.8162}$). The resulting lift targets are about 10% lower than intended. The same issue affects [`phd-log/25`](../../phd-log/25_Semi-Aeroelastic_Optimization_of_the_Simple_Transonic_Wing.ipynb): at its feasible design the LGM used was about 44,770 kg against about 50,015 kg, i.e. effective load factors of about 2.24 and −0.90 instead of 2.5 and −1.
2. **Inertial load not scaled with the load factor in the nonlinear analysis.** The SOL 106 analyses apply gravity at 1 g in both maneuvers, together with the aerodynamic loads in a single subcase, and the 1.5 safety factor multiplies only the aerodynamic loads. The net vertical ultimate load is therefore about 6% lower than intended in the 2.5 g pull-up and within about 1% in the −1 g push-down.
3. **Optimizations not converged.** The COBYLA optimizer (SciPy, through OpenMDAO 3.35) did not terminate at the optimum, so the reported designs are not fully converged.
