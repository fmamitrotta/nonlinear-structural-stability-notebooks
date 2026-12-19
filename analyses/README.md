# Analyses

This folder holds the Nastran input and output files (`.bdf`, `.f06`, `.op2`, …) and the OpenMDAO recorder files (`.sql`) produced by the notebooks. Its content is **not tracked by git** because of its size (tens of GB).

Each notebook writes to a subfolder named after it (e.g. `19_One-variable_Optimization_of_the_CRM-like_Box_Beam/`), resolved through `nlstab.paths.ANALYSES_DIR`. The thesis notebooks use `thesis/<chapter>/`.

## Getting the results

Most notebooks can be re-run without MSC Nastran (`run_flag=False`) if the corresponding results are available in this folder. The results will be archived on the University of Bristol Research Data Repository (data.bris), DOI: *to be added*.

To use results stored elsewhere (e.g. on another disk or a synced cloud folder), point the package to that folder instead of copying it:

```bash
export NLSTAB_ANALYSES_DIR=/path/to/analyses          # Linux/macOS
setx NLSTAB_ANALYSES_DIR "C:\path\to\analyses"         # Windows
```

Note: when Nastran is actually run (`run_flag=True`), the decks written by some PhD-log notebooks (01, 06, 07, 08, 12, 00, 17 and the Pazy wing side study) include DMAP or model files through paths relative to `analyses/<analysis_name>/`. Re-running those analyses therefore requires the default location of this folder; reading existing results works from any location.
