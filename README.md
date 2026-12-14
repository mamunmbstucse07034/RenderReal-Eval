# RenderReal-Eval review materials

Open `RenderReal-Eval_review.ipynb` from this directory. To run all cells in
a Jupyter environment, install `requirements.txt` into its Python kernel.

- `sim_out/section3_results.json` contains the archived Section 3 simulations.
- `sim_out/section3_verification.txt` contains the successful test log.
  Identifying paths or names, if present, are redacted in this copy.
- `data/paired_driving/proxy_4s/` contains the manifest fields and scored
  records used to recalculate the Section 4 pilot results.

The Section 3 workflow reruns on a CPU. The Section 4 cells audit the archived
scores and verdicts. Rerunning footage inference requires the source footage
and the corresponding model environments. This bundle contains no video files.
