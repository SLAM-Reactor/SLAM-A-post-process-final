# Figure 9: nonlinear ITG heat-flux scan on ten-turn flux tubes

GX runs for pre-SLAM (`SLNAM_BEST`), SLAM (`SLAM_BEST`) and the precursor OP (`OP`;
`QI_precursor` in the first version) at rho = 0.65. Production folder (inputs, geometry, logs,
checks): `/pscratch/sd/r/rgaur/mirrors/SLAM/SLAM-A-post-process/GVEC_GX_npol10_12-13-26`.

## Why the first version's scan is replaced

The first version's five-turn scan is in folder GVEC_GX_f8 of Zenodo record
10.5281/zenodo.23158823; it is not in this repository.

Both were measured on the Part 1 geometry files (production folder, README and
`checks/`):

1. **Drift sign.** In the Part 1 GVEC files for pre-SLAM and SLAM, the curvature and
   grad-B drifts (`cvdrift`, `gbdrift`, `cvdrift0`, `gbdrift0`) have the opposite of GX's
   sign. Their correlation with the field-line curvature normal is +0.90 to +0.92 on all
   18 lines; correct files give a negative value (OP, which went through pyvmec, gives
   -0.80 to -0.84). The GVEC exporter now multiplies all four by -1. With the fix, the
   pre-SLAM and SLAM files give -0.90 to -0.92. A tube-center shift test returns the
   same shift from gds21, gbdrift and cvdrift (residual <= 5e-13).
2. **Radial box.** The five-turn tubes left GX to set x0 from the twist at the tube end.
   That made x0 = 108 - 281 on the lines with the largest Q_i, and those lines supplied the
   maximum-over-alpha points. Each new tube is cut to the longest length (at most ten
   poloidal turns) where |twist| = 1 at the end GX reads (`gds21[0]`). This gives
   9.62 - 9.99 turns and x0 = 20.6 - 21.1 on all 27 lines, with y0 = 21 fixed (the
   state-98 recipe).

The tube center is zeta = -alpha / iota for every case, as in pyvmec and desc_to_gx.
Part 1's GVEC files used zeta = 0.

## Settings

Same as Part 1 apart from the geometry: adiabatic electrons, a/Ln = 1, nx = ny = 96,
y0 = 21, linked boundary, t_max = 600 (1200 for pre-SLAM and SLAM at a/LTi = 1.25, as in
Part 1), dt = 0.1, nhermite 8, nlaguerre 4, D_hyper 0.05. The other changes:

- ntheta = 1280, on 1281-point cut tubes.
- nsave = 2000, a restart file every 2000 steps; this is I/O only.

Nine field lines (alpha/pi = 0, 0.125, ..., 1) at a/LTi = 1, 1.25, 1.5, 2, 2.5, 3.

## Contents

- `gx_runs/<aLT tag>/<case>/<alpha>/`: `gx.in` and a losslessly compressed `gx.out.nc`
  (zlib, every variable checked identical to the source by
  `code/export_to_repo.py` of the production folder). Only finished runs are present.
- `plot_gx_heat_flux_scan_npol10.py`: writes `figures/gx_Q_vs_alpha_aLT3p0`,
  `figures/gx_Q_vs_aLT_max_alpha`, `figures/gx_Q_vs_alpha_all_gradients` (pdf, png),
  `heat_flux_per_fieldline.csv` and `heat_flux_max_alpha.csv`.
  - The figures and conventions are those of the first version: Q_i = GX
    `Diagnostics/HeatFlux_st[:, 0]`, the mean of the last 100 diagnostics, with their
    time std as the error. The gradient panel takes the largest-Q_i line at each
    gradient. No grad-rho factor is applied.
  - A gradient point is drawn only when all nine lines of the case are present, except at
    a/LTi = 1, where the user chose fewer lines (`REDUCED_LINES` in the script; csv column
    `n_lines`).
  - The y-label pad is 4 (Part 1 used -2, which overlaps one-decimal ticks).
- `plot_gx_peak_time_traces_npol10.py`: writes `figures/gx_Q_vs_t_peak_aLT3` with the
  time traces of the largest-Q_i line of pre-SLAM and SLAM at a/LTi = 3 (Part 1 used
  alpha = 3 pi / 8). The line is named in the panel titles and in `_stats.json`.
- `plot_gx_Q_vs_aLT_part1_peak_lines_npol10.py`: writes
  `figures/gx_Q_vs_aLT_part1_peak_lines` (pdf, png) and `heat_flux_part1_peak_lines.csv`.
  Interim figure: Q_i vs a/LTi on ONE fixed line per case, the line on which Part 1
  found its largest flux (pre-SLAM and SLAM alpha = 3 pi / 8, OP alpha = pi / 2). It is
  not the maximum over alpha: at a/LTi = 3, SLAM on 3 pi / 8 gives 6.06 +/- 0.34, while
  its largest line (3 pi / 4) gives 6.56 +/- 0.47; pre-SLAM and OP peak on these lines
  at a/LTi = 3. Same averaging and style as the other gradient figure.

## Reproduce

```bash
python plot_gx_heat_flux_scan_npol10.py
python plot_gx_peak_time_traces_npol10.py
python plot_gx_Q_vs_aLT_part1_peak_lines_npol10.py
```

## State on 12-13 12:42 (allocation ended)

53 of 162 runs are present: all 27 at a/LTi = 3; Part 1's peak lines (pre-SLAM and SLAM
alpha = 3 pi / 8, OP alpha = pi / 2) at every gradient; pre-SLAM and SLAM alpha / pi = 0,
0.25, 0.5, 0.75, 1 at a/LTi = 2.5; SLAM alpha = 0 at a/LTi = 2. The gradient figure shows
only a/LTi = 3 until all nine lines of a case are present at another gradient. After more
runs finish, re-run `code/export_to_repo.py` in the production folder, then the two
scripts.

## State on 12-14 18:1x: scan finished

All 146 requested runs done (162 minus the 16 lines at a/LTi = 1 skipped by the user's choice); every run reached its t_max
with increasing output times; 146 runs in gx_runs. Maximum over the lines (nine lines; at a/LTi = 1 four for pre-SLAM and
SLAM: alpha 0, 3pi/8, pi/2, pi; three for OP: 0, pi/2, pi; heat_flux_max_alpha.csv column n_lines):

| a/LTi | pre-SLAM | SLAM | OP |
|---|---|---|---|
| 3 | 8.210 +/- 0.364 (3pi/8) | 6.557 +/- 0.465 (3pi/4) | 5.144 +/- 0.069 (pi/2) |
| 2.5 | 4.355 +/- 0.252 (pi/8) | 3.298 +/- 0.167 (pi) | 2.590 +/- 0.184 (0) |
| 2 | 1.685 +/- 0.080 (7pi/8) | 1.247 +/- 0.064 (pi) | 1.143 +/- 0.022 (pi/4) |
| 1.5 | 0.379 +/- 0.008 (0) | 0.257 +/- 0.023 (pi) | 0.336 +/- 0.010 (pi/4) |
| 1.25 | 0.118 +/- 0.003 (0) | 0.072 +/- 0.001 (3pi/8) | 0.094 +/- 0.005 (3pi/8) |
| 1 | 2.7e-7 (pi/2) | 4.3e-7 (0) | 1.9e-8 (0) |

At a/LTi = 1 the flux is below 1e-6 on every computed line.
