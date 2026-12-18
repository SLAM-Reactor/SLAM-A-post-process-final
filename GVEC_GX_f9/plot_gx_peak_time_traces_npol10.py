#!/usr/bin/env python3
"""Time traces of the peak (largest-flux) field line at a/LTi = 3, ten-turn tubes.

Same figure as plot_gx_peak_time_traces.py of the first version (folder GVEC_GX_f8 of
Zenodo record 10.5281/zenodo.23158823) (pre-SLAM and SLAM, full
history and late-time zoom, 100-wide windows from t = 300, linear trend for t >= 500),
except that the field line is the one with the largest last-100 mean Q_i among the nine
lines of that case present at a/LTi = 3 (Part 1 used alpha = 3 pi / 8, its peak line).
The line is named in each panel title and in the JSON report.

Usage::

    python plot_gx_peak_time_traces_npol10.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from netCDF4 import Dataset  # noqa: E402

P = Path(__file__).resolve().parent
OUT = P / "figures"
ALPHA_TEX = {
    "alpha0p00": "0",
    "alpha0p125pi": r"\pi/8",
    "alpha0p25pi": r"\pi/4",
    "alpha0p375pi": r"3\pi/8",
    "alpha0p50pi": r"\pi/2",
    "alpha0p625pi": r"5\pi/8",
    "alpha0p75pi": r"3\pi/4",
    "alpha0p875pi": r"7\pi/8",
    "alpha1p00pi": r"\pi",
}


def read(path):
    """Return time and Q_i of one GX output."""
    with Dataset(path) as n:
        t = np.asarray(n.groups["Grids"].variables["time"][:], float)
        q = np.asarray(n.groups["Diagnostics"].variables["HeatFlux_st"][:, 0], float)
    return t, q


OUT.mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
data, report = {}, {}
for j, (case, label, color) in enumerate(
    [("SLNAM_BEST", "pre-SLAM", "#0057B8"), ("SLAM_BEST", "SLAM", "#D55E00")]
):
    lines = sorted((P / "gx_runs" / "aLT3p00" / case).glob("alpha*/gx.out.nc"))
    peak = max(lines, key=lambda p: read(p)[1][-100:].mean())
    alpha = peak.parent.name
    t, q = read(peak)
    assert np.all(np.isfinite(q)) and np.all(np.diff(t) > 0)
    data[case + "_time"] = t
    data[case + "_Q_i"] = q
    a = axes[0, j]
    b = axes[1, j]
    a.plot(t, q, color=color, lw=1)
    b.plot(t, q, color=color, lw=1)
    a.set_title(
        label + rf", $\alpha={ALPHA_TEX[alpha]}$, $a/L_{{T_i}}=3$ "
        f"(largest of {len(lines)} lines)"
    )
    a.set_xlim(0, t[-1])
    a.set_ylim(bottom=0)
    b.set_xlim(400, t[-1])
    b.set_title("Late-time zoom")
    a.axvspan(t[-100], t[-1], color=color, alpha=0.10, label="Last 100 diagnostics")
    a.legend(frameon=False, fontsize=9)
    stats = {}
    for lo, hi in [(300, 400), (400, 500), (500, 600)]:
        mask = (t >= lo) & (t < hi)
        if mask.sum() > 1:
            mean = float(q[mask].mean())
            std = float(q[mask].std())
            slope = float(np.polyfit(t[mask], q[mask], 1)[0])
            stats[f"{lo}-{hi}"] = {
                "samples": int(mask.sum()),
                "mean": mean,
                "std": std,
                "slope": slope,
            }
            b.hlines(mean, max(lo, 400), hi, colors="black", linestyles="--", lw=0.9)
    late = q[t >= 400]
    b.set_ylim(float(late.min()) - 2.0, float(late.max()) + 2.0)
    mask = t >= 500
    if mask.sum() > 2:
        slope, intercept = np.polyfit(t[mask], q[mask], 1)
        b.plot(
            t[mask],
            slope * t[mask] + intercept,
            color="red",
            ls=":",
            label="Linear trend, t≥500",
        )
        b.legend(frameon=False, fontsize=9)
    report[case] = {
        "source": str(peak.relative_to(P)),
        "lines_present": len(lines),
        "final_time": float(t[-1]),
        "last_100_start_time": float(t[-100]),
        "last_100_mean": float(q[-100:].mean()),
        "windows": stats,
    }
    for ax in [a, b]:
        ax.set_xlabel("GX time")
        ax.set_ylabel(r"$Q_i/Q_{\mathrm{GB}}$")
        ax.grid(alpha=0.2)
for ext in ["pdf", "png"]:
    fig.savefig(OUT / f"gx_Q_vs_t_peak_aLT3.{ext}", dpi=200, bbox_inches="tight")
plt.close(fig)
np.savez_compressed(OUT / "gx_Q_vs_t_peak_aLT3.npz", **data)
(OUT / "gx_Q_vs_t_peak_aLT3_stats.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
