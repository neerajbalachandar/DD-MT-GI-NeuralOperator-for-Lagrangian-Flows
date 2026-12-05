"""Publication figures from a VortexGINO evaluation directory (scripts/evaluate_vortex.py output).

    python scripts/make_paper_figures.py --eval-dir runs/vortex_gino_full/evaluation_best_model --out paper_figs
    python scripts/make_paper_figures.py --eval-dir EVAL --compare "full=EVAL" "no relax=EVAL2" --out paper_figs

Needs <eval-dir>/metrics.json, <eval-dir>/summary.csv and <eval-dir>/figure_data/<case>.npz (written by the
evaluator).  No model, GPU or torch needed.  Every figure is written as PDF and PNG (300 dpi) together with
figN_caption.txt stating exactly what is shown:

    fig1  field reconstruction: y-plane slice, truth / prediction / |error| of |u| and omega_y (teacher-forced)
    fig2  teacher-forced field accuracy (relL2 of grid u, grid omega, particle u, particle J) for every case
    fig3  ring dynamics z(t), R(t) truth vs rollout for the in-regime test cases
    fig4  rollout particle snapshots, side (x-z) and top (x-y) views
    fig5  long-horizon error growth (mean + min-max band over validation + in-regime test cases)
    fig6  ablation (only with --compare): the fig5 key curves for each labelled evaluation directory
    figS1 out-of-regime cases: rollout error growth per case (small multiples)
    figS2 training curves (from the run's history.json)
    table1.csv / table1.md  per-group teacher-forced relL2 and rollout metrics at steps 30, 90, 180

All lengths/times are in the simulation's units (length L, time T).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

# ---------------------------------------------------------------- style
COL1, COL2 = 3.4, 7.0          # single / double column width [inch]
OI = {"blue": "#0072B2", "vermillion": "#D55E00", "green": "#009E73", "purple": "#CC79A7",
      "orange": "#E69F00", "sky": "#56B4E9", "black": "#000000"}
RING_COLORS = [OI["blue"], OI["vermillion"], OI["green"], OI["purple"]]
SERIES = [OI["blue"], OI["vermillion"], OI["green"], OI["purple"], OI["orange"], OI["sky"], "#000000"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (3, 1))]
TRUTH_GRAY = "#7f7f7f"
GROUP_ORDER = ["val", "test_in_regime", "test_out_of_regime", "seen_ic_field_sr_check"]
GROUP_LABEL = {"val": "validation", "test_in_regime": "in-regime test", "test_out_of_regime": "out-of-regime test",
               "seen_ic_field_sr_check": "64³ resolution check"}
GROUP_SHADE = {"val": "#f2f2f2", "test_in_regime": "#ffffff", "test_out_of_regime": "#f2f2f2",
               "seen_ic_field_sr_check": "#ffffff"}
IN_REGIME = ("val", "test_in_regime")

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "legend.frameon": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5, "lines.linewidth": 1.2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150,
    "mathtext.default": "regular",
})


# ---------------------------------------------------------------- helpers
def short_case(name: str) -> str:
    """Compact case label for figures, e.g. 'N320, d = 1.25, Γ = 1.0' or 'free pair, sep = 5'."""
    n = re.sub(r"^test_[a-z_]+?__", "", name)
    n = re.sub(r"(\d)p(\d)", r"\1.\2", n)
    n = re.sub(r"(\d\.\d*?)0+(?!\d)", r"\1", n)        # 1.250 -> 1.25, 5.000 -> 5.
    n = re.sub(r"(\d)\.(?!\d)", r"\1", n)                # 5. -> 5
    m = re.match(r"leapfrog(?:_spatial)?_N(\d+)_d([\d.]+)_g([\d.]+)", n)
    if m:
        return f"N{m.group(1)}, d = {m.group(2)}, Γ = {m.group(3)}"
    m = re.match(r"free_pair_N(\d+)_sep([\d.]+)_gm([\d.]+)", n)
    if m:
        return f"free pair, sep = {m.group(2)}"
    m = re.match(r"toroidal_R([\d.]+)_g([\d.]+)", n)
    if m:
        return f"toroidal ring, R = {m.group(1)}"
    m = re.match(r"perturbed_N(\d+)_amp([\d.]+)_mode(\d+)", n)
    if m:
        return f"perturbed ring (m = {m.group(3)}), dt/4"
    return n.replace("_", " ")


def letter(ax, i, dx=-26, dy=4, inside=False):
    if inside:
        ax.text(0.03, 0.97, f"({chr(ord('a') + i)})", transform=ax.transAxes, fontweight="bold", fontsize=8,
                ha="left", va="top", bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8), zorder=10)
        return
    ax.annotate(f"({chr(ord('a') + i)})", xy=(0, 1), xycoords="axes fraction", xytext=(dx, dy),
                textcoords="offset points", fontweight="bold", fontsize=8.5, ha="left", va="bottom")


def log_axis(ax, axis="y"):
    getattr(ax, f"set_{axis}scale")("log")
    a = getattr(ax, f"{axis}axis")
    lo, hi = getattr(ax, f"get_{axis}lim")()
    if lo > 0 and hi / lo < 40:
        a.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def save(fig, out, stem, caption):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / f"{stem}.png", bbox_inches="tight", pad_inches=0.02, dpi=300, facecolor="white")
    plt.close(fig)
    (out / f"{stem}_caption.txt").write_text(caption.strip() + "\n")
    print(f"[fig] {out / stem}.pdf/.png")


def arr(v):
    return np.array([np.nan if x is None else x for x in v], float)


def arr2(v):
    return np.array([[np.nan if a is None else a for a in row] for row in v], float)


def nanmean0(a):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, 0), np.nanmin(a, 0), np.nanmax(a, 0)


def fmt_num(v, nd=3):
    return "–" if v is None or not math.isfinite(v) else f"{v:.{nd}g}"


class Eval:
    """One evaluation directory: metrics.json, summary.csv, figure_data/."""

    def __init__(self, d):
        self.dir = Path(d)
        data = json.loads((self.dir / "metrics.json").read_text())
        self.meta = data["meta"]
        self.cases = {c["case"]: c for c in data["cases"]}
        self.rows = {}
        if (self.dir / "summary.csv").is_file():
            with open(self.dir / "summary.csv") as fh:
                self.rows = {r["case"]: r for r in csv.DictReader(fh)}
        self._fd = {}

    def fd(self, case):
        if case not in self._fd:
            p = self.dir / "figure_data" / f"{case}.npz"
            if not p.is_file():
                raise SystemExit(f"missing {p}: rerun scripts/evaluate_vortex.py (it writes figure_data/)")
            with np.load(p) as z:
                self._fd[case] = {k: z[k] for k in z.files}
        return self._fd[case]

    def names(self, groups):
        return [n for n, c in self.cases.items() if c["group"] in groups]

    def ordered(self):
        return [n for g in GROUP_ORDER for n in sorted(self.names((g,)), key=_case_sort_key)]


def _case_sort_key(n):
    m = re.search(r"_N(\d+)_d(\d)p(\d+)", n)
    return (int(m.group(1)), float(f"{m.group(2)}.{m.group(3)}")) if m else (0, 0.0)


def ring_err(ro, which):
    t, p = arr2(ro[f"ring_{which}_true"]), arr2(ro[f"ring_{which}_pred"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.abs(p - t), 1)


def stack(series_list):
    L = max(len(s) for s in series_list)
    out = np.full((len(series_list), L), np.nan)
    for i, s in enumerate(series_list):
        out[i, :len(s)] = s
    return out


def group_curves(ev, names):
    """Per-step arrays [cases, steps] of the key rollout metrics for the given cases."""
    ros = [ev.cases[n]["rollout"] for n in names]
    steps = np.asarray(max((r["steps"] for r in ros), key=len), float)
    c = {"steps": steps,
         "sd": stack([arr(r["set_distance_over_R"]) for r in ros]),
         "pers": stack([arr(r["persistence_set_distance_over_R"]) for r in ros]),
         "zerr": stack([ring_err(r, "z") for r in ros]),
         "rerr": stack([ring_err(r, "R") for r in ros]),
         "core": stack([arr(r["core_ratio"]) for r in ros]),
         "netc": stack([arr(r["net_circulation_pred"]) for r in ros]),
         "imp": stack([arr(r["impulse_drift"]) for r in ros])}
    fs = [tuple(r["field_steps"]) for r in ros]
    c["field_steps"] = np.asarray(max(fs, key=len), float)
    c["fu"] = np.full((len(ros), len(c["field_steps"])), np.nan)
    c["fw"] = np.full_like(c["fu"], np.nan)
    for i, r in enumerate(ros):
        idx = {k: j for j, k in enumerate(c["field_steps"])}
        for k, u, w in zip(r["field_steps"], r["field_u_rel_l2"], r["field_w_rel_l2"]):
            if k in idx:
                c["fu"][i, idx[k]] = np.nan if u is None else u
                c["fw"][i, idx[k]] = np.nan if w is None else w
    return c


def band(ax, x, a, color, label=None, ls="-", lw=1.4, alpha=0.18, marker=None):
    m, lo, hi = nanmean0(a)
    ok = x > 0
    ax.fill_between(x[ok], lo[ok], hi[ok], color=color, alpha=alpha, lw=0)
    ax.plot(x[ok], m[ok], color=color, ls=ls, lw=lw, label=label, marker=marker, ms=3,
            markevery=max(1, int(ok.sum()) // 6))
    return m


def dt_text(ev, names):
    dts = sorted({round(ev.cases[n].get("dt_mean", float("nan")), 5) for n in names})
    return ", ".join(f"{d:g}" for d in dts) + " T"


# ---------------------------------------------------------------- figure 1
def fig1(ev, out, case, frame_index=1):
    fd = ev.fd(case)
    X, Z = fd["X"], fd["Z"]
    j = min(frame_index, len(fd["tf_frames"]) - 1)
    st, sp = fd["tf_speed_true"][j], fd["tf_speed_pred"][j]
    wt, wp = fd["tf_wy_true"][j], fd["tf_wy_pred"][j]
    eu, ew = fd["tf_err_u"][j], np.abs(wp - wt)
    # crop z to where the vorticity lives (+ margin)
    zrow = np.abs(wt).max(1) > 0.02 * np.abs(wt).max()
    zc = Z[zrow, 0]
    zlo, zhi = float(zc.min()) - 1.0, float(zc.max()) + 1.0
    rows = (Z[:, 0] >= zlo) & (Z[:, 0] <= zhi)
    xr = (X[0] >= -2.2) & (X[0] <= 2.2)
    sl = np.ix_(rows, xr)
    X, Z, st, sp, wt, wp, eu, ew = (a[sl] for a in (X, Z, st, sp, wt, wp, eu, ew))
    aspect = (Z.max() - Z.min()) / (X.max() - X.min())
    w_panel = 1.95
    fig = plt.figure(figsize=(COL2, 2 * w_panel * aspect + 0.75))
    # columns: truth | prediction | shared colourbar | spacer (colourbar ticks + label) | error | error colourbar
    gs = fig.add_gridspec(2, 6, width_ratios=[1, 1, 0.05, 0.38, 1, 0.05], wspace=0.08, hspace=0.12,
                          left=0.07, right=0.90, bottom=0.1, top=0.97)
    vu, vw = float(st.max()), float(np.abs(wt).max())
    rl2 = lambda p, t: float(np.sqrt(((p - t) ** 2).sum() / (t ** 2).sum()))  # noqa: E731
    specs = [(st, sp, eu, "viridis", (0, vu), "|u| (L/T)", "|u$_{pred}$ − u$_{true}$| (L/T)",
              f"slice rel. L2 of u: {rl2(sp, st):.3f}"),
             (wt, wp, ew, "RdBu_r", (-vw, vw), "ω$_y$ (1/T)", "|ω$_{y,pred}$ − ω$_{y,true}$| (1/T)",
              f"slice rel. L2 of ω$_y$: {rl2(wp, wt):.3f}")]
    k = 0
    notes = []
    for r, (t, p, e, cmap, lim, clab, elab, note) in enumerate(specs):
        axs = [fig.add_subplot(gs[r, c]) for c in (0, 1, 4)]
        for c, (ax, data) in enumerate(zip(axs, (t, p, e))):
            if c < 2:
                im = ax.pcolormesh(X, Z, data, cmap=cmap, vmin=lim[0], vmax=lim[1], shading="nearest",
                                   rasterized=True)
            else:
                im_e = ax.pcolormesh(X, Z, data, cmap="Reds", vmin=0, vmax=float(e.max()), shading="nearest",
                                     rasterized=True)
            ax.set_aspect("equal")
            ax.set_xlim(X.min(), X.max())
            ax.set_ylim(Z.min(), Z.max())
            if r == 0:
                ax.set_title(["truth", "prediction", "absolute error"][c], fontsize=8)
            if r == 1:
                ax.set_xlabel("x (L)")
            else:
                ax.set_xticklabels([])
            if c == 0:
                ax.set_ylabel("z (L)")
            else:
                ax.set_yticklabels([])
            letter(ax, k, dx=-4 if c else -26)
            k += 1
        notes.append(note)
        cb = fig.colorbar(im, cax=fig.add_subplot(gs[r, 2]))
        cb.set_label(clab)
        cb2 = fig.colorbar(im_e, cax=fig.add_subplot(gs[r, 5]))
        cb2.set_label(elab)
    frame, time = int(fd["tf_frames"][j]), float(fd["tf_time"][j])
    tf = ev.cases[case]["teacher_forced"]
    i = tf["frames"].index(frame) if frame in tf["frames"] else None
    full = (f" Full-grid relative L2 errors at this frame: u {tf['u_rel_l2'][i]:.3f}, ω {tf['w_rel_l2'][i]:.3f}."
            if i is not None else "")
    cap = (f"Teacher-forced field reconstruction for the in-regime test case {case} ({short_case(case)}, "
           f"{GROUP_LABEL[ev.cases[case]['group']]}) at frame {frame} (t = {time:.3f} T), decoded by VortexGINO "
           f"from the true particles. Slice through the grid plane y = {float(fd['y_plane']):.3f} L (nearest grid "
           f"plane to y = 0). Top row: velocity magnitude |u|; bottom row: azimuthal vorticity component ω_y. "
           f"Columns: FLOWVPM reference (exact Biot–Savart field of the stored particles), VortexGINO prediction, "
           f"absolute error (vector error |u_pred − u_true| in the top row, |ω_y,pred − ω_y,true| in the bottom "
           f"row; own colour scale). Truth and prediction share one colour scale per row. Relative L2 errors over "
           f"the shown slice: {'; '.join(n.replace('slice rel. L2 of ', '').replace('$_y$', '_y') for n in notes)}.{full}")
    save(fig, out, "fig1", cap)


# ---------------------------------------------------------------- figure 2
def fig2(ev, out):
    names = ev.ordered()
    keys = [("u_rel_l2", "grid velocity u"), ("w_rel_l2", "grid vorticity ω"),
            ("particle_u_rel_l2", "particle velocity u$_p$"), ("particle_J_rel_l2", "particle gradient J$_p$")]
    vals = np.array([[np.nanmean(arr(ev.cases[n]["teacher_forced"][k])) for k, _ in keys] for n in names])
    fig, ax = plt.subplots(figsize=(COL2, 2.9))
    xs = np.arange(len(names), dtype=float)
    groups = [ev.cases[n]["group"] for n in names]
    # group spans
    for g in GROUP_ORDER:
        idx = [i for i, gg in enumerate(groups) if gg == g]
        if not idx:
            continue
        lo, hi = min(idx) - 0.5, max(idx) + 0.5
        kw = dict(color=GROUP_SHADE[g], zorder=0, lw=0)
        if g == "seen_ic_field_sr_check":
            kw.update(color="none", hatch="////", edgecolor="#d9d9d9")
        ax.axvspan(lo, hi, **kw)
        ax.text((lo + hi) / 2, 1.0, GROUP_LABEL[g], transform=ax.get_xaxis_transform(), ha="center",
                va="bottom", fontsize=7, color="#333333")
        if lo > -0.5:
            ax.axvline(lo, color="#bdbdbd", lw=0.6, zorder=0)
    off = np.linspace(-0.24, 0.24, len(keys))
    for j, (k, lab) in enumerate(keys):
        ax.plot(xs + off[j], vals[:, j], ls="", marker=MARKERS[j], ms=4.2, color=SERIES[j], mec="white", mew=0.4,
                label=lab, zorder=3)
    ax.set_xticks(xs)
    ax.set_xticklabels([short_case(n) for n in names], rotation=35, ha="right", fontsize=6.5)
    ax.set_xlim(-0.5, len(names) - 0.5)
    ax.set_ylabel("relative L2 error")
    log_axis(ax)
    ax.grid(True, axis="y", which="major", lw=0.4, color="#e0e0e0", zorder=0)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.42), handletextpad=0.3, columnspacing=1.2)
    sr = [n for n in names if ev.cases[n]["group"] == "seen_ic_field_sr_check"]
    sr_txt = (f" The hatched case ({sr[0]}) is evaluated on a 64³ grid but shares its initial condition with a "
              f"training case (32³): it is a resolution check, not a generalization test." if sr else "")
    cap = ("Teacher-forced reconstruction accuracy for every evaluated case: relative L2 error of the grid "
           "velocity u and grid vorticity ω (full 3-D grid) and of the velocity u_p and velocity gradient J_p "
           "predicted at the particle positions, all decoded from the true particle state and averaged over the "
           f"evaluated frames (every {ev.meta.get('field_every', '?')} frames; particle metrics exclude frame 0, "
           "where FLOWVPM stores no particle velocities). Cases are grouped into validation, in-regime test and "
           "out-of-regime test (free pair: two rings side by side; toroidal: single thick ring; d = 2.5: "
           "separation outside the training range; perturbed: azimuthally perturbed ring sampled with dt/4)."
           + sr_txt)
    save(fig, out, "fig2", cap)


# ---------------------------------------------------------------- figure 3
def fig3(ev, out, cases):
    cases = [n for n in cases if n in ev.cases and ev.cases[n].get("rollout")]
    if not cases:
        print("[fig3] no cases; skipped")
        return
    fig, axes = plt.subplots(len(cases), 2, figsize=(COL2, 1.85 * len(cases) + 0.5), sharex=True, squeeze=False)
    k = 0
    for r, n in enumerate(cases):
        ro = ev.cases[n]["rollout"]
        t = arr(ro["time"])
        for c, which in enumerate(("z", "R")):
            ax = axes[r, c]
            tr, pr = arr2(ro[f"ring_{which}_true"]), arr2(ro[f"ring_{which}_pred"])
            for q in range(tr.shape[1]):
                ax.plot(t, tr[:, q], color=RING_COLORS[q], lw=1.4, ls="-")
                ax.plot(t, pr[:, q], color=RING_COLORS[q], lw=1.4, ls="--")
            ax.set_ylabel("ring centroid z (L)" if which == "z" else "ring radius R (L)")
            if r == len(cases) - 1:
                ax.set_xlabel("t (T)")
            if which == "z":   # one case label per row (the R panel shares the row)
                ax.text(0.02, 0.96, short_case(n), transform=ax.transAxes, fontsize=6.5, ha="left", va="top",
                        color="#333333")
            letter(ax, k)
            k += 1
    handles = [Line2D([], [], color=RING_COLORS[0], lw=1.6, label="ring 1 (starts behind, z = 0)"),
               Line2D([], [], color=RING_COLORS[1], lw=1.6, label="ring 2 (starts in front)"),
               Line2D([], [], color="black", lw=1.2, ls="-", label="FLOWVPM reference"),
               Line2D([], [], color="black", lw=1.2, ls="--", label="VortexGINO rollout")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(h_pad=0.6, w_pad=1.5)
    n_steps = ev.cases[cases[0]]["rollout"]["steps"][-1]
    cap = ("Leapfrogging dynamics of the in-regime test cases (" + "; ".join(f"{n}: {short_case(n)}" for n in cases)
           + f"). Left: axial position z of each ring's circulation-weighted centroid; right: ring radius R "
           f"(circulation-weighted distance of the ring's particles from its own axis). Solid: FLOWVPM reference; "
           f"dashed: autoregressive VortexGINO rollout of {n_steps} saved intervals (dt = {dt_text(ev, cases)}) "
           f"started from the true particles at frame {ev.meta.get('start_frame', 0)}, using only the model's own "
           "predictions afterwards. In a leapfrog the rear ring contracts, accelerates and passes through the "
           "front ring, which expands and slows; the z curves cross and the radii oscillate in antiphase.")
    save(fig, out, "fig3", cap)


# ---------------------------------------------------------------- figure 4
def snapshot_window(snapshots, min_half=1.6, pad=1.12):
    """Same rule as visualization.vortex_plots.snapshot_window: one square half-width for every panel, from the
    reference particles' extent (99.5th percentile) about their centroid; panels centred on that centroid."""
    cents, ext = [], []
    for s in snapshots:
        xt = np.asarray(s["x_true"], float)
        c = xt.mean(0)
        cents.append(c)
        ext.append(np.percentile(np.abs(xt - c), 99.5, axis=0).max())
    return max(min_half, pad * float(max(ext))), cents


def fig4(ev, out, case, steps=None):
    fd = ev.fd(case)
    ro = ev.cases[case]["rollout"]
    have = [int(s) for s in fd["snap_steps"]]
    if steps:
        pick = [have.index(s) for s in steps if s in have]
    else:
        pick = sorted({int(round(v)) for v in np.linspace(0, len(have) - 1, 5)})
    snaps = [{"x_true": fd["snap_x_true"][j], "x_pred": fd["snap_x_pred"][j], "step": have[j],
              "time": float(fd["snap_time"][j])} for j in pick]
    half, cents = snapshot_window(snaps)
    n = len(snaps)
    labels = fd["labels"]
    n_rings = int(fd["n_rings"])
    fig, axes = plt.subplots(2, n, figsize=(COL2, 2 * COL2 / n + 0.55), squeeze=False)
    k = 0
    for j, (s, c) in enumerate(zip(snaps, cents)):
        xt, xp = s["x_true"], s["x_pred"]
        ok = np.isfinite(xp).all(1)
        for r, (a, b) in enumerate(((0, 2), (0, 1))):
            ax = axes[r, j]
            ax.scatter(xt[:, a], xt[:, b], s=0.8, c="#b0b0b0", lw=0, rasterized=True)
            for q in range(n_rings):
                m = (labels == q) & ok
                ax.scatter(xp[m, a], xp[m, b], s=0.5, c=RING_COLORS[q], lw=0, alpha=0.9, rasterized=True)
            ax.set_xlim(c[a] - half, c[a] + half)
            ax.set_ylim(c[b] - half, c[b] + half)
            ax.set_aspect("equal", adjustable="box")
            ax.tick_params(labelsize=6)
            if r == 1:
                ax.set_xlabel("x (L)")
            if j == 0:
                ax.set_ylabel("z (L)" if r == 0 else "y (L)")
            if r == 0:
                sd = ro["set_distance_over_R"][s["step"]]
                ax.set_title(f"t = {s['time']:.2f} T\nD/R$_0$ = {sd:.3f}", fontsize=7)
            letter(ax, r * n + j, inside=True)
    handles = [Line2D([], [], ls="", marker="o", ms=3.5, color="#b0b0b0", label="FLOWVPM reference")]
    handles += [Line2D([], [], ls="", marker="o", ms=3.5, color=RING_COLORS[q],
                       label=f"VortexGINO, ring {q + 1}") for q in range(n_rings)]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(h_pad=0.3, w_pad=0.4)
    cap = (f"Autoregressive rollout of the in-regime test case {case} ({short_case(case)}): all particles "
           f"projected on the x–z plane (side view, top row) and the x–y plane (top view, bottom row) at "
           f"{n} times (rollout steps {', '.join(str(s['step']) for s in snaps)}). Gray: FLOWVPM reference; colour: VortexGINO rollout started from the true particles at "
           f"frame {ev.meta.get('start_frame', 0)} (colour = ring membership assigned at t = 0). Every panel shows "
           f"a square window of side {2 * half:.1f} L centred on the reference particle centroid at that time, so "
           f"all panels share one scale. D/R0 is the identity-free set (chamfer) distance between predicted and "
           f"reference particle clouds divided by the initial ring radius R0 = {float(fd['R0']):.3f} L.")
    save(fig, out, "fig4", cap)


# ---------------------------------------------------------------- figure 5
def fig5(ev, out, groups=IN_REGIME):
    names = [n for n in ev.ordered() if ev.cases[n]["group"] in groups and ev.cases[n].get("rollout")]
    if not names:
        print("[fig5] no validation / in-regime test rollouts; skipped")
        return
    c = group_curves(ev, names)
    x = c["steps"]
    fig, axes = plt.subplots(2, 2, figsize=(COL2, 4.4))
    ax = axes[0, 0]
    band(ax, x, c["pers"], TRUTH_GRAY, "persistence (frozen particles)", ls="--")
    band(ax, x, c["sd"], OI["blue"], "VortexGINO")
    ax.set_ylabel("set distance D / R$_0$")
    ax.legend(loc="lower right")
    ax = axes[0, 1]
    band(ax, x, c["zerr"], OI["vermillion"], "centroid |Δz|", marker="o")
    band(ax, x, c["rerr"], OI["green"], "radius |ΔR|", ls="--", marker="s")
    ax.set_ylabel("ring error (L)")
    ax.legend(loc="lower right")
    ax = axes[1, 0]
    band(ax, x, c["core"], OI["purple"], "VortexGINO")
    ax.axhline(1.0, color=TRUTH_GRAY, lw=0.8, ls="--")
    ax.set_ylabel("core ratio pred/true")
    ax = axes[1, 1]
    fx = c["field_steps"]
    # Only velocity: the vorticity decoded from scattered (thickened-core) particles is dominated by isolated
    # spikes (relative L2 >> 1) and does not measure anything beyond what (c) already shows.
    band(ax, fx, c["fu"], OI["blue"], "velocity u", marker="o")
    ax.set_ylabel("rollout field rel. L2 (u)")
    for i, ax in enumerate(axes.ravel()):
        log_axis(ax)
        ax.set_xlim(0, x.max())
        ax.set_xlabel("rollout step")
        letter(ax, i)
    fig.tight_layout(h_pad=1.0, w_pad=1.6)
    hz = [h for h in (30, 90, 180) if h <= x.max()]
    m = {key: nanmean0(c[key])[0] for key in ("sd", "pers", "core")}
    fu_m = nanmean0(c["fu"])[0]
    fidx = {int(s): i for i, s in enumerate(c["field_steps"])}
    nums = "; ".join(f"step {h}: D/R0 = {m['sd'][h]:.3f} (persistence {m['pers'][h]:.2f}), core ratio "
                     f"{m['core'][h]:.2f}, field u error {fu_m[fidx[h]]:.3f}" if h in fidx else
                     f"step {h}: D/R0 = {m['sd'][h]:.3f}" for h in hz)
    cap = (f"Long-horizon error growth of autoregressive VortexGINO rollouts, mean (line) and min–max range "
           f"(band) over the {len(names)} leapfrogging validation and in-regime test cases "
           f"({', '.join(short_case(n) for n in names)}); one step = one saved interval (dt = {dt_text(ev, names)}). "
           "(a) Identity-free set (chamfer) distance between predicted and reference particle clouds divided by "
           "the initial ring radius R0, compared with the persistence baseline (particles frozen at the start). "
           "(b) Absolute errors of the ring centroid axial position and of the ring radius (mean over the two "
           "rings). (c) Ratio of predicted to reference vortex-core thickness (rms distance of a ring's particles "
           "from its core circle; mean over rings; dashed line = 1). (d) Relative L2 error of the grid velocity "
           f"decoded from the rolled-out particles (on the fixed native grid; it saturates near 1 once a core is "
           f"displaced by more than its own thickness). Means: {nums}.")
    save(fig, out, "fig5", cap)


# ---------------------------------------------------------------- figure 6
def fig6(evs, out, groups=IN_REGIME):
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.25))
    hz_lines = []
    for i, (lab, ev) in enumerate(evs):
        names = [n for n in ev.ordered() if ev.cases[n]["group"] in groups and ev.cases[n].get("rollout")]
        if not names:
            print(f"[fig6] {lab}: no validation / in-regime test rollouts; skipped")
            continue
        c = group_curves(ev, names)
        col, ls = SERIES[i % len(SERIES)], LINESTYLES[i % len(LINESTYLES)]
        m1 = band(axes[0], c["steps"], c["sd"], col, lab, ls=ls, alpha=0.12, marker=MARKERS[i % len(MARKERS)])
        m2 = band(axes[1], c["steps"], c["core"], col, lab, ls=ls, alpha=0.12, marker=MARKERS[i % len(MARKERS)])
        band(axes[2], c["field_steps"], c["fu"], col, lab, ls=ls, alpha=0.12, marker=MARKERS[i % len(MARKERS)])
        k = min(90, int(c["steps"].max()))
        hz_lines.append(f"{lab} ({ev.dir}): D/R0 = {m1[k]:.3f}, core ratio = {m2[k]:.2f} at step {k}")
    axes[1].axhline(1.0, color=TRUTH_GRAY, lw=0.8, ls="--")
    for ax, yl in zip(axes, ("set distance D / R$_0$", "core thickness ratio", "field u relative L2")):
        log_axis(ax)
        ax.set_xlabel("rollout step")
        ax.set_ylabel(yl)
    for i, ax in enumerate(axes):
        letter(ax, i)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=1.2, rect=(0, 0, 1, 0.86))
    fig.legend(h, l, loc="upper center", ncol=len(l), bbox_to_anchor=(0.5, 1.0), frameon=False)
    cap = ("Ablation: rollout error growth of the compared models, mean (line) and min–max range (band) over the "
           "leapfrogging validation and in-regime test cases of each evaluation. (a) Identity-free set distance "
           "between predicted and reference particles / R0; (b) ratio of predicted to reference core thickness "
           "(dashed line = 1); (c) relative L2 error of the grid velocity decoded from the rolled-out particles. "
           "Compared evaluations: " + "; ".join(hz_lines) + ".")
    save(fig, out, "fig6", cap)


# ---------------------------------------------------------------- figure S1
def figS1(ev, out):
    oor = [n for n in ev.ordered() if ev.cases[n]["group"] not in IN_REGIME and ev.cases[n].get("rollout")]
    if not oor:
        print("[figS1] no out-of-regime cases; skipped")
        return
    ref = [n for n in ev.ordered() if ev.cases[n]["group"] in IN_REGIME and ev.cases[n].get("rollout")]
    cref = group_curves(ev, ref) if ref else None
    fig, axes = plt.subplots(2, 2, figsize=(COL2, 4.6))
    panels = [("sd", "set distance D / R$_0$"), ("core", "core thickness ratio"),
              ("zerr", "ring centroid |Δz| (L)"), ("fu", "field u relative L2")]
    for p, (key, yl) in enumerate(panels):
        ax = axes.ravel()[p]
        if cref is not None:
            band(ax, cref["field_steps"] if key == "fu" else cref["steps"], cref[key], "#000000",
                 "in-regime mean (val + test)", lw=1.0, alpha=0.08)
        for i, n in enumerate(oor):
            c = group_curves(ev, [n])
            x = c["field_steps"] if key == "fu" else c["steps"]
            y = c[key][0]
            ok = x > 0
            seen = ev.cases[n]["group"] == "seen_ic_field_sr_check"
            ax.plot(x[ok], y[ok], color=TRUTH_GRAY if seen else SERIES[i % len(SERIES)],
                    ls=":" if seen else LINESTYLES[i % len(LINESTYLES)], marker=MARKERS[i % len(MARKERS)], ms=2.8,
                    markevery=max(1, int(ok.sum()) // 6),
                    label=short_case(n) + (" (64³, seen IC)" if seen else ""))
        if key == "core":
            ax.axhline(1.0, color=TRUTH_GRAY, lw=0.8, ls="--")
        log_axis(ax)
        ax.set_xlabel("rollout step")
        ax.set_ylabel(yl)
        letter(ax, p)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(h_pad=1.0, w_pad=1.6)
    rows = []
    for n in oor:
        r = ev.rows.get(n, {})
        rows.append(f"{short_case(n)}: D/R0 at steps 30/90/180 = " + "/".join(
            fmt_num(_f(r.get(f"h{h}_set_dist_over_R"))) for h in (30, 90, 180)))
    cap = ("Rollouts outside the training regime: per-case error growth for the out-of-regime test cases and the "
           "64³ resolution check (dotted gray; its initial condition is a training case). Black line and gray band: "
           "mean and min–max range over the in-regime (validation + in-regime test) cases for reference. "
           "(a) Identity-free set distance / R0; (b) predicted / reference core thickness (dashed line = 1); "
           "(c) ring centroid axial position error (mean over rings); (d) relative L2 error of the grid velocity "
           "decoded from the rolled-out particles. " + "; ".join(rows) + ".")
    save(fig, out, "figS1", cap)


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


# ---------------------------------------------------------------- figure S2
def figS2(ev, out):
    hf = ev.meta.get("history_file")
    cands = [Path(hf)] if hf else []
    cands.append(Path(ev.meta.get("checkpoint", "")).parent / "history.json")
    cands = [p if p.is_absolute() else HERE / p for p in cands]
    hist_path = next((p for p in cands if p.is_file()), None)
    if hist_path is None:
        print("[figS2] no history.json found; skipped")
        return
    hist = json.loads(hist_path.read_text())
    ep = np.array([h.get("epoch", i + 1) for i, h in enumerate(hist)], float)

    def s(key):
        return np.array([np.nan if h.get(key) is None else h[key] for h in hist], float)
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.9))
    terms = [("grid_u", "grid u"), ("grid_w", "grid ω"), ("particle_u", "particle u$_p$"),
             ("particle_J", "particle J$_p$"), ("gamma_rate", "circulation rate")]
    for i, (k, lab) in enumerate(terms):
        v = s(f"val_{k}")
        if np.isfinite(v).any():
            axes[0].plot(ep, v, color=SERIES[i], ls=LINESTYLES[i % len(LINESTYLES)], label=lab)
        tr = np.sqrt(s(f"train_{k}"))
        if np.isfinite(tr).any() and i == 0:
            axes[0].plot(ep, tr, color=SERIES[i], lw=0.7, alpha=0.5, label="grid u (train)")
    axes[0].set_ylabel("validation relative L2")
    for i, (k, lab) in enumerate((("step_x", "one-step Δx"), ("step_gamma", "one-step ΔΓ"))):
        v = s(f"val_{k}")
        if np.isfinite(v).any():
            axes[1].plot(ep, v, color=SERIES[i], ls=LINESTYLES[i], label=lab)
    axes[1].set_ylabel("validation relative L2")
    for i, (k, lab) in enumerate((("val_rollout_mean_position_error", "particle position (L)"),
                                  ("val_rollout_ring_z_error", "ring |Δz| (L)"),
                                  ("val_rollout_ring_radius_error", "ring |ΔR| (L)"),
                                  ("val_rollout_gamma_rel_l2", "circulation rel. L2"))):
        v = s(k)
        if np.isfinite(v).any():
            axes[2].plot(ep, v, color=SERIES[i], ls=LINESTYLES[i], marker=MARKERS[i], ms=2, label=lab)
    axes[2].set_ylabel("validation rollout error")
    joint = [h["epoch"] for h in hist if h.get("phase") == "joint"]
    sel = ev.meta.get("epoch")
    for i, ax in enumerate(axes):
        if ax.lines:
            log_axis(ax)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), fontsize=6, ncol=2, columnspacing=0.8,
                      handlelength=1.8)
        ax.set_xlabel("epoch")
        if joint:
            ax.axvline(min(joint) - 0.5, color=TRUTH_GRAY, lw=0.7, ls="--")
        if sel is not None:
            ax.axvline(float(sel), color="black", lw=0.7, ls=":")
        letter(ax, i)
    fig.tight_layout(w_pad=1.0)
    tc = ev.meta.get("train_config") or {}
    ro_txt = (f" (validation rollouts of {tc.get('val_rollout_steps')} steps from frame "
              f"{tc.get('val_rollout_start')})" if tc.get("val_rollout_steps") else "")
    cap = (f"Training history of {hist_path.parent.name} ({hist_path}). (a) Validation relative L2 errors of the "
           "teacher-forced outputs (grid velocity and vorticity, particle velocity and velocity gradient, particle "
           "circulation rate) and the training grid-velocity error (thin); (b) one-step particle displacement and "
           f"circulation-change errors (joint phase only); (c) errors at the end of the validation rollouts{ro_txt}. "
           "Dashed vertical line: switch from the operator phase to the joint (rollout) phase"
           + (f"; dotted line: evaluated checkpoint (epoch {sel})." if sel is not None else "."))
    save(fig, out, "figS2", cap)


# ---------------------------------------------------------------- table 1
TABLE_TF = [("tf_u_rel_l2", "TF grid u"), ("tf_w_rel_l2", "TF grid ω"), ("tf_particle_u_rel_l2", "TF particle u"),
            ("tf_particle_J_rel_l2", "TF particle J"), ("tf_particle_gamma_rate_rel_l2", "TF Γ-rate")]
TABLE_RO = [("set_dist_over_R", "D/R0"), ("persist_set_dist_over_R", "persistence D/R0"),
            ("ring_z_err", "ring |Δz|"), ("ring_R_err", "ring |ΔR|"), ("core_ratio", "core ratio"),
            ("field_u_rel_l2", "rollout field u")]


def table1(ev, out, horizons=(30, 90, 180)):
    if not ev.rows:
        print("[table1] no summary.csv; skipped")
        return
    groups = [g for g in ("val", "test_in_regime", "test_out_of_regime") if ev.names((g,))]
    cols = [(k, lab) for k, lab in TABLE_TF] + [(f"h{h}_{k}", f"{lab} @{h}") for h in horizons for k, lab in TABLE_RO]
    recs = []
    for g in groups:
        rs = [ev.rows[n] for n in ev.names((g,)) if n in ev.rows]
        rec = {"group": GROUP_LABEL[g], "n_cases": len(rs)}
        for k, lab in cols:
            v = np.array([_f(r.get(k)) for r in rs])
            ok = np.isfinite(v)
            rec[lab] = float(v[ok].mean()) if ok.any() else float("nan")
            rec[lab + " sd"] = float(v[ok].std()) if ok.sum() > 1 else float("nan")
        recs.append(rec)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "table1.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "n_cases"] + [lab for _, lab in cols] + [lab + " sd" for _, lab in cols])
        for r in recs:
            w.writerow([r["group"], r["n_cases"]] + [f"{r[lab]:.5g}" for _, lab in cols]
                       + [f"{r[lab + ' sd']:.5g}" for _, lab in cols])
    lines = ["# Table 1: VortexGINO accuracy per case group", "",
             f"checkpoint `{ev.meta.get('checkpoint')}` (epoch {ev.meta.get('epoch')}); mean ± standard deviation "
             "over the cases of each group. TF = teacher-forced (decoded from the true particles, mean over frames); "
             "@k = autoregressive rollout after k steps. D/R0 = identity-free set distance between predicted and "
             "true particles / initial ring radius; core ratio = predicted / true vortex-core thickness (1 = exact); "
             "ring errors in units of length; rollout field u = relative L2 error of the grid velocity decoded from "
             "the rolled-out particles. The 64³ seen-IC resolution check is excluded.", "",
             "## Teacher-forced relative L2 errors", "",
             "| group | n | " + " | ".join(lab for _, lab in TABLE_TF) + " |", "|---|---|" + "---|" * len(TABLE_TF)]

    def pm(r, lab):
        m, s = r[lab], r[lab + " sd"]
        if not math.isfinite(m):
            return "–"
        return f"{m:.3f}" + (f" ± {s:.3f}" if math.isfinite(s) else "")
    for r in recs:
        lines.append(f"| {r['group']} | {r['n_cases']} | " + " | ".join(pm(r, lab) for _, lab in TABLE_TF) + " |")
    lines += ["", "## Rollout metrics", "",
              "| group | step | " + " | ".join(lab.replace("|", "\\|") for _, lab in TABLE_RO) + " |", "|---|---|" + "---|" * len(TABLE_RO)]
    for r in recs:
        for h in horizons:
            lines.append(f"| {r['group']} | {h} | " + " | ".join(pm(r, f"{lab} @{h}") for _, lab in TABLE_RO) + " |")
    (out / "table1.md").write_text("\n".join(lines) + "\n")
    print(f"[table] {out / 'table1.csv'}, {out / 'table1.md'}")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True, help="evaluation output dir (metrics.json, figure_data/)")
    ap.add_argument("--compare", nargs="*", default=None, metavar="LABEL=EVAL_DIR",
                    help="labelled evaluation dirs for the ablation figure fig6")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", nargs="*", default=None,
                    help="override: [fig1/fig4 case] or [fig1 case, fig4 case, fig3 cases...]")
    ap.add_argument("--fig4-steps", nargs="*", type=int, default=None,
                    help="rollout steps shown in fig4 (must be stored snapshot steps; default: 5 evenly spaced)")
    args = ap.parse_args()
    ev = Eval(args.eval_dir)
    out = Path(args.out)
    in_test = ev.names(("test_in_regime",))
    default_case = "leapfrog_N320_d1p250_g1p000"
    c1 = c4 = default_case if default_case in ev.cases else (in_test or list(ev.cases))[0]
    c3 = sorted(in_test, key=_case_sort_key) or [c1]
    if args.cases:
        c1 = args.cases[0]
        c4 = args.cases[1] if len(args.cases) > 1 else args.cases[0]
        if len(args.cases) > 2:
            c3 = args.cases[2:]
    fig1(ev, out, c1)
    fig2(ev, out)
    fig3(ev, out, c3)
    fig4(ev, out, c4, args.fig4_steps)
    fig5(ev, out)
    if args.compare:
        evs = []
        for item in args.compare:
            lab, _, d = item.partition("=")
            if not d:
                raise SystemExit(f"--compare expects LABEL=EVAL_DIR, got {item!r}")
            evs.append((lab, Eval(d)))
        fig6(evs, out)
    figS1(ev, out)
    figS2(ev, out)
    table1(ev, out)


if __name__ == "__main__":
    main()
