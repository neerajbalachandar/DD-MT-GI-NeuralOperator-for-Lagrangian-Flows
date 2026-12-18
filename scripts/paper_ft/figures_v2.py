"""JCP paper figures, replot round 2: one file per panel at its printed width, legend strips, no panel letters,
no titles, no case IDs (the paper places the panels with subcaption).

    python scripts/paper_ft/figures_v2.py --eval $P/eval/all --exact $P/eval/exact_sub2 \
        --windows $P/measurements/windows.json --timing $P/measurements/timing.json \
        --fmm $P/measurements/timing_fmm.json --history-s12 <full run>/history.json \
        --history-s3 <finetune run>/history.json --checkpoint <FT best_model.pt> --out $P/figures_v2 \
        [--only fig_fields fig_rings ...] [--pyvista-path DIR]

Every file is drawn with fixed margins in inches (not constrained layout), so that the panels of one figure have
the same plot area and the file has exactly the width the paper gives it (text width 6.48 in: three across 2.07 in,
two across 3.11 in, full row 6.48 in).  save() warns if any text would fall outside the file.  The figure-derived
numbers go to <out>/figure_numbers.json, which starts from the round-1 file (<eval>/../../figures/) so that it
holds every earlier value too.  preview() assembles every figure as LaTeX places it (pdflatex + subcaption) into
<out>/preview/<figure>.png.

The side-by-side pair (O2) is excluded (common.EXCLUDED).  fig_particles renders with PyVista in a separate process
(render_particles.py; PYVISTA_PATH or --pyvista-path = directory with pyvista + vtk).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import figures as F  # noqa: E402  (style, helpers: band, stack, ring_rel_z, load_case, model_and_device, ...)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

W3, W2, WF = 2.07, 3.11, 6.48          # three across, two across, full row (in)
LEG_H = 0.22                            # legend strip height (in)
A = None
NUMBERS = {}
IN = list(C.ABLATION_CASES)
STEPS_ROLLOUT = (0, 30, 60, 90)         # fig_particles, fig_rollout_fields (round 3: within the 120-interval window)
FRAMING_STEPS = (0, 30, 60, 90, 120)    # fig_particles camera extent: kept from round 2 (same zoom)
HX, HZ = 1.8, 1.3                       # half extents of the field planes (R0) across / along the axis
STREAM_COLOR = "#3A3A3A"


# ----------------------------------------------------------------------------------------------- layout
def fixed_fig(w, h, rects):
    """Figure of exactly w x h inches with axes at rects = [(left, bottom, width, height)] in inches."""
    fig = plt.figure(figsize=(w, h))
    axs = [fig.add_axes([l / w, b / h, aw / w, ah / h]) for l, b, aw, ah in rects]
    return fig, axs


def add_cax(fig, ax, gap=0.05, width=0.07):
    """Colour-bar axes right of ax, same height (inches)."""
    w, h = fig.get_size_inches()
    p = ax.get_position()
    return fig.add_axes([p.x1 + gap / w, p.y0, width / w, p.height])


def save(fig, name, png_dpi=300):
    out = Path(A.out)
    out.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:
        ax.grid(False)
    w, h = fig.get_size_inches()
    r = fig.canvas.get_renderer()
    bb = fig.get_tightbbox(r)                       # inches
    tol = 0.01
    if bb.x0 < -tol or bb.y0 < -tol or bb.x1 > w + tol or bb.y1 > h + tol:
        print(f"[WARNING] {name}: content outside the file: x {bb.x0:.3f}..{bb.x1:.3f} of {w:.2f}, "
              f"y {bb.y0:.3f}..{bb.y1:.3f} of {h:.2f} in")
    fig.savefig(out / f"{name}.pdf")
    (out / "png").mkdir(exist_ok=True)
    fig.savefig(out / "png" / f"{name}.png", dpi=png_dpi)
    plt.close(fig)
    NUMBERS.setdefault("_files_v2", {})[name] = {"width_in": round(float(w), 3), "height_in": round(float(h), 3)}
    print(f"[fig] {out / name}.pdf  ({w:.2f} x {h:.2f} in)")


def legend_strip(name, handles, width, h=LEG_H, **kw):
    fig = plt.figure(figsize=(width, h))
    opts = dict(loc="center", ncol=len(handles), frameon=False, borderaxespad=0, handlelength=1.8,
                columnspacing=1.2, handletextpad=0.5)
    opts.update(kw)
    fig.legend(handles=handles, **opts)
    save(fig, name)


def tick_off(ax, left=False, bottom=False):
    if left:
        ax.tick_params(labelleft=False)
    if bottom:
        ax.tick_params(labelbottom=False)


# ----------------------------------------------------------------------------------------------- fields
def rings_of(x, g, labels):
    """[(R_k, z_k)] per ring label: mean radius about the ring's own centroid axis (z), centroid z."""
    out = []
    for r in range(int(labels.max()) + 1):
        p = x[labels == r]
        c = p.mean(0)
        out.append((float(np.sqrt(((p[:, :2] - c[:2]) ** 2).sum(1)).mean()), float(c[2]), float(c[0])))
    return out


def plane_fields(x, g, sg, centre, model=None, exact=True, nz=300):
    """Velocity and omega_y on y = 0 over [xc-HX, xc+HX] x [zc-HZ, zc+HZ] (nz x nx points, equal spacing);
    returns relative coordinates (R0) and {'exact': (u, wy), 'model': (u, wy)} scaled by Gamma1/R0, Gamma1/R0^2."""
    torch = F.lazy_torch()
    from gino.data.vortex_raw import winckelmans_velocity_jacobian
    from gino.training.vortex_trainer import decode_chunked, vorticity_from_jacobian
    nx = int(round(nz * HX / HZ))
    xr, zr = np.linspace(-HX, HX, nx), np.linspace(-HZ, HZ, nz)
    X, Z = np.meshgrid(centre[0] + xr, centre[1] + zr)
    q = torch.stack((torch.as_tensor(X.ravel()), torch.zeros(X.size, dtype=torch.float64),
                     torch.as_tensor(Z.ravel())), -1).to(x.device, x.dtype)
    out = {}
    with torch.no_grad():
        if exact:
            u, J = winckelmans_velocity_jacobian(q, x, g, sg, chunk=2048)
            out["exact"] = (u, vorticity_from_jacobian(J)[:, 1])
        if model is not None:
            u, J = decode_chunked(model, model.encode(x, g, sg), q, chunk=16384)
            out["model"] = (u, vorticity_from_jacobian(J)[:, 1])
    su, sw = C.GAMMA1 / C.R0_NOMINAL, C.GAMMA1 / C.R0_NOMINAL ** 2
    res = {k: (v[0].cpu().numpy().reshape(nz, nx, 3) / su, v[1].cpu().numpy().reshape(nz, nx) / sw)
           for k, v in out.items()}
    return xr / C.R0_NOMINAL, zr / C.R0_NOMINAL, res


def seeds_for(rings, centre):
    """Streamline seeds: a regular lattice plus three points outside each core (relative coordinates)."""
    sx, sz = np.meshgrid(np.linspace(-0.9 * HX, 0.9 * HX, 9), np.linspace(-0.85 * HZ, 0.85 * HZ, 6))
    pts = [np.c_[sx.ravel(), sz.ravel()]]
    for R, z, xc in rings:
        for side in (-1, 1):
            for dl in (0.12, 0.26):
                pts.append([[xc - centre[0] + side * (R + dl), z - centre[1]]])
    p = np.vstack(pts)
    return p[(np.abs(p[:, 0]) < HX) & (np.abs(p[:, 1]) < HZ)]


def draw_field(ax, xr, zr, F_, cmap, lo, hi, u=None, seeds=None):
    im = ax.imshow(F_, extent=(xr[0], xr[-1], zr[0], zr[-1]), origin="lower", cmap=cmap, vmin=lo, vmax=hi,
                   rasterized=True, interpolation="bilinear")
    if u is not None:
        ax.streamplot(xr, zr, u[..., 0], u[..., 2], start_points=seeds, color=STREAM_COLOR, linewidth=0.3,
                      arrowsize=0.4, density=1.6, integration_direction="both", broken_streamlines=True)
    ax.set_xlim(xr[0], xr[-1]); ax.set_ylim(zr[0], zr[-1]); ax.set_aspect("equal")
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
    return im


def fig_fields(ev):
    """S2, teacher-forced, the saved frame with the largest |z1 - z2| between the first two true pass-throughs."""
    if not F.need(A.checkpoint):
        return
    model, dev = F.model_and_device()
    case = F.load_case("S2")
    ro = ev["S2"]["rollout"]
    s = C.rollout_summary(ev["S2"])
    t, et = s["t"], s["events_true"]
    zt = C.arr(ro["ring_z_true"])
    sel = np.nonzero((t > et[0]) & (t < et[1]))[0]
    f = int(sel[np.argmax(np.abs(zt[sel, 0] - zt[sel, 1]))])        # rollout starts at frame 0: step = frame
    x, g, sg = case.frame(f)
    xn = x.cpu().numpy()
    labels = np.load(Path(A.eval) / "trajectories" / f"{C.BY_ID['S2'][1]}.npz")["labels"].astype(int)
    centre = (float(xn[:, 0].mean()), float(xn[:, 2].mean()))
    xr, zr, R = plane_fields(x, g, sg, centre, model=model)
    (ue, we), (um, wm) = R["exact"], R["model"]
    err = np.linalg.norm(um - ue, axis=-1)
    seeds = seeds_for(rings_of(xn, None, labels), centre)
    hi = float(np.percentile(np.abs(np.r_[we.ravel(), wm.ravel()]), 99.5))
    l, r_, b, t_ = 0.46, 0.60, 0.43, 0.04
    aw = W3 - l - r_
    ah = aw * HZ / HX
    for name, Fv, u, cmap, lo, top, lab in (("fig_fields_reference", we, ue, "RdBu_r", -hi, hi, r"$\omega_y$"),
                                            ("fig_fields_model", wm, um, "RdBu_r", -hi, hi, r"$\omega_y$"),
                                            ("fig_fields_error", err, None, "Greys", 0.0,
                                             float(np.percentile(err, 99.5)), "error")):
        fig, (ax,) = fixed_fig(W3, b + ah + t_, [(l, b, aw, ah)])
        im = draw_field(ax, xr, zr, Fv, cmap, lo, top, u, seeds)
        ax.set_xlabel(r"$x/R_0$")
        if name == "fig_fields_reference":
            ax.set_ylabel(r"$z/R_0$")
        else:
            tick_off(ax, left=True)
        cb = fig.colorbar(im, cax=add_cax(fig, ax))
        cb.set_label(lab); cb.ax.tick_params(labelsize=7)
        save(fig, name)
    NUMBERS["fig_fields"] = {"case": "S2", "frame": f, "tstar": float(t[f]), "true_passthroughs_tstar": et[:2],
                             "z1_minus_z2_over_R0": float((zt[f, 0] - zt[f, 1]) / float(ro["R0"])),
                             "plane": {"y": 0.0, "points_z_x": [len(zr), len(xr)], "half_extent_x_R0": HX,
                                       "half_extent_z_R0": HZ, "centre": "particle centroid (x, z)"},
                             "omega_range_Gamma1_over_R0sq": hi, "streamline_seeds": int(len(seeds)),
                             "plane_points": [len(zr), len(xr)]}


# ----------------------------------------------------------------------------------------------- rings
def crossing_points(t, rel_z, events):
    return [(te, float(np.interp(te, t, rel_z[:, 0]))) for te in events]


def fig_rings(ev, ex):
    ids = [("S1", "fig_rings_d150"), ("S2", "fig_rings_d125"), ("V4", "fig_rings_d075")]
    ids = [(c, n) for c, n in ids if c in ev]
    vis, dev = F.exact_visible(ev, ex, [c for c, _ in ids])
    l, r_, b, gap, ah, t_ = 0.54, 0.05, 0.40, 0.07, 0.72, 0.05
    aw = W3 - l - r_
    ylims = {"z": [np.inf, -np.inf], "R": [np.inf, -np.inf]}
    data = {}
    for cid, _ in ids:
        ro = ev[cid]["rollout"]
        t = C.tstar(ro["time"])
        R0 = float(ro["R0"])
        d = {"t": t, "z": (F.ring_rel_z(ro, "ring_z_true"), F.ring_rel_z(ro, "ring_z_pred")),
             "R": (C.arr(ro["ring_R_true"]) / R0, C.arr(ro["ring_R_pred"]) / R0)}
        if ex and cid in ex:
            re = ex[cid]["rollout"]
            d["ex"] = (C.tstar(re["time"]), F.ring_rel_z(re, "ring_z_pred"), C.arr(re["ring_R_pred"]) / float(re["R0"]))
        data[cid] = d
        for k in ("z", "R"):
            v = np.r_[d[k][0].ravel(), d[k][1].ravel()]
            ylims[k] = [min(ylims[k][0], np.nanmin(v)), max(ylims[k][1], np.nanmax(v))]
    pad = {k: 0.06 * (v[1] - v[0]) for k, v in ylims.items()}
    out = {}
    for cid, name in ids:
        d = data[cid]
        t = d["t"]
        fig, (az, aR) = fixed_fig(W3, b + 2 * ah + gap + t_, [(l, b + ah + gap, aw, ah), (l, b, aw, ah)])
        for ax, k in ((az, "z"), (aR, "R")):
            tr, pr = d[k]
            for j in range(tr.shape[1]):
                ax.plot(t, tr[:, j], color=C.REF_COLOR, lw=C.LW_REF, zorder=3)
                ax.plot(t, pr[:, j], color=C.RING_COLORS[j % 2], lw=C.LW_DATA, zorder=2)
                if "ex" in d:
                    te, ez, eR = d["ex"]
                    ax.plot(te, (ez if k == "z" else eR)[:, j], color=C.EXACT_COLOR, ls="--", lw=C.LW_REF, zorder=4)
            ax.set_xlim(t[0], t[-1])
            ax.set_ylim(ylims[k][0] - pad[k], ylims[k][1] + pad[k])
        s = C.rollout_summary(ev[cid])
        ct = crossing_points(t, d["z"][0], s["events_true"])
        cp = crossing_points(t, d["z"][1], s["events_pred"])
        for (te, ze) in ct:
            az.plot(te, ze, ls="", marker="o", ms=3.6, mfc="none", mec="k", mew=0.7, zorder=6, clip_on=False)
        for (tp, zp) in cp:
            az.plot(tp, zp, ls="", marker="o", ms=2.6, mfc=C.MODEL_COLOR, mec=C.MODEL_COLOR, mew=0, zorder=5,
                    clip_on=False)
        tick_off(az, bottom=True)
        az.set_ylabel(r"$\Delta z_k/R_0$"); aR.set_ylabel(r"$R_k/R_0$"); aR.set_xlabel(r"$t^*$")
        out[name] = {"pass_throughs_reference_tstar": [p[0] for p in ct],
                     "pass_throughs_model_tstar": [p[0] for p in cp]}
        save(fig, name)
    legend_strip("fig_rings_legend", [
        Line2D([], [], color=C.REF_COLOR, lw=C.LW_REF, label="reference"),
        Line2D([], [], color=C.RING_COLORS[0], label="MT-GINO ring 1"),
        Line2D([], [], color=C.RING_COLORS[1], label="MT-GINO ring 2"),
        Line2D([], [], color=C.EXACT_COLOR, ls="--", lw=C.LW_REF, label="exact operator"),
        Line2D([], [], ls="", marker="o", ms=3.6, mfc="none", mec="k", mew=0.7, label="pass-through, reference"),
        Line2D([], [], ls="", marker="o", ms=2.6, mfc=C.MODEL_COLOR, mec=C.MODEL_COLOR, mew=0,
               label="pass-through, MT-GINO")], 5.18, h=0.36, ncol=3, handlelength=1.6, columnspacing=1.2)
    # six entries do not fit one 5.18 in row at 7 pt (5.5 in needed): two rows of three
    NUMBERS["fig_rings_v2"] = {"exact_operator_max_deviation_R0": dev, "exact_operator_visible": vis, "files": out}


# ----------------------------------------------------------------------------------------------- rollout views
def s2_rollout_states():
    """Model rollout of S2 from frame 0 to step max(STEPS_ROLLOUT), as evaluate_vortex.rollout (model.step with the
    checkpoint's integrator and substeps, sigma of the start frame); cached in <out>/data/.  Returns x, gamma at
    STEPS_ROLLOUT and the largest deviation from the positions saved by the evaluation (trajectories/*.npz)."""
    torch = F.lazy_torch()
    cache = Path(A.out) / "data" / "s2_rollout_states.npz"
    traj = np.load(Path(A.eval) / "trajectories" / f"{C.BY_ID['S2'][1]}.npz")
    if cache.is_file():
        d = np.load(cache)
        st = [int(k) for k in d["steps"]]
        if all(k in st for k in STEPS_ROLLOUT):
            idx = [st.index(k) for k in STEPS_ROLLOUT]
            dev_ = float(max(np.abs(d["x"][i] - traj["x_pred"][k]).max() for i, k in zip(idx, STEPS_ROLLOUT)))
            return d["x"][idx], d["g"][idx], dev_
    model, dev = F.model_and_device()
    ck = torch.load(A.checkpoint, map_location="cpu", weights_only=False)
    integrator = (ck.get("train_config") or {}).get("integrator", "rk4")
    case = F.load_case("S2")
    s = case.sigma[0]
    x, g = case.x[0].clone(), case.gamma[0].clone()
    xs, gs = {0: x.cpu().numpy()}, {0: g.cpu().numpy()}
    with torch.no_grad():
        for k in range(1, max(STEPS_ROLLOUT) + 1):
            x, g, _ = model.step(x, g, s, float(case.dt[k - 1]), integrator)
            if k in STEPS_ROLLOUT:
                xs[k], gs[k] = x.cpu().numpy(), g.cpu().numpy()
    X = np.stack([xs[k] for k in STEPS_ROLLOUT]); G = np.stack([gs[k] for k in STEPS_ROLLOUT])
    devmax = float(max(np.abs(X[i] - traj["x_pred"][k]).max() for i, k in enumerate(STEPS_ROLLOUT)))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, x=X, g=G, steps=np.array(STEPS_ROLLOUT), max_dev_vs_eval=devmax)
    return X, G, devmax


def core_centres(xr, zr, wy, centre, frac=0.25):
    """Four vortex-core centres (absolute x, z) on the y = 0 slice: per sign of omega_y the two regions above
    frac x max|omega_y| with the largest integrated |omega_y|, |omega|-weighted centroids."""
    from scipy import ndimage
    X, Z = np.meshgrid(centre[0] + xr, centre[1] + zr)
    thr = frac * float(np.abs(wy).max())
    out = []
    for sgn in (1, -1):
        w = np.clip(sgn * wy, 0, None)
        lab, n = ndimage.label(w > thr)
        if n == 0:
            continue
        mass = ndimage.sum(w, lab, index=np.arange(1, n + 1))
        for j in np.argsort(mass)[::-1][:2]:
            m = lab == j + 1
            out.append((sgn, float((X[m] * w[m]).sum() / w[m].sum()), float((Z[m] * w[m]).sum() / w[m].sum())))
    return out


def match_cores(ref, pred):
    """Distances (R0) of matched cores: per sign, the assignment with the least total distance."""
    from itertools import permutations
    d = []
    for sgn in (1, -1):
        a = [(x, z) for s_, x, z in ref if s_ == sgn]
        b = [(x, z) for s_, x, z in pred if s_ == sgn]
        if not a or len(a) != len(b):
            d.append(float("inf"))
            continue
        best = min(permutations(range(len(b))), key=lambda p: sum(np.hypot(a[i][0] - b[j][0], a[i][1] - b[j][1])
                                                                  for i, j in enumerate(p)))
        d += [float(np.hypot(a[i][0] - b[j][0], a[i][1] - b[j][1])) / C.R0_NOMINAL for i, j in enumerate(best)]
    return d


def fig_rollout_fields(ev):
    if not F.need(A.checkpoint):
        return
    torch = F.lazy_torch()
    model, dev = F.model_and_device()
    case = F.load_case("S2")
    labels = np.load(Path(A.eval) / "trajectories" / f"{C.BY_ID['S2'][1]}.npz")["labels"].astype(int)
    Xm, Gm, devmax = s2_rollout_states()
    tt = C.tstar(ev["S2"]["rollout"]["time"])
    panels = {"reference": [], "model": []}
    for i, k in enumerate(STEPS_ROLLOUT):
        x, g, sg = case.frame(k)
        xn = x.cpu().numpy()
        c = (float(xn[:, 0].mean()), float(xn[:, 2].mean()))
        xr, zr, R = plane_fields(x, g, sg, c, exact=True)
        panels["reference"].append((R["exact"], seeds_for(rings_of(xn, None, labels), c)))
        xm = torch.as_tensor(Xm[i], device=x.device, dtype=x.dtype)
        gm = torch.as_tensor(Gm[i], device=x.device, dtype=x.dtype)
        cm = (float(Xm[i][:, 0].mean()), float(Xm[i][:, 2].mean()))
        _, _, Rm = plane_fields(xm, gm, case.sigma[0], cm, model=model, exact=False)
        panels["model"].append((Rm["model"], seeds_for(rings_of(Xm[i], None, labels), cm)))
    hi = float(max(np.percentile(np.abs(p[0][1]), 99.5) for v in panels.values() for p in v))
    centres = {"reference": [], "model": []}
    for i, k in enumerate(STEPS_ROLLOUT):
        x, _, _ = case.frame(k)
        xn = x.cpu().numpy()
        c = (float(xn[:, 0].mean()), float(xn[:, 2].mean()))
        cm = (float(Xm[i][:, 0].mean()), float(Xm[i][:, 2].mean()))
        centres["reference"].append(core_centres(xr, zr, panels["reference"][i][0][1], c))
        centres["model"].append(core_centres(xr, zr, panels["model"][i][0][1], cm))
    check = []
    for i, k in enumerate(STEPS_ROLLOUT):
        d_ = match_cores(centres["reference"][i], centres["model"][i])
        check.append({"step": k, "tstar": float(tt[k]), "max_dist_R0": float(np.max(d_)),
                      "dists_R0": [float(v) for v in d_],
                      "cores_reference": [[round(v, 4) for v in p] for p in centres["reference"][i]],
                      "cores_model": [[round(v, 4) for v in p] for p in centres["model"][i]]})
    l, r_, b, t_, gap = 0.46, 0.60, 0.43, 0.04, 0.05
    n = len(STEPS_ROLLOUT)
    aw = (WF - l - r_ - (n - 1) * gap) / n
    ah = aw * HZ / HX
    for key in ("reference", "model"):
        fig, axs = fixed_fig(WF, b + ah + t_, [(l + j * (aw + gap), b, aw, ah) for j in range(n)])
        for j, (ax, ((u, wy), seeds)) in enumerate(zip(axs, panels[key])):
            im = draw_field(ax, xr, zr, wy, "RdBu_r", -hi, hi, u, seeds)
            if j == 0:
                ax.set_xlabel(r"$x/R_0$"); ax.set_ylabel(r"$z/R_0$")
            else:
                tick_off(ax, left=True, bottom=True)
        cb = fig.colorbar(im, cax=add_cax(fig, axs[-1]))
        cb.set_label(r"$\omega_y$"); cb.ax.tick_params(labelsize=7)
        save(fig, f"fig_rollout_fields_{key}")
    NUMBERS["fig_rollout_fields"] = {"case": "S2", "steps": list(STEPS_ROLLOUT),
                                     "tstar": [float(tt[k]) for k in STEPS_ROLLOUT],
                                     "omega_range_Gamma1_over_R0sq": hi,
                                     "model_rollout_max_position_deviation_vs_evaluation": devmax,
                                     "reference": "exact (Winckelmans direct sum) field of the FLOWVPM particles",
                                     "model": "decoded by MT-GINO from its own rollout particles (frame 0 start)",
                                     "core_check": {"method": "y = 0 slice; regions |omega_y| > 0.25 max per sign, "
                                                    "two largest (by integrated |omega_y|) per sign = 4 cores; "
                                                    "|omega|-weighted centroids in absolute (x, z); predicted and "
                                                    "reference cores of each sign matched by least total distance",
                                                    "frames": check}}


def fig_particles(ev):
    p = Path(A.eval) / "trajectories" / f"{C.BY_ID['S2'][1]}.npz"
    if not F.need(p):
        return
    d = np.load(p)
    case = F.load_case("S2")
    steps = list(STEPS_ROLLOUT)
    xt, xp = d["x_true"][steps], d["x_pred"][steps]
    fs = list(FRAMING_STEPS)
    src = Path(A.out) / "data" / "fig_particles_input.npz"
    src.parent.mkdir(parents=True, exist_ok=True)
    np.savez(src, x_ref=xt, x_model=xp, labels=d["labels"], centroid=xt.mean(1),
             sigma=float(case.sigma[0].float().mean()), width_in=WF, dpi=600,
             frame_x_ref=d["x_true"][fs], frame_x_model=d["x_pred"][fs], frame_centroid=d["x_true"][fs].mean(1))
    env = dict(os.environ)
    if A.pyvista_path:
        env["PYVISTA_PATH"] = A.pyvista_path
    r = subprocess.run([sys.executable, "-I", str(Path(__file__).with_name("render_particles.py")), str(src),
                        str(A.out)], env=env, capture_output=True, text=True)
    print(r.stdout.strip())
    if r.returncode:
        print(r.stderr[-2000:])
        raise RuntimeError("render_particles.py failed")
    tt = C.tstar(ev["S2"]["rollout"]["time"])
    NUMBERS["fig_particles"] = {"case": "S2", "steps": steps, "tstar": [float(tt[k]) for k in steps],
                                "renderer": "PyVista (VTK) off-screen, parallel projection, 30 deg elevation",
                                "sphere_radius": "0.3 sigma", "dpi": 600, "width_in": WF,
                                "camera_extent_from_steps": fs,
                                "lower_ring_check": lower_ring_check(ev, d, steps[-1], tt)}


def ring_pieces(p, link):
    """Connected pieces of a particle set (pairs closer than link), sizes sorted, and the largest azimuthal gap
    (deg) about the set's own axis (z through its centroid)."""
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    pairs = cKDTree(p).query_pairs(link, output_type="ndarray")
    from scipy.sparse import coo_matrix
    n = len(p)
    A_ = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    nc, lab = connected_components(A_, directed=False)
    sizes = sorted(np.bincount(lab).tolist(), reverse=True)
    c = p.mean(0)
    phi = np.sort(np.degrees(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])))
    gap = float(max(np.max(np.diff(phi)), 360.0 - (phi[-1] - phi[0])))
    return sizes, gap


def lower_ring_check(ev, d, step, tt):
    """Is the predicted lower ring at `step` still one closed ring?  Pieces = connected components of its
    particles with link length 3 x the median nearest-neighbour distance of that ring at step 0 (reference);
    pieces smaller than 1 % of the ring are ignored; closed = one piece and largest azimuthal gap < 20 deg."""
    from scipy.spatial import cKDTree
    lab = d["labels"].astype(int)
    xp, xt = d["x_pred"][step], d["x_true"][step]
    k = int(np.argmin([xp[lab == r][:, 2].mean() for r in range(lab.max() + 1)]))
    p0 = d["x_true"][0][lab == k]
    link = 3.0 * float(np.median(cKDTree(p0).query(p0, k=2)[0][:, 1]))
    sz, gap = ring_pieces(xp[lab == k], link)
    szt, gapt = ring_pieces(xt[lab == k], link)
    major = [v for v in sz if v >= 0.01 * (lab == k).sum()]
    majort = [v for v in szt if v >= 0.01 * (lab == k).sum()]
    ro = ev["S2"]["rollout"]
    cr = float(C.arr(ro["ring_core_pred"])[step][k] / C.arr(ro["ring_core_true"])[step][k])
    R0 = float(ro["R0"])
    return {"step": step, "tstar": float(tt[step]), "ring": k, "closed": bool(len(major) == 1 and gap < 20.0),
            "components": len(major), "piece_sizes": sz[:5], "max_azimuth_gap_deg": gap,
            "components_reference": len(majort), "max_azimuth_gap_deg_reference": gapt,
            "link_length_over_R0": link / R0, "core_ratio": cr,
            "core_ratio_all_rings_mean": float(C.arr(ro["core_ratio"])[step])}


# ----------------------------------------------------------------------------------------------- error growth
def fit_log_ylim(ax, t_from=0.0, pad=1.4):
    """Log y limits fitted to everything drawn for t* > t_from (lines, bands, threshold lines); D and e_ring use
    t_from = 0.5 so that the first few intervals (errors near 1e-5 just after the start) do not set the scale."""
    vals = []
    for li in ax.get_lines():
        x, y = np.asarray(li.get_xdata(), float), np.asarray(li.get_ydata(), float)
        if len(x) == 2 and x[0] == 0 and x[1] == 1:              # axhline (axes-fraction x)
            vals.append(y[:1]); continue
        vals.append(y[(x > t_from) & np.isfinite(y)])
    for col in ax.collections:
        for path in col.get_paths():
            v = path.vertices
            vals.append(v[v[:, 0] > t_from, 1])
    v = np.concatenate(vals)
    v = v[np.isfinite(v) & (v > 0)]
    ax.set_ylim(v.min() / pad, v.max() * pad)


def fig_error_growth(ev, ex):
    ids = [c for c in IN if c in ev]
    t = F.tstar_of(ev, ids[0])
    l, r_, b, t_, ah = 0.50, 0.36, 0.40, 0.05, 1.05
    aw = W3 - l - r_
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator, ScalarFormatter
    for name, key, lab in (("fig_error_growth_setdistance", "D", r"$D$"),
                           ("fig_error_growth_ring", "ring", r"$e_{\mathrm{ring}}$"),
                           ("fig_error_growth_core", "core", "core thickness ratio")):
        fig, (ax,) = fixed_fig(W3, b + ah + t_, [(l, b, aw, ah)])
        if key == "D":
            F.band(ax, t, F.stack(ev, ids, lambda ro: C.arr(ro["set_distance_over_R"])), C.MODEL_COLOR)
            F.band(ax, t, F.stack(ev, ids, lambda ro: C.arr(ro["persistence_set_distance_over_R"])), C.PERSIST_COLOR, ls=":")
            if ex:
                F.band(ax, F.tstar_of(ex, ids[0]), F.stack(ex, ids, lambda ro: C.arr(ro["set_distance_over_R"])),
                       C.EXACT_COLOR, ls="--")
            ax.set_yscale("log"); C.log_decades(ax); fit_log_ylim(ax, t_from=0.5)
        elif key == "ring":
            Mr = F.stack(ev, ids, C.e_ring)
            F.band(ax, t, Mr, C.MODEL_COLOR)
            F.band(ax, t, F.stack(ev, ids, lambda ro: C.e_ring(ro, True)), C.PERSIST_COLOR, ls=":")
            if ex:
                F.band(ax, F.tstar_of(ex, ids[0]), F.stack(ex, ids, C.e_ring), C.EXACT_COLOR, ls="--")
            with np.errstate(all="ignore"):
                med = np.nanmedian(Mr, 0)
            shown = {}
            for eps, el, dy, va in ((0.1, r"VPT$_{0.1}$", -2.5, "center"), (0.25, r"VPT$_{0.25}$", 2.5, "center")):
                shown[eps] = bool(np.nanmax(med) > eps)          # threshold reached by the median in the window
                if not shown[eps]:
                    continue
                ax.axhline(eps, color="k", ls=":", lw=C.LW_REF)
                ax.annotate(el, (1.0, eps), xycoords=("axes fraction", "data"), xytext=(2, dy),
                            textcoords="offset points", va=va, ha="left", fontsize=7, annotation_clip=False)
            NUMBERS.setdefault("fig_error_growth", {})["vpt_threshold_drawn"] = {str(k): v for k, v in shown.items()}
            ax.set_yscale("log"); C.log_decades(ax); fit_log_ylim(ax, t_from=0.5)
        else:
            F.band(ax, t, F.stack(ev, ids, lambda ro: C.arr(ro["core_ratio"])), C.MODEL_COLOR)
            if ex:
                F.band(ax, F.tstar_of(ex, ids[0]), F.stack(ex, ids, lambda ro: C.arr(ro["core_ratio"])),
                       C.EXACT_COLOR, ls="--")
            ax.axhline(1.0, color="k", lw=C.LW_REF)
            ax.set_yscale("log"); fit_log_ylim(ax, pad=1.08)
            lo_, hi_ = ax.get_ylim()
            ticks = [v for v in (0.5, 1, 2, 5, 10) if lo_ <= v <= hi_]
            ax.yaxis.set_major_locator(FixedLocator(ticks)); ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(ScalarFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(r"$t^*$"); ax.set_ylabel(lab); ax.set_xlim(t[0], t[-1])
        save(fig, name)
    legend_strip("fig_error_growth_legend", [
        Line2D([], [], color=C.MODEL_COLOR, label="MT-GINO"),
        Line2D([], [], color=C.EXACT_COLOR, ls="--", label="exact operator"),
        Line2D([], [], color=C.PERSIST_COLOR, ls=":", label="persistence"),
        Patch(color=C.MODEL_COLOR, alpha=0.2, lw=0, label="range over cases")], 5.18)


# ----------------------------------------------------------------------------------------------- windows
def fig_windows(windows):
    if not F.need(windows):
        return
    Wall = json.loads(Path(windows).read_text())
    W = [w for w in Wall["windows"] if C.keep_window(w)]
    l, r_, b, t_ = 0.48, 0.08, 0.40, 0.22
    aw = W2 - l - r_
    ah = 1.55
    fig, (ax,) = fixed_fig(W2, b + ah + t_, [(l, b, aw, ah)])
    out = {"excluded_cases": list(C.EXCLUDED), "cases": sorted({w["case_id"] for w in W}),
           "starts": sorted({w["start"] for w in W}), "horizon": Wall["meta"]["horizon"]}
    for op, col, ls in (("model", C.MODEL_COLOR, "-"), ("exact", C.EXACT_COLOR, "--")):
        ws = [w for w in W if w["operator"] == op]
        if not ws:
            continue
        M = np.array([w["e_ring"] for w in ws], dtype=float)
        n = np.arange(M.shape[1])
        with np.errstate(all="ignore"):
            med, lo, hi = np.nanmedian(M, 0), np.nanpercentile(M, 10, 0), np.nanpercentile(M, 90, 0)
        ax.fill_between(n[1:], lo[1:], hi[1:], color=col, alpha=0.2, lw=0)
        ax.plot(n[1:], med[1:], color=col, ls=ls)
        out[op] = {"n_windows": len(ws), "median_e_ring_end": float(med[-1]),
                   "median_of_final_e_ring": float(np.nanmedian(M[:, -1])), "n_intervals": int(n[-1])}
        if op == "model":
            fit = C.fit_growth(n[1:], med[1:])
            out["fit"] = fit
            nn = np.linspace(1, n[-1], 200)
            ax.plot(nn, fit["a"] * (np.exp(fit["lambda"] * nn) - 1), color="k", ls=(0, (1, 1.5)), lw=0.8, zorder=5)
    ax.set_yscale("log"); C.log_decades(ax)
    ax.set_xlabel("intervals"); ax.set_ylabel(r"$e_{\mathrm{ring}}$")
    ax.set_xlim(0, None)
    fig.legend(handles=[Line2D([], [], color=C.MODEL_COLOR, label="MT-GINO"),
                        Line2D([], [], color=C.EXACT_COLOR, ls="--", label="exact operator"),
                        Line2D([], [], color="k", ls=(0, (1, 1.5)), lw=0.8, label="fit")],
               loc="upper center", bbox_to_anchor=((l + aw / 2) / W2, 1.0), ncol=3, frameon=False,
               borderaxespad=0.1)
    NUMBERS["fig_windows"] = out
    save(fig, "fig_windows")


# ----------------------------------------------------------------------------------------------- cost
def fig_cost(timing):
    if not F.need(timing):
        return
    T = json.loads(Path(timing).read_text())
    Fm = json.loads(Path(A.fmm).read_text()) if A.fmm and Path(A.fmm).is_file() else None
    l, r_, b, t_, ah = 0.48, 0.10, 0.42, 0.05, 1.6
    aw = W2 - l - r_
    fig, (a,) = fixed_fig(W2, b + ah + t_, [(l, b, aw, ah)])
    cur = {}
    for src, name, col, ls, mk in ((T, "model_fixed_sigma", C.MODEL_COLOR, "-", "o"), (T, "direct", C.EXACT_COLOR, "--", "s"),
                                   (Fm, "fmm_fixed_sigma", C.REF_COLOR, "-", "^")):
        r = [x for x in (src or {}).get("frame", []) if x["series"] == name and x.get("median_s") is not None]
        if r:
            cur[name] = ([x["N"] for x in r], [x["median_s"] for x in r])
            a.plot(*cur[name], color=col, ls=ls, marker=mk, ms=C.MS)
    for src, name, col, mk in ((T, "model_overlap_preserving", C.MODEL_COLOR, "o"), (Fm, "fmm_overlap_preserving", C.REF_COLOR, "^")):
        r = [x for x in (src or {}).get("frame", []) if x["series"] == name and x.get("median_s") is not None]
        if r:
            cur[name] = ([x["N"] for x in r], [x["median_s"] for x in r])
            a.plot(*cur[name], color=col, ls=":", lw=C.LW_REF, marker=mk, ms=C.MS, mfc="white", mew=0.6)
    a.set_xscale("log"); a.set_yscale("log"); C.log_decades(a); C.log_decades(a, "x")
    a.axvspan(1000, 5760, color="#EEEEEE", lw=0, zorder=0)
    a.text(5760 / 1.08, 0.97, "tested\nrange", transform=blended_transform_factory(a.transData, a.transAxes),
           ha="right", va="top", fontsize=7, color="#6A6A6A", linespacing=1.0)
    cross = {}
    if "model_fixed_sigma" in cur and "direct" in cur:
        nx = F._crossover(*cur["model_fixed_sigma"], *cur["direct"])
        cross["fixed_sigma"] = nx
        if nx:
            a.axvline(nx, color="k", ls=":", lw=C.LW_REF)
            a.text(nx / 1.03, 0.2, "crossover", transform=blended_transform_factory(a.transData, a.transAxes),
                   rotation=90, ha="right", va="bottom", fontsize=7, color="#6A6A6A")
    if "model_overlap_preserving" in cur and "direct" in cur:
        cross["overlap_preserving"] = F._crossover(*cur["model_overlap_preserving"], *cur["direct"])
    if "direct" in cur:
        Nd, yd = cur["direct"]
        F.slope_triangle(a, Nd[-2] * 1.3, yd[-2] * 0.25, 2)
    if "model_overlap_preserving" in cur:
        Nm, ym = cur["model_overlap_preserving"]
        F.slope_triangle(a, Nm[-3], ym[-3] * 0.3, 1)
    a.set_xlim(1000, None)
    a.set_xlabel("particles $N$"); a.set_ylabel("time per frame (s)")
    save(fig, "fig_cost_particles")
    fig, (bx,) = fixed_fig(W2, b + ah + t_, [(l, b, aw, ah)])
    for src, name, col, ls, mk in ((T, "model", C.MODEL_COLOR, "-", "o"), (T, "direct", C.EXACT_COLOR, "--", "s"),
                                   (Fm, "fmm", C.REF_COLOR, "-", "^")):
        r = [x for x in (src or {}).get("frame_grid", []) if x["series"] == name and x.get("median_s") is not None]
        if r:
            bx.plot([x["M"] for x in r], [x["median_s"] for x in r], color=col, ls=ls, marker=mk, ms=C.MS)
    bx.set_xscale("log"); bx.set_yscale("log"); C.log_decades(bx); C.log_decades(bx, "x")
    bx.set_xlabel("grid nodes $M$"); bx.set_ylabel("time per frame (s)")
    save(fig, "fig_cost_nodes")
    legend_strip("fig_cost_legend", [
        Line2D([], [], color=C.MODEL_COLOR, marker="o", ms=C.MS, label="MT-GINO (GPU)"),
        Line2D([], [], color=C.EXACT_COLOR, ls="--", marker="s", ms=C.MS, label="direct summation (GPU)"),
        Line2D([], [], color=C.REF_COLOR, marker="^", ms=C.MS, label="FMM, FLOWVPM (CPU)"),
        Line2D([], [], color="#6A6A6A", ls=":", lw=C.LW_REF, marker="o", mfc="white", ms=C.MS,
               label="overlap-preserving refinement (open symbols)")], 5.83, columnspacing=0.8, handlelength=1.6)
    NUMBERS["fig_cost"] = {**NUMBERS.get("fig_cost", {}), "crossover_with_direct_N": cross,
                           "frame_grid": T["meta"]["frame"]["frame_grid"], "gpu": T["meta"]["gpu"],
                           "cpu": (Fm or {}).get("meta", {}).get("cpu"),
                           "threads": (Fm or {}).get("meta", {}).get("threads"), "frame_definition": T["meta"]["frame"]}


# ----------------------------------------------------------------------------------------------- interpretation
def fig_interp(adir):
    adir = Path(adir)
    files = [adir / f for f in ("latent_probes.json", "greens_function.json", "nearfield_profile.json")]
    if not F.need(*files):
        return
    P, G, Nf = (json.loads(f.read_text()) for f in files)
    l, r_, b, t_, ah = 0.50, 0.06, 0.44, 0.05, 1.20
    aw = W3 - l - r_
    rect = [(l, b, aw, ah)]
    hgt = b + ah + t_
    # probe colours avoid the MT-GINO blue and the black of 'exact' (the legend strip is shared with (b), (c))
    style = {"omega": ("#E69F00", "-", "o", r"$\boldsymbol{\omega}$"), "u": ("#A50F15", "-", "o", r"$\mathbf{u}$"),
             "u_far": ("#E8747C", "--", "s", r"$\mathbf{u}_{\mathrm{far}}$"), "psi": ("#009E73", "-", "^", r"$\boldsymbol{\psi}$")}
    fig, (a,) = fixed_fig(W3, hgt, rect)
    layers = P["layers"]
    xs = np.arange(len(layers))
    hs = []
    for tn in P["targets"]:
        col, ls, mk, lab = style[tn]
        hs.append(a.plot(xs, [P["probe"][ln][tn]["test"] for ln in layers], color=col, ls=ls, marker=mk, ms=C.MS,
                         mfc="white" if tn == "u_far" else col, mew=0.7, label=lab)[0])
    a.set_xticks(xs)
    a.set_xticklabels(["lift" if q == "0" else ("latent" if q == "out" else q) for q in layers])
    a.set_ylim(0, 1); a.set_xlim(-0.3, len(layers) - 0.7)
    a.set_xlabel("Fourier layer"); a.set_ylabel("probe error")
    save(fig, "fig_interp_probes")
    rc = float(Nf["rc_over_sigma"])
    fig, (bx,) = fixed_fig(W3, hgt, rect)
    bins = G["bins"]
    rho = np.array([q["rho"] for q in bins])
    med = np.array([-q["a_dot_rhat"][0] for q in bins])
    lo = np.array([-q["a_dot_rhat"][2] for q in bins]); hi = np.array([-q["a_dot_rhat"][1] for q in bins])
    exv = np.array([-q["exact_q_r"] for q in bins])
    floor = 1e-2 * exv.min()
    bx.fill_between(rho, np.clip(lo, floor, None), np.clip(hi, floor, None), color=C.MODEL_COLOR, alpha=0.2, lw=0)
    bx.plot(rho, np.where(med > 0, med, np.nan), color=C.MODEL_COLOR, lw=C.LW_DATA)
    bx.plot(rho, exv, color=C.REF_COLOR, lw=C.LW_REF)
    bx.set_xscale("log"); bx.set_yscale("log"); C.log_decades(bx); C.log_decades(bx, "x")
    bx.set_ylim(floor, 3 * exv.max()); bx.set_xlim(rho[0], rho[-1])
    bx.set_xlabel(r"$r/\sigma$"); bx.set_ylabel("radial kernel")
    bx.axvline(rc, color="k", ls=":", lw=C.LW_REF)
    bx.annotate("cutoff", (rc, 1.0), xycoords=("data", "axes fraction"), xytext=(2, -2), textcoords="offset points",
                ha="left", va="top", fontsize=7, color="#6A6A6A")
    save(fig, "fig_interp_greens")
    fig, (cx,) = fixed_fig(W3, hgt, rect)
    cv = Nf["curve"]
    r = np.asarray(cv["rho"])
    cx.plot(r, cv["a_star"], color=C.REF_COLOR, lw=C.LW_REF)
    cx.plot(r, cv["mix"], color=C.MODEL_COLOR, lw=C.LW_DATA)
    cx.axhline(0, color="#BBBBBB", lw=0.4, zorder=0)
    cx.axvline(rc, color="k", ls=":", lw=C.LW_REF)
    cx.set_xlim(0, 4); cx.set_xlabel(r"$r/\sigma$"); cx.set_ylabel("near-field profile")
    save(fig, "fig_interp_profile")
    legend_strip("fig_interp_legend", hs + [Line2D([], [], color=C.MODEL_COLOR, lw=C.LW_DATA, label="MT-GINO"),
                                            Line2D([], [], color=C.REF_COLOR, lw=C.LW_REF, label="exact")], 5.83)
    NUMBERS["fig_interp"] = {"sources": [str(f) for f in files], "rc_over_sigma": rc}


# ----------------------------------------------------------------------------------------------- training
def figA_training(h12, h3):
    if not F.need(h12):
        return
    H = json.loads(Path(h12).read_text())
    H3 = json.loads(Path(h3).read_text()) if h3 and Path(h3).is_file() else []
    n12 = len(H)
    ep = np.arange(1, n12 + len(H3) + 1)
    rows = H + H3
    g = lambda k: np.array([np.nan if q.get(k) is None else q.get(k) for q in rows], dtype=float)  # noqa: E731
    op_epochs = sum(1 for q in H if q.get("phase") == "operator") or 30
    l, r_, b, t_, ah = 0.48, 0.08, 0.40, 0.36, 1.45
    aw = W2 - l - r_
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator
    specs = (("figA_training_operator", "operator error",
              (("grid_u", "-", r"grid $\mathbf{u}$"), ("particle_u", "--", r"particle $\mathbf{u}$"),
               ("gamma_rate", ":", r"rate $\mathbf{s}$"))),
             ("figA_training_dynamics", "dynamics error",
              (("step_x", "-", "positions"), ("step_gamma", "--", "circulations"))))
    for name, ylab, items in specs:
        fig, (ax,) = fixed_fig(W2, b + ah + t_, [(l, b, aw, ah)])
        for key, ls, _ in items:
            ax.plot(ep, np.sqrt(g("train_" + key)), color="#9A9A9A", ls=ls, lw=C.LW_REF)
            ax.plot(ep, g("val_" + key), color=C.MODEL_COLOR, ls=ls)
        ax.set_yscale("log"); C.log_decades(ax); ax.set_xlabel("epoch"); ax.set_ylabel(ylab)
        ax.set_xlim(0.5, ep[-1] + 0.5)
        for xb in (op_epochs + 0.5, n12 + 0.5):
            ax.axvline(xb, color="k", lw=0.5)
        tr = blended_transform_factory(ax.transData, ax.transAxes)
        for x0, x1, k in ((0.5, op_epochs + 0.5, 1), (op_epochs + 0.5, n12 + 0.5, 2), (n12 + 0.5, ep[-1] + 0.5, 3)):
            if x1 > x0:
                ax.text(0.5 * (x0 + x1), 1.0, f"stage {k}", transform=tr, ha="center", va="bottom", fontsize=7)
        ax.legend(handles=[Line2D([], [], color="k", ls=ls, lw=C.LW_DATA, label=lab) for _, ls, lab in items],
                  loc="lower center", bbox_to_anchor=(0.5, 1.09), ncol=len(items), frameon=False,
                  handlelength=2.2, columnspacing=1.0, borderaxespad=0)
        if name.endswith("dynamics"):
            lo, hi = ax.get_ylim()
            tk = [v for v in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0) if lo <= v <= hi]
            if len(tk) >= 2:
                ax.yaxis.set_major_locator(FixedLocator(tk)); ax.yaxis.set_minor_locator(NullLocator())
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                ax.yaxis.set_minor_formatter(NullFormatter())
        save(fig, name)
    legend_strip("figA_training_legend", [Line2D([], [], color="#9A9A9A", lw=C.LW_REF, label="training"),
                                          Line2D([], [], color=C.MODEL_COLOR, label="validation")], 3.24)
    NUMBERS["figA_training"] = {"stage1_epochs": op_epochs, "stage2_epochs": n12 - op_epochs, "stage3_epochs": len(H3),
                                "stage3_hours": sum(q.get("time_s", 0) for q in H3) / 3600,
                                "stages12_hours": sum(q.get("time_s", 0) for q in H) / 3600}


# ----------------------------------------------------------------------------------------------- preview
PREVIEW = {   # figure -> (legend strip or None, [(file, width_in)], rows of files)
    "fig_fields": (None, [["fig_fields_reference", "fig_fields_model", "fig_fields_error"]]),
    "fig_rings": ("fig_rings_legend", [["fig_rings_d150", "fig_rings_d125", "fig_rings_d075"]]),
    "fig_particles": (None, [["fig_particles_reference.png"], ["fig_particles_model.png"]]),
    "fig_rollout_fields": (None, [["fig_rollout_fields_reference"], ["fig_rollout_fields_model"]]),
    "fig_error_growth": ("fig_error_growth_legend",
                         [["fig_error_growth_setdistance", "fig_error_growth_ring", "fig_error_growth_core"]]),
    "fig_windows": (None, [["fig_windows"]]),
    "fig_cost": ("fig_cost_legend", [["fig_cost_particles", "fig_cost_nodes"]]),
    "fig_interp": ("fig_interp_legend", [["fig_interp_probes", "fig_interp_greens", "fig_interp_profile"]]),
    "figA_training": ("figA_training_legend", [["figA_training_operator", "figA_training_dynamics"]]),
}


def preview(names):
    """Each figure as LaTeX places it: text width 6.48 in, subcaption panels at their natural size (no scaling),
    legend strip above; pdflatex -> PNG (150 dpi), cropped to the figure."""
    out = Path(A.out).resolve()
    pdir = out / "preview"
    pdir.mkdir(exist_ok=True)
    from PIL import Image, ImageChops
    for fig in names:
        if fig not in PREVIEW:
            continue
        leg, rows = PREVIEW[fig]
        files = [f for row in rows for f in row] + ([leg] if leg else [])
        if not all((out / (f if f.endswith(".png") else f + ".pdf")).is_file() for f in files):
            print(f"[preview] {fig}: missing files, skipped")
            continue
        body = []
        if leg:
            body += [rf"\includegraphics{{{out / leg}.pdf}}\par\smallskip"]
        k = 0
        for row in rows:
            cells = []
            for f in row:
                path = out / f if f.endswith(".png") else Path(f"{out / f}.pdf")
                cells.append(r"\begin{subfigure}[b]{\widthof{\includegraphics{" + str(path) + r"}}}"
                             r"\includegraphics{" + str(path) + r"}\caption{}\end{subfigure}")
                k += 1
            body.append(r"\hfill".join(cells) if len(cells) > 1 else r"\centering " + cells[0])
            body.append(r"\par\medskip")
        tex = (r"\documentclass{article}\usepackage[paperwidth=6.68in,paperheight=10in,textwidth=6.48in,top=0.1in,"
               r"left=0.1in]{geometry}\usepackage{graphicx,calc}\usepackage[labelformat=parens]{subcaption}"
               r"\pagestyle{empty}\begin{document}\begin{figure}[t]\centering" + "\n" + "\n".join(body)
               + r"\caption{" + fig.replace("_", r"\_") + r" (preview)}\end{figure}\end{document}")
        (pdir / f"{fig}.tex").write_text(tex)
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{fig}.tex"], cwd=pdir,
                           capture_output=True, text=True)
        log = (pdir / f"{fig}.log").read_text(errors="ignore")
        over = [ln for ln in log.splitlines() if "Overfull \\hbox" in ln]
        if r.returncode:
            print(f"[preview] {fig}: pdflatex failed\n{r.stdout[-1500:]}")
            continue
        subprocess.run(["pdftoppm", "-r", "150", "-png", "-singlefile", f"{fig}.pdf", f"{fig}_page"], cwd=pdir)
        im = Image.open(pdir / f"{fig}_page.png").convert("RGB")
        bb = ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox()
        if bb:
            im = im.crop((max(bb[0] - 10, 0), max(bb[1] - 10, 0), min(bb[2] + 10, im.width), min(bb[3] + 10, im.height)))
        im.save(pdir / f"{fig}.png")
        (pdir / f"{fig}_page.png").unlink()
        print(f"[preview] {pdir / fig}.png" + (f"  OVERFULL: {over}" if over else ""))


# ----------------------------------------------------------------------------------------------- main
def main():
    global A
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--exact", default=None)
    ap.add_argument("--windows", default=None)
    ap.add_argument("--timing", default=None)
    ap.add_argument("--fmm", default=None)
    ap.add_argument("--history-s12", default=None)
    ap.add_argument("--history-s3", default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--analysis", default=str(C.ROOT / ".experiments/paper_ft/analysis"))
    ap.add_argument("--round1-numbers", default=None, help="round-1 figure_numbers.json (default <eval>/../../figures)")
    ap.add_argument("--data-root", default=str(C.ROOT / "processed_data/vortex_rings_v2"))
    ap.add_argument("--pyvista-path", default=os.environ.get("PYVISTA_PATH"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--no-preview", action="store_true")
    A = ap.parse_args()
    F.A = A                                    # figures.py helpers (load_case, model_and_device) read F.A
    ev = F.ev_global = C.load_eval(A.eval)
    ex = C.load_eval(A.exact) if A.exact and (Path(A.exact) / "metrics.json").is_file() else None
    out = Path(A.out)
    out.mkdir(parents=True, exist_ok=True)
    numbers_path = out / "figure_numbers.json"
    r1 = Path(A.round1_numbers) if A.round1_numbers else Path(A.eval).parent.parent / "figures" / "figure_numbers.json"
    if numbers_path.is_file():
        NUMBERS.update(json.loads(numbers_path.read_text()))
    elif r1.is_file():
        NUMBERS.update(json.loads(r1.read_text()))
        NUMBERS["_round1_source"] = str(r1)
        for k in ("fig_fields", "fig_windows", "fig_cost", "figA_training", "fig_interp"):   # replaced in round 2
            if k in NUMBERS:
                NUMBERS[f"{k}_round1"] = NUMBERS[k]
    ev_full = C.load_eval(A.eval, horizon=None)       # fig_fields: second true pass-through at t* = 15.9
    jobs = {"fig_fields": lambda: fig_fields(ev_full), "fig_rings": lambda: fig_rings(ev, ex),
            "fig_particles": lambda: fig_particles(ev), "fig_rollout_fields": lambda: fig_rollout_fields(ev),
            "fig_error_growth": lambda: fig_error_growth(ev, ex), "fig_windows": lambda: fig_windows(A.windows),
            "fig_cost": lambda: fig_cost(A.timing), "fig_interp": lambda: fig_interp(A.analysis),
            "figA_training": lambda: figA_training(A.history_s12, A.history_s3)}
    done = []
    for key, fn in jobs.items():
        if A.only and key not in A.only:
            continue
        print(f"== {key}")
        try:
            fn()
            done.append(key)
        except Exception as exc:  # one failing figure should not stop the others
            import traceback
            traceback.print_exc()
            print(f"[error] {key}: {exc}")
        numbers_path.write_text(json.dumps(NUMBERS, indent=1, default=float))
    if not A.no_preview:
        preview(done)


if __name__ == "__main__":
    main()
