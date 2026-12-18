"""JCP paper figures, one model (the fine-tuned checkpoint), PAPER_FIGURES_BRIEF.md sections 1-2.

    python scripts/paper_ft/figures.py --eval $P/eval/all --exact $P/eval/exact_sub2 \
        --s2ck $P/eval/stages12 --s2ck-proj $P/eval/stages12_proj --windows $P/measurements/windows.json \
        --timing $P/measurements/timing.json --fmm $P/measurements/timing_fmm.json \
        --history-s12 <full run>/history.json --history-s3 <finetune run>/history.json \
        --checkpoint <FT best_model.pt> --out $P/figures [--only fig_fields fig_rings]

Every figure is drawn at its printed size (common.FULL = cas-sc text width).  Every number written into a
figure is read from the evaluation outputs; figure-derived numbers (growth-rate fit, crossover, exact-operator
visibility) are written to <out>/figure_numbers.json for numbers.md.  A figure whose input is missing is
skipped with a message.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

C.style()
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

A = None
NUMBERS = {}
IN = list(C.ABLATION_CASES)            # V1-V4, S1, S2


def need(*paths):
    miss = [str(p) for p in paths if p is None or not Path(p).exists()]
    if miss:
        print(f"[skip] missing input: {', '.join(miss)}")
        return False
    return True


def lazy_torch():
    import torch
    sys.path.insert(0, str(C.ROOT / "scripts"))
    return torch


_MODEL = {}


def model_and_device():
    torch = lazy_torch()
    if "m" not in _MODEL:
        dev = torch.device(A.device)
        _MODEL["m"], _ = C.load_operator(A.checkpoint, dev)
        _MODEL["dev"] = dev
    return _MODEL["m"], _MODEL["dev"]


def load_case(cid, fields=False):
    torch = lazy_torch()
    from gino.data.vortex_frames import CaseData
    e = dict(C.manifest_entries(A.data_root, (cid,)))[cid]
    return CaseData(Path(A.data_root) / e["file"], torch.device(A.device), fields, "cpu")


def stack(evs, ids, fn):
    """[cases, steps] array of fn(rollout) over the cases present (NaN-padded to the longest)."""
    rows = [np.asarray(fn(evs[c]["rollout"]), float) for c in ids if c in evs]
    n = max(len(r) for r in rows)
    return np.array([np.r_[r, np.full(n - len(r), np.nan)] for r in rows])


def band(ax, t, M, color, ls="-", lw=C.LW_DATA, label=None, z=2):
    """Median line and min-max band over cases."""
    with np.errstate(all="ignore"):
        med, lo, hi = np.nanmedian(M, 0), np.nanmin(M, 0), np.nanmax(M, 0)
    ax.fill_between(t, lo, hi, color=color, alpha=0.2, lw=0, zorder=z - 1)
    return ax.plot(t, med, ls=ls, color=color, lw=lw, label=label, zorder=z)[0]


def top_legend(fig, handles, ncol=None):
    fig.legend(handles=handles, loc="outside upper center", ncol=ncol or len(handles), frameon=False)


def tstar_of(ev, cid):
    return C.tstar(ev[cid]["rollout"]["time"])


def case_title(cid, show_n=False):
    """Physical parameters of a case for a panel title (no case IDs inside figures)."""
    _, _, _, d, _, n, _, _ = C.BY_ID[cid]
    t = rf"$d = {d:g}\,R_0$"
    return t + (rf", $N = {n}$" if show_n else "")


def ring_rel_z(ro, key):
    """(z_k - zbar_ref)/R0 with the true pair centroid zbar_ref."""
    zt = C.arr(ro["ring_z_true"])
    return (C.arr(ro[key]) - zt.mean(1, keepdims=True)) / float(ro["R0"])


# ======================================================================= Section 9
def fig_fields(ev):
    """S2, teacher-forced, the saved frame closest to the first true pass-through, fine y = 0 plane."""
    if not need(A.checkpoint):
        return
    torch = lazy_torch()
    from gino.data.vortex_raw import winckelmans_velocity_jacobian
    from gino.training.vortex_trainer import decode_chunked, vorticity_from_jacobian
    model, dev = model_and_device()
    case = load_case("S2")
    s = C.rollout_summary(ev["S2"])
    t_all = C.TSTAR * (case.time.cpu().numpy() - float(case.time[0]))
    t_ev = s["events_true"][0]
    f = int(np.argmin(np.abs(t_all - t_ev)))
    x, g, sg = case.frame(f)
    xn, gn = x.cpu().numpy(), g.cpu().numpy()
    wts = np.linalg.norm(gn, axis=1)
    xc, zc = float(np.average(xn[:, 0], weights=wts)), float(np.average(xn[:, 2], weights=wts))
    hx, hz = 1.8, 1.2
    X, Z = np.meshgrid(np.linspace(xc - hx, xc + hx, 300), np.linspace(zc - hz, zc + hz, 200))
    q = torch.stack((torch.as_tensor(X.ravel()), torch.zeros(X.size, dtype=torch.float64),
                     torch.as_tensor(Z.ravel())), -1).to(x.device, x.dtype)
    with torch.no_grad():
        ue, Je = winckelmans_velocity_jacobian(q, x, g, sg, chunk=2048)
        um, Jm = decode_chunked(model, model.encode(x, g, sg), q, chunk=16384)
    we, wm = vorticity_from_jacobian(Je)[:, 1], vorticity_from_jacobian(Jm)[:, 1]
    sh = X.shape
    R = {"u": (ue.norm(dim=-1), um.norm(dim=-1), (um - ue).norm(dim=-1)),
         "w": (we, wm, (wm - we).abs())}
    R = {k: [v.cpu().numpy().reshape(sh) for v in vals] for k, vals in R.items()}
    sig = float(sg.mean())
    pts = xn[np.abs(xn[:, 1]) < sig]
    fig = C.figure(C.FULL, 0.42)
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 0.05, 1, 0.05])
    # values scaled by Gamma_1/R_0 (u) and Gamma_1/R_0^2 (omega); the caption states it
    for i, (key, cmap, lab, elab) in enumerate((("u", "cividis", r"$\|\mathbf{u}\|$", "error"),
                                                 ("w", "RdBu_r", r"$\omega_y$", "error"))):
        ref, mod, err = R[key]
        scale = C.GAMMA1 / C.R0_NOMINAL ** (1 if key == "u" else 2)
        ref, mod, err = ref / scale, mod / scale, err / scale
        if key == "u":
            lo, hi = 0.0, float(np.percentile(np.r_[ref.ravel(), mod.ravel()], 99.5))
        else:
            hi = float(np.percentile(np.abs(np.r_[ref.ravel(), mod.ravel()]), 99.5)); lo = -hi
        axs = [fig.add_subplot(gs[i, j]) for j in (0, 1, 3)]
        for j, (ax, F) in enumerate(zip(axs, (ref, mod, err))):
            if j < 2:
                im = ax.imshow(F, extent=(X.min(), X.max(), Z.min(), Z.max()), origin="lower", cmap=cmap,
                               vmin=lo, vmax=hi, rasterized=True, interpolation="nearest")
                ax.scatter(pts[:, 0], pts[:, 2], s=1.0, c="k", lw=0, rasterized=True)
            else:
                ime = ax.imshow(F, extent=(X.min(), X.max(), Z.min(), Z.max()), origin="lower", cmap="Greys",
                                vmin=0, vmax=float(np.percentile(F, 99.5)), rasterized=True, interpolation="nearest")
            ax.set_aspect("equal")
            ax.set_xlim(X.min(), X.max()); ax.set_ylim(Z.min(), Z.max())
            if i == 0:
                ax.set_title(("reference", "MT-GINO", "absolute error")[j])
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(r"$x/R_0$")
            if j == 0:
                ax.set_ylabel(r"$z/R_0$")
            else:
                ax.tick_params(labelleft=False)
        cb = fig.colorbar(im, cax=fig.add_subplot(gs[i, 2])); cb.set_label(lab)
        cb2 = fig.colorbar(ime, cax=fig.add_subplot(gs[i, 4])); cb2.set_label(elab)
        C.panel(axs[0], "ab"[i])
    NUMBERS["fig_fields"] = {"case": "S2", "frame": f, "tstar": float(t_all[f]), "first_true_passthrough": t_ev,
                             "plane_points": list(sh)}
    C.save(fig, A.out, "fig_fields")


def fig_tf_accuracy(ev):
    ids = [c for c in C.ORDER if c in ev]
    fig = C.figure(C.FULL, 0.32)
    a, b = fig.subplots(1, 2, sharey=True)
    specs = [(a, (("u_rel_l2", "o", "full", r"$\mathcal{E}(\mathbf{u})$"),
                  ("w_rel_l2", "s", "none", r"$\mathcal{E}(\boldsymbol{\omega})$"))),
             (b, (("particle_u_rel_l2", "o", "full", r"$\mathcal{E}(\mathbf{u})$"),
                  ("particle_J_rel_l2", "^", "full", r"$\mathcal{E}(\nabla\mathbf{u})$"),
                  ("particle_gamma_rate_rel_l2", "D", "full", r"$\mathcal{E}(\mathbf{s})$")))]
    handles, seen = [], set()
    for ax, qs in specs:
        xs = C.split_axis(ax, ids)
        offs = np.linspace(-0.22, 0.22, len(qs))
        for (key, mk, fill, lab), dx in zip(qs, offs):
            for xi, cid in zip(xs, ids):
                v = C.arr(ev[cid]["teacher_forced"][key])
                v = v[np.isfinite(v)]
                if not len(v):
                    continue
                ax.vlines(xi + dx, v.min(), v.max(), color=C.MODEL_COLOR, lw=0.5)
                ax.plot(xi + dx, v.mean(), marker=mk, ms=C.MS, color=C.MODEL_COLOR,
                        mfc=C.MODEL_COLOR if fill == "full" else "white", mew=0.7, ls="")
            if lab not in seen:
                seen.add(lab)
                handles.append(Line2D([], [], marker=mk, ls="", color=C.MODEL_COLOR, ms=C.MS,
                                      mfc=C.MODEL_COLOR if fill == "full" else "white", label=lab))
        ax.set_yscale("log"); C.log_decades(ax)
    a.set_ylabel(r"grid, relative $L^2$ error"); b.set_ylabel(r"particles, relative $L^2$ error")
    C.panel(a, "a"); C.panel(b, "b")
    top_legend(fig, handles)
    C.save(fig, A.out, "fig_tf_accuracy")


def fig_parity():
    if not need(A.checkpoint):
        return
    torch = lazy_torch()
    from evaluate_vortex import decode_particles
    from gino.training.vortex_trainer import gamma_rate_target
    model, dev = model_and_device()
    P = {k: ([], []) for k in ("u", "J", "s")}
    E = {}
    for cid in ("S1", "S2"):
        case = load_case(cid)
        frames = ev_global["S2"]["teacher_forced"]["frames"] if cid == "S2" else ev_global["S1"]["teacher_forced"]["frames"]
        for f in frames:
            if not bool(case.valid_p[int(f)]):          # FLOWVPM writes zeros for frame 0 (as in evaluate_vortex)
                continue
            x, g, s = case.frame(int(f))
            with torch.no_grad():
                up, Jp, rate = decode_particles(model, model.encode(x, g, s), x, g)
            for k, p, t in (("u", up, case.u_p[int(f)]), ("J", Jp, case.J_p[int(f)]),
                            ("s", rate, gamma_rate_target(case.J_p[int(f)], g))):
                P[k][0].append(t.reshape(-1).cpu().numpy()); P[k][1].append(p.reshape(-1).cpu().numpy())
    fig = C.figure(C.FULL, 0.34)
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.05])
    hbs, lims = [], []
    labs = {"u": r"$\mathbf{u}$", "J": r"$\nabla\mathbf{u}$", "s": r"$\mathbf{s}$"}
    for j, k in enumerate(("u", "J", "s")):
        t, p = np.concatenate(P[k][0]), np.concatenate(P[k][1])
        E[k] = float(np.linalg.norm(p - t) / np.linalg.norm(t))
        rms = float(np.sqrt(np.mean(t ** 2)))
        t, p = t / rms, p / rms
        lo, hi = np.percentile(t, [0.1, 99.9])
        ax = fig.add_subplot(gs[0, j])
        hb = ax.hexbin(t, p, gridsize=80, bins=None, cmap="Greys", extent=(lo, hi, lo, hi), mincnt=1, lw=0,
                       norm=LogNorm(), rasterized=True)
        hbs.append(hb)
        ax.plot([lo, hi], [lo, hi], color="k", lw=0.5)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
        ax.set_xlabel(f"reference {labs[k]} / RMS"); ax.set_ylabel(f"MT-GINO {labs[k]} / RMS")
        ax.text(0.97, 0.04, rf"$\mathcal{{E}}={E[k]:.3f}$", transform=ax.transAxes, ha="right", va="bottom")
        C.panel(ax, "abc"[j])
    vmax = max(h.get_array().max() for h in hbs)
    for h in hbs:
        h.set_norm(LogNorm(vmin=1, vmax=vmax))
    cb = fig.colorbar(hbs[0], cax=fig.add_subplot(gs[0, 3])); cb.set_label("count")
    NUMBERS["fig_parity"] = {"cases": ["S1", "S2"], "E": E}
    C.save(fig, A.out, "fig_parity")


def exact_visible(ev, ex, ids, tol=0.02):
    """Is the exact operator distinguishable from the reference at line width (max deviation > tol R0)?"""
    dev = 0.0
    for cid in ids:
        if ex is None or cid not in ex:
            continue
        ro, re = ev[cid]["rollout"], ex[cid]["rollout"]
        for key in ("ring_z", "ring_R"):
            d = np.abs(C.arr(re[key + "_pred"]) - C.arr(ro[key + "_true"])) / float(ro["R0"])
            dev = max(dev, float(np.nanmax(d)))
    return dev > tol, dev


def ring_panels(fig, axs, ev, ex, ids, show_exact, small=False):
    for j, cid in enumerate(ids):
        ro = ev[cid]["rollout"]
        t = C.tstar(ro["time"])
        s = C.rollout_summary(ev[cid])
        for i, (key, fn) in enumerate((("z", ring_rel_z), ("R", None))):
            ax = axs[i][j]
            tr = fn(ro, "ring_z_true") if fn else C.arr(ro["ring_R_true"]) / float(ro["R0"])
            pr = fn(ro, "ring_z_pred") if fn else C.arr(ro["ring_R_pred"]) / float(ro["R0"])
            for k in range(tr.shape[1]):
                ax.plot(t, tr[:, k], color=C.REF_COLOR, lw=C.LW_REF)
                ax.plot(t, pr[:, k], color=C.RING_COLORS[k % 2], lw=C.LW_DATA)
                if show_exact and ex and cid in ex:
                    re = ex[cid]["rollout"]
                    pe = fn(re, "ring_z_pred") if fn else C.arr(re["ring_R_pred"]) / float(re["R0"])
                    ax.plot(C.tstar(re["time"]), pe[:, k], color=C.EXACT_COLOR, ls="--", lw=C.LW_REF)
            if i == 0:
                tr_ = blended_transform_factory(ax.transData, ax.transAxes)
                for te in s["events_true"]:
                    ax.plot([te, te], [0.93, 1.0], color="k", lw=0.8, transform=tr_, clip_on=False)
                for tp in s["events_pred"]:
                    ax.plot([tp, tp], [0.85, 0.92], color=C.MODEL_COLOR, lw=0.8, transform=tr_, clip_on=False)
            ax.set_xlim(t[0], t[-1])


def fig_rings(ev, ex):
    ids = [c for c in ("S1", "S2", "V4") if c in ev]
    vis, dev = exact_visible(ev, ex, ids)
    NUMBERS["fig_rings"] = {"exact_operator_max_deviation_R0": dev, "exact_operator_shown": vis}
    fig = C.figure(C.FULL, 0.55)
    axs = fig.subplots(2, len(ids), sharex="col", sharey="row")
    ring_panels(fig, axs, ev, ex, ids, vis)
    for j, cid in enumerate(ids):
        axs[0][j].set_title(case_title(cid, show_n=(cid == "V4")), pad=8)
        axs[1][j].set_xlabel(r"$t^*$")
    axs[0][0].set_ylabel(r"$\Delta z_k/R_0$"); axs[1][0].set_ylabel(r"$R_k/R_0$")
    for i in range(2):
        for j in range(len(ids)):
            C.panel(axs[i][j], "abcdef"[i * len(ids) + j])
    h = [Line2D([], [], color=C.REF_COLOR, lw=C.LW_REF, label="reference"),
         Line2D([], [], color=C.RING_COLORS[0], label="MT-GINO ring 1"),
         Line2D([], [], color=C.RING_COLORS[1], label="MT-GINO ring 2")]
    if vis:
        h.append(Line2D([], [], color=C.EXACT_COLOR, ls="--", lw=C.LW_REF, label="exact operator"))
    top_legend(fig, h)
    C.save(fig, A.out, "fig_rings")


def fig_snapshots(ev):
    p = Path(A.eval) / "trajectories" / f"{C.BY_ID['S2'][1]}.npz"
    if not need(p):
        return
    d = np.load(p)
    lab = d["labels"]
    ro = ev["S2"]["rollout"]
    D = C.arr(ro["set_distance_over_R"])
    tt = C.tstar(ro["time"])                       # t* of every saved step (step x the case's interval)
    steps = [k for k in (0, 60, 120, 180) if k < len(d["x_true"])]
    cen = [d["x_true"][k].mean(0) for k in steps]
    half = [max(np.abs(d["x_true"][k] - c)[:, ax].max() for k, c in zip(steps, cen)) * 1.12 for ax in range(3)]
    hxz = max(half[0], half[2]); hxy = max(half[0], half[1])
    fig = C.figure(C.FULL, 0.45)
    axs = fig.subplots(2, len(steps))
    for j, (k, c) in enumerate(zip(steps, cen)):
        xt, xp = d["x_true"][k], d["x_pred"][k]
        for i, (a0, a1, h) in enumerate(((0, 2, hxz), (0, 1, hxy))):
            ax = axs[i, j]
            ax.scatter(xt[:, a0], xt[:, a1], s=0.64, color="#BBBBBB", lw=0, rasterized=True)
            for r in range(int(lab.max()) + 1):
                m = lab == r
                ax.scatter(xp[m, a0], xp[m, a1], s=0.64, color=C.RING_COLORS[r % 2], lw=0, rasterized=True)
            ax.set_xlim(c[a0] - h, c[a0] + h); ax.set_ylim(c[a1] - h, c[a1] + h); ax.set_aspect("equal")
            if j == 0:
                ax.set_ylabel(r"$z/R_0$" if i == 0 else r"$y/R_0$")
            if i == 1:
                ax.set_xlabel(r"$x/R_0$")
        tk = float(tt[k])
        ttl = rf"$t^* = {tk:.1f}$" if k == 0 else (rf"$t^* = {tk:.1f}$, $D = {D[k]:.3f}$" if np.isfinite(D[k])
                                                   else rf"$t^* = {tk:.1f}$, $D$ n/a")
        axs[0, j].set_title(ttl.replace("= 0.0$", "= 0$"), loc="right", fontsize=7)   # right: clear of the letter
    for i in range(2):
        for j in range(len(steps)):
            C.panel(axs[i, j], "abcdefgh"[i * len(steps) + j])
    h = [Line2D([], [], marker="o", ls="", color="#BBBBBB", ms=2.5, label="reference"),
         Line2D([], [], marker="o", ls="", color=C.RING_COLORS[0], ms=2.5, label="MT-GINO ring 1"),
         Line2D([], [], marker="o", ls="", color=C.RING_COLORS[1], ms=2.5, label="MT-GINO ring 2")]
    top_legend(fig, h)
    C.save(fig, A.out, "fig_snapshots")


def fig_error_growth(ev, ex):
    ids = [c for c in IN if c in ev]
    t = tstar_of(ev, ids[0])
    fig = C.figure(C.FULL, 0.30)
    axs = fig.subplots(1, 3)
    band(axs[0], t, stack(ev, ids, lambda ro: C.arr(ro["set_distance_over_R"])), C.MODEL_COLOR)
    band(axs[0], t, stack(ev, ids, lambda ro: C.arr(ro["persistence_set_distance_over_R"])), C.PERSIST_COLOR, ls=":")
    band(axs[1], t, stack(ev, ids, C.e_ring), C.MODEL_COLOR)
    band(axs[1], t, stack(ev, ids, lambda ro: C.e_ring(ro, True)), C.PERSIST_COLOR, ls=":")
    band(axs[2], t, stack(ev, ids, lambda ro: C.arr(ro["core_ratio"])), C.MODEL_COLOR)
    if ex:
        te = tstar_of(ex, ids[0])
        band(axs[0], te, stack(ex, ids, lambda ro: C.arr(ro["set_distance_over_R"])), C.EXACT_COLOR, ls="--")
        band(axs[1], te, stack(ex, ids, C.e_ring), C.EXACT_COLOR, ls="--")
        band(axs[2], te, stack(ex, ids, lambda ro: C.arr(ro["core_ratio"])), C.EXACT_COLOR, ls="--")
    for eps, lab, va in ((0.1, r"VPT$_{0.1}$", "top"), (0.25, r"VPT$_{0.25}$", "bottom")):
        axs[1].axhline(eps, color="k", ls=":", lw=C.LW_REF)
        # at the right end of the dotted line, in the margin outside the data
        axs[1].annotate(lab, (1.0, eps), xycoords=("axes fraction", "data"), xytext=(2, 0),
                        textcoords="offset points", va="center", ha="left", fontsize=7, annotation_clip=False)
    axs[2].axhline(1.0, color="k", lw=C.LW_REF)
    for ax, lab, letter in zip(axs, (r"$D$", r"$e_{\mathrm{ring}}$", "core thickness ratio"), "abc"):
        ax.set_yscale("log"); ax.set_xlabel(r"$t^*$"); ax.set_ylabel(lab); C.panel(ax, letter)
        ax.set_xlim(t[0], t[-1])
    C.log_decades(axs[0]); C.log_decades(axs[1])
    axs[0].set_ylim(1e-3, None); axs[1].set_ylim(1e-4, None)
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator, ScalarFormatter
    top = max(np.nanmax(l.get_ydata()) for l in axs[2].get_lines() if len(l.get_ydata()) > 2)
    ticks = [v for v in (1, 2, 5, 10) if v <= max(2.0, top * 1.05)]
    axs[2].yaxis.set_major_locator(FixedLocator(ticks)); axs[2].yaxis.set_minor_locator(NullLocator())
    axs[2].yaxis.set_major_formatter(ScalarFormatter()); axs[2].yaxis.set_minor_formatter(NullFormatter())
    h = [Line2D([], [], color=C.MODEL_COLOR, label="MT-GINO"),
         Line2D([], [], color=C.EXACT_COLOR, ls="--", label="exact operator"),
         Line2D([], [], color=C.PERSIST_COLOR, ls=":", label="persistence"),
         Patch(color=C.MODEL_COLOR, alpha=0.2, lw=0, label="range over cases")]
    top_legend(fig, h)
    C.save(fig, A.out, "fig_error_growth")


def direct_label(ax, x, y, text, color):
    fin = np.isfinite(y)
    if fin.any():
        i = np.nonzero(fin)[0][-1]
        ax.annotate(text, (x[i], y[i]), xytext=(2, 0), textcoords="offset points", va="center", ha="left",
                    fontsize=7, color=color, annotation_clip=False)


def fig_transfer(ev, ex):
    fig = C.figure(C.FULL, 0.30)
    axs = fig.subplots(1, 3)
    for ax, pairs in ((axs[0], (("V3", "-", r"V3, $N=2880$"), ("V4", "--", r"V4, $N=5760$"))),
                      (axs[1], (("T6", "-", r"T6, $32^3$"), ("G1", "--", r"G1, $64^3$")))):
        for cid, ls, lab in pairs:
            if cid not in ev:
                continue
            tf = ev[cid]["teacher_forced"]
            t = C.TSTAR * (np.asarray(tf["time"]) - tf["time"][0])
            y = C.arr(tf["u_rel_l2"])
            ax.plot(t, y, ls=ls, color=C.MODEL_COLOR, marker="o" if ls == "-" else "s", ms=2.2,
                    mfc="white" if ls == "--" else C.MODEL_COLOR, mew=0.6)
            direct_label(ax, t, y, cid, C.MODEL_COLOR)
        ax.set_ylabel(r"$\mathcal{E}(\mathbf{u})$")
    if "O4" in ev:
        ro = ev["O4"]["rollout"]
        t = C.tstar(ro["time"]); y = C.e_ring(ro)
        axs[2].plot(t, y, color=C.MODEL_COLOR); direct_label(axs[2], t, y, "MT-GINO", C.MODEL_COLOR)
        if ex and "O4" in ex:
            te = C.tstar(ex["O4"]["rollout"]["time"]); ye = C.e_ring(ex["O4"]["rollout"])
            axs[2].plot(te, ye, color=C.EXACT_COLOR, ls="--"); direct_label(axs[2], te, ye, "exact", C.EXACT_COLOR)
        axs[2].set_yscale("log"); C.log_decades(axs[2]); axs[2].set_ylim(1e-4, None)
    axs[2].set_ylabel(r"$e_{\mathrm{ring}}$ (O4)")
    for ax, letter in zip(axs, "abc"):
        ax.set_xlabel(r"$t^*$"); C.panel(ax, letter)
    C.save(fig, A.out, "fig_transfer")


OOR_STYLE = {"O1": ("-", "o"), "O2": ("--", "s"), "O3": ("-.", "^"), "O4": (":", "D")}


def fig_out_of_regime(ev):
    ids = [c for c in OOR_STYLE if c in ev]
    if not ids:
        print("[skip] fig_out_of_regime: no out-of-regime cases")
        return
    in_mean = float(np.nanmean([C.tf_means(ev[c])["u"] for c in IN if c in ev]))
    fig = C.figure(C.FULL, 0.30)
    axs = fig.subplots(1, 3)
    for cid in ids:
        ls, mk = OOR_STYLE[cid]
        tf = ev[cid]["teacher_forced"]
        kw = dict(ls=ls, marker=mk, ms=2.5, mfc="white", mew=0.6, color=C.MODEL_COLOR)
        axs[0].plot(C.TSTAR * (np.asarray(tf["time"]) - tf["time"][0]), C.arr(tf["u_rel_l2"]), **kw)
        ro = ev[cid]["rollout"]
        t = C.tstar(ro["time"])
        every = max(1, len(t) // 8)
        axs[1].plot(t, C.arr(ro["outside_box_fraction"]), markevery=every, **kw)
        axs[2].plot(t, C.arr(ro["set_distance_over_R"]), markevery=every, **kw)
    axs[0].axhline(in_mean, color="#9A9A9A", lw=C.LW_REF)
    axs[0].annotate("in-regime mean", (1.0, in_mean), xycoords=("axes fraction", "data"), xytext=(0, 2),
                    textcoords="offset points", ha="right", va="bottom", fontsize=7, color="#6A6A6A")
    axs[0].set_yscale("log"); C.log_decades(axs[0]); axs[0].set_ylabel(r"$\mathcal{E}(\mathbf{u})$")
    axs[1].set_ylabel("fraction outside the latent box")
    axs[2].set_yscale("log"); C.log_decades(axs[2]); axs[2].set_ylabel(r"$D$"); axs[2].set_ylim(1e-3, None)
    for ax, letter in zip(axs, "abc"):
        ax.set_xlabel(r"$t^*$"); C.panel(ax, letter)
    top_legend(fig, [Line2D([], [], ls=OOR_STYLE[c][0], marker=OOR_STYLE[c][1], ms=2.5, mfc="white",
                            color=C.MODEL_COLOR, label=c) for c in ids])
    NUMBERS["fig_out_of_regime"] = {"in_regime_mean_E_u": in_mean}
    C.save(fig, A.out, "fig_out_of_regime")


# ======================================================================= Section 10
def fig_windows(windows):
    if not need(windows):
        return
    W = [w for w in json.loads(Path(windows).read_text())["windows"] if C.keep_window(w)]
    fig = C.figure(C.HALF, 0.75)
    ax = fig.subplots()
    out = {}
    for op, col, ls, lab in (("model", C.MODEL_COLOR, "-", "MT-GINO"), ("exact", C.EXACT_COLOR, "--", "exact operator")):
        ws = [w for w in W if w["operator"] == op]
        if not ws:
            continue
        M = np.array([w["e_ring"] for w in ws], dtype=float)
        n = np.arange(M.shape[1])
        with np.errstate(all="ignore"):
            med, lo, hi = np.nanmedian(M, 0), np.nanpercentile(M, 10, 0), np.nanpercentile(M, 90, 0)
        ax.fill_between(n[1:], lo[1:], hi[1:], color=col, alpha=0.2, lw=0)
        ax.plot(n[1:], med[1:], color=col, ls=ls, label=f"{lab}")
        out[op] = {"n_windows": len(ws)}
        if op == "model":
            fit = C.fit_growth(n[1:], med[1:])
            out["fit"] = fit
            nn = np.linspace(1, n[-1], 200)
            ax.plot(nn, fit["a"] * (np.exp(fit["lambda"] * nn) - 1), color="k", ls=(0, (1, 1.5)), lw=0.8,
                    zorder=5)                                    # dotted, on top of the median it follows
    ax.set_yscale("log"); C.log_decades(ax)
    ax.set_xlabel("intervals"); ax.set_ylabel(r"$e_{\mathrm{ring}}$")
    top_legend(fig, [Line2D([], [], color=C.MODEL_COLOR, label="MT-GINO"),
                     Line2D([], [], color=C.EXACT_COLOR, ls="--", label="exact operator"),
                     Line2D([], [], color="k", ls=(0, (1, 1.5)), lw=0.8, label="fit")])
    NUMBERS["fig_windows"] = out
    C.save(fig, A.out, "fig_windows")


def _crossover(N1, y1, N2, y2):
    """First N where curve 1 drops below curve 2 (log-log interpolation on the common N)."""
    common = sorted(set(N1) & set(N2))
    a = dict(zip(N1, y1)); b = dict(zip(N2, y2))
    r = [np.log(a[n] / b[n]) for n in common]
    for i in range(1, len(common)):
        if r[i - 1] > 0 >= r[i]:
            f = r[i - 1] / (r[i - 1] - r[i])
            return float(np.exp(np.log(common[i - 1]) + f * (np.log(common[i]) - np.log(common[i - 1]))))
    return None


def slope_triangle(ax, x0, y0, slope, width=0.35, label=None):
    """Short slope triangle in log-log axes (width in decades)."""
    x1 = x0 * 10 ** width
    y1 = y0 * 10 ** (slope * width)
    ax.plot([x0, x1, x1, x0], [y0, y0, y1, y0], color="k", lw=0.5)
    ax.text(x1 * 1.05, np.sqrt(y0 * y1), label or f"{slope}", fontsize=7, va="center", ha="left")


def fig_cost(timing):
    """Time per saved interval (evolve dt AND reconstruct (u, grad u) on a grid), brief section 2 fig_cost."""
    if not need(timing):
        return
    T = json.loads(Path(timing).read_text())
    F = json.loads(Path(A.fmm).read_text()) if A.fmm and Path(A.fmm).is_file() else None
    if not T.get("frame"):
        print("[skip] fig_cost: timing.json has no per-frame data (re-run R6)")
        return
    fig = C.figure(C.FULL, 0.36)
    a, b = fig.subplots(1, 2)
    series = [(T, "model_fixed_sigma", C.MODEL_COLOR, "-", "o"),
              (T, "direct", C.EXACT_COLOR, "--", "s"),
              (F, "fmm_fixed_sigma", C.REF_COLOR, "-", "^")]
    cur = {}
    for src, name, col, ls, mk in series:
        if not src:
            continue
        r = [x for x in src.get("frame", []) if x["series"] == name and x.get("median_s") is not None]
        if r:
            cur[name] = ([x["N"] for x in r], [x["median_s"] for x in r])
            a.plot(*cur[name], color=col, ls=ls, marker=mk, ms=C.MS)
    for src, name, col, mk in ((T, "model_overlap_preserving", C.MODEL_COLOR, "o"),
                               (F, "fmm_overlap_preserving", C.REF_COLOR, "^")):
        if not src:
            continue
        r = [x for x in src.get("frame", []) if x["series"] == name and x.get("median_s") is not None]
        if r:
            cur[name] = ([x["N"] for x in r], [x["median_s"] for x in r])
            a.plot(*cur[name], color=col, ls=":", lw=C.LW_REF, marker=mk, ms=C.MS, mfc="white", mew=0.6)
    a.set_xscale("log"); a.set_yscale("log"); C.log_decades(a); C.log_decades(a, "x")
    a.axvspan(1000, 5760, color="#EEEEEE", lw=0, zorder=0)
    a.text(5760 / 1.08, 0.97, "tested\nrange", transform=blended_transform_factory(a.transData, a.transAxes),
           ha="right", va="top", fontsize=7, color="#6A6A6A", linespacing=1.0)
    cross = {}
    if "model_fixed_sigma" in cur and "direct" in cur:
        nx = _crossover(*cur["model_fixed_sigma"], *cur["direct"])      # first N where MT-GINO is faster
        cross["fixed_sigma"] = nx
        if nx:                                       # MT-GINO (fixed sigma) becomes faster than direct summation
            a.axvline(nx, color="k", ls=":", lw=C.LW_REF)
            a.text(nx / 1.03, 0.2, "crossover", transform=blended_transform_factory(a.transData, a.transAxes),
                   rotation=90, ha="right", va="bottom", fontsize=7, color="#6A6A6A")   # free band between curves
    if "model_overlap_preserving" in cur and "direct" in cur:
        cross["overlap_preserving"] = _crossover(*cur["model_overlap_preserving"], *cur["direct"])
    if "direct" in cur:
        Nd, yd = cur["direct"]
        slope_triangle(a, Nd[-2] * 1.3, yd[-2] * 0.25, 2)
    if "model_overlap_preserving" in cur:
        Nm, ym = cur["model_overlap_preserving"]
        slope_triangle(a, Nm[-3], ym[-3] * 0.3, 1)
    a.set_xlim(1000, None)
    ng = T["meta"]["frame"]["frame_grid"]
    a.set_xlabel("particles $N$"); a.set_ylabel("time per frame (s)")
    for src, name, col, ls, mk in ((T, "model", C.MODEL_COLOR, "-", "o"), (T, "direct", C.EXACT_COLOR, "--", "s"),
                                   (F, "fmm", C.REF_COLOR, "-", "^")):
        if not src:
            continue
        r = [x for x in src.get("frame_grid", []) if x["series"] == name and x.get("median_s") is not None]
        if r:
            b.plot([x["M"] for x in r], [x["median_s"] for x in r], color=col, ls=ls, marker=mk, ms=C.MS)
    b.set_xscale("log"); b.set_yscale("log"); C.log_decades(b); C.log_decades(b, "x")
    b.set_xlabel("grid nodes $M$"); b.set_ylabel("time per frame (s)")
    C.panel(a, "a"); C.panel(b, "b")
    h = [Line2D([], [], color=C.MODEL_COLOR, marker="o", ms=C.MS, label="MT-GINO (GPU)"),
         Line2D([], [], color=C.EXACT_COLOR, ls="--", marker="s", ms=C.MS, label="direct summation (GPU)"),
         Line2D([], [], color=C.REF_COLOR, marker="^", ms=C.MS, label="FMM, FLOWVPM (CPU)"),
         Line2D([], [], color="#6A6A6A", ls=":", lw=C.LW_REF, marker="o", mfc="white", ms=C.MS,
                label="overlap-preserving refinement (open symbols)")]
    top_legend(fig, h)
    NUMBERS["fig_cost"] = {"crossover_with_direct_N": cross, "frame_grid": ng, "gpu": T["meta"]["gpu"],
                           "cpu": (F or {}).get("meta", {}).get("cpu"), "threads": (F or {}).get("meta", {}).get("threads"),
                           "frame_definition": T["meta"]["frame"]}
    C.save(fig, A.out, "fig_cost")


def fig_stage3(ev, s12, s12p):
    if s12 is None or s12p is None:
        print("[skip] fig_stage3: needs --s2ck and --s2ck-proj evaluations")
        return
    ids = [c for c in IN if c in ev and c in s12 and c in s12p]
    t = tstar_of(ev, ids[0])
    fig = C.figure(C.FULL, 0.30)
    axs = fig.subplots(1, 3)
    asym = lambda ro: np.nanmean(C.arr(ro["ring_asym_pred"]), 1)          # noqa: E731
    for evx, col, lab in ((s12, C.STAGE12_COLOR, "stages 1-2"), (s12p, C.PROJ_COLOR, "stages 1-2 + projection"),
                          (ev, C.MODEL_COLOR, "MT-GINO")):
        band(axs[0], t, stack(evx, ids, lambda ro: C.arr(ro["set_distance_over_R"])), col, label=lab)
        band(axs[1], t, stack(evx, ids, lambda ro: C.arr(ro["core_ratio"])), col)
        band(axs[2], t, stack(evx, ids, asym), col)
    axs[1].axhline(1.0, color="k", lw=C.LW_REF)
    for ax, lab, letter, lg in zip(axs, (r"$D$", "core ratio", "ring asymmetry"), "abc", (True, True, False)):
        if lg:
            ax.set_yscale("log"); C.log_decades(ax)
        ax.set_xlabel(r"$t^*$"); ax.set_ylabel(lab); C.panel(ax, letter); ax.set_xlim(t[0], t[-1])
    top_legend(fig, [Line2D([], [], color=C.STAGE12_COLOR, label="stages 1–2"),
                     Line2D([], [], color=C.PROJ_COLOR, label="stages 1–2 + projection"),
                     Line2D([], [], color=C.MODEL_COLOR, label="MT-GINO")])
    C.save(fig, A.out, "fig_stage3")


# ======================================================================= Section 11
def fig_interp(adir):
    """Sec. 11, one figure from existing analysis outputs (no model run): (a) linear probes of the latent field
    per Fourier layer (latent_probes.py), (b) learned single-particle radial kernel against exact
    (greens_function.py), (c) learned near-field profile against exact (nearfield_profile.py)."""
    adir = Path(adir) if adir else None
    files = [adir / f for f in ("latent_probes.json", "greens_function.json", "nearfield_profile.json")] if adir else [None]
    if not need(*files):
        return
    P, G, Nf = (json.loads(f.read_text()) for f in files)
    fig = C.figure(C.FULL, 0.32)
    a, b, c = fig.subplots(1, 3)
    # (a) probes
    layers = P["layers"]
    xs = np.arange(len(layers))
    style = {"omega": ("#D55E00", "-", "o", r"$\boldsymbol{\omega}$"), "u": (C.MODEL_COLOR, "-", "o", r"$\mathbf{u}$"),
             "u_far": ("#56B4E9", "--", "s", r"$\mathbf{u}_{\mathrm{far}}$"), "psi": ("#009E73", "-", "^", r"$\boldsymbol{\psi}$")}
    hs = []
    for tn in P["targets"]:
        col, ls, mk, lab = style[tn]
        hs.append(a.plot(xs, [P["probe"][ln][tn]["test"] for ln in layers], color=col, ls=ls, marker=mk, ms=C.MS,
                         mfc="white" if tn == "u_far" else col, mew=0.7, label=lab)[0])
    a.set_xticks(xs)
    a.set_xticklabels(["lift" if l == "0" else ("latent" if l == "out" else l) for l in layers])
    a.set_ylim(0, 1); a.set_xlim(-0.3, len(layers) - 0.7)
    a.set_xlabel("Fourier layer"); a.set_ylabel("probe error")
    # (b) Green's function: radial kernel -a.r_hat, median and 10-90 % band, against exact
    bins = G["bins"]
    rho = np.array([q["rho"] for q in bins])
    med = np.array([-q["a_dot_rhat"][0] for q in bins])
    lo = np.array([-q["a_dot_rhat"][2] for q in bins]); hi = np.array([-q["a_dot_rhat"][1] for q in bins])
    ex = np.array([-q["exact_q_r"] for q in bins])
    floor = 1e-2 * ex.min()                                       # band below the floor = sign changes
    b.fill_between(rho, np.clip(lo, floor, None), np.clip(hi, floor, None), color=C.MODEL_COLOR, alpha=0.2, lw=0)
    b.plot(rho, np.where(med > 0, med, np.nan), color=C.MODEL_COLOR, lw=C.LW_DATA)
    b.plot(rho, ex, color=C.REF_COLOR, lw=C.LW_REF)
    b.set_xscale("log"); b.set_yscale("log"); C.log_decades(b); C.log_decades(b, "x")
    b.set_ylim(floor, 3 * ex.max()); b.set_xlim(rho[0], rho[-1])
    b.set_xlabel(r"$r/\sigma$"); b.set_ylabel("radial kernel")
    # (c) near-field profile on [0, 4]
    cv = Nf["curve"]
    r = np.asarray(cv["rho"])
    c.plot(r, cv["a_star"], color=C.REF_COLOR, lw=C.LW_REF)
    c.plot(r, cv["mix"], color=C.MODEL_COLOR, lw=C.LW_DATA)
    c.axhline(0, color="#BBBBBB", lw=0.4, zorder=0)
    c.set_xlim(0, 4); c.set_xlabel(r"$r/\sigma$"); c.set_ylabel("near-field profile")
    rc = float(Nf["rc_over_sigma"])
    for ax in (b, c):
        ax.axvline(rc, color="k", ls=":", lw=C.LW_REF)
    b.annotate("cutoff", (rc, 1.0), xycoords=("data", "axes fraction"), xytext=(2, -2), textcoords="offset points",
               ha="left", va="top", fontsize=7, color="#6A6A6A")
    for ax, letter in zip((a, b, c), "abc"):
        C.panel(ax, letter)
    top_legend(fig, hs + [Line2D([], [], color=C.MODEL_COLOR, lw=C.LW_DATA, label="MT-GINO"),
                          Line2D([], [], color=C.REF_COLOR, lw=C.LW_REF, label="exact")])
    NUMBERS["fig_interp"] = {"sources": [str(f) for f in files], "rc_over_sigma": rc}
    C.save(fig, A.out, "fig_interp")


# ======================================================================= Appendices
def figA_training(h12, h3):
    if not need(h12):
        return
    H = json.loads(Path(h12).read_text())
    H3 = json.loads(Path(h3).read_text()) if h3 and Path(h3).is_file() else []
    n12 = len(H)
    ep = np.arange(1, n12 + len(H3) + 1)
    rows = H + H3
    g = lambda k: np.array([np.nan if r.get(k) is None else r.get(k) for r in rows], dtype=float)  # noqa: E731
    op_epochs = sum(1 for r in H if r.get("phase") == "operator") or 30
    fig = C.figure(C.FULL, 0.30)
    a, b = fig.subplots(1, 2)
    for key, ls in (("grid_u", "-"), ("particle_u", "--"), ("gamma_rate", ":")):
        a.plot(ep, np.sqrt(g("train_" + key)), color="#9A9A9A", ls=ls, lw=C.LW_REF)
        a.plot(ep, g("val_" + key), color=C.MODEL_COLOR, ls=ls)
    for key, ls in (("step_x", "-"), ("step_gamma", "--")):
        b.plot(ep, np.sqrt(g("train_" + key)), color="#9A9A9A", ls=ls, lw=C.LW_REF)
        b.plot(ep, g("val_" + key), color=C.MODEL_COLOR, ls=ls)
    # training: sqrt of the loss as optimised (relative squared errors; dynamics: mean over the H-interval
    # rollout window); validation: relative L2 error (operator terms on the validation frames, dynamics over one
    # saved interval).
    a.set_ylabel("operator error"); b.set_ylabel("dynamics error")
    for ax, letter in zip((a, b), "ab"):
        ax.set_yscale("log"); C.log_decades(ax); ax.set_xlabel("epoch"); C.panel(ax, letter)
        ax.set_xlim(0.5, ep[-1] + 0.5)
        for xb in (op_epochs + 0.5, n12 + 0.5):
            ax.axvline(xb, color="k", lw=0.5)
        tr = blended_transform_factory(ax.transData, ax.transAxes)
        for x0, x1, k in ((0.5, op_epochs + 0.5, 1), (op_epochs + 0.5, n12 + 0.5, 2), (n12 + 0.5, ep[-1] + 0.5, 3)):
            if x1 > x0:
                ax.text(0.5 * (x0 + x1), 1.0, f"stage {k}", transform=tr, ha="center", va="bottom", fontsize=7)
    # colours (training / validation): one shared legend above the figure; line styles: one legend per panel,
    # above that panel's stage labels
    top_legend(fig, [Line2D([], [], color="#9A9A9A", lw=C.LW_REF, label="training"),
                     Line2D([], [], color=C.MODEL_COLOR, label="validation")])
    for ax, items in ((a, (("-", r"grid $\mathbf{u}$"), ("--", r"particle $\mathbf{u}$"), (":", r"rate $\mathbf{s}$"))),
                      (b, (("-", "positions"), ("--", "circulations")))):
        ax.legend(handles=[Line2D([], [], color="k", ls=ls, lw=C.LW_DATA, label=lab) for ls, lab in items],
                  loc="lower center", bbox_to_anchor=(0.5, 1.07), ncol=len(items), frameon=False,
                  handlelength=2.2, columnspacing=1.0, borderaxespad=0)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator
    lo, hi = b.get_ylim()
    tk = [v for v in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0) if lo <= v <= hi]
    if len(tk) >= 2:                                 # under two decades: plain ticks rather than one power of ten
        b.yaxis.set_major_locator(FixedLocator(tk)); b.yaxis.set_minor_locator(NullLocator())
        b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); b.yaxis.set_minor_formatter(NullFormatter())
    NUMBERS["figA_training"] = {"stage1_epochs": op_epochs, "stage2_epochs": n12 - op_epochs, "stage3_epochs": len(H3),
                                "stage3_hours": sum(r.get("time_s", 0) for r in H3) / 3600,
                                "stages12_hours": sum(r.get("time_s", 0) for r in H) / 3600}
    C.save(fig, A.out, "figA_training")


def figA_all_cases_rings(ev, ex):
    ids = [c for c in C.ORDER if c in ev]
    ncol = 5
    nblk = int(np.ceil(len(ids) / ncol))
    fig = C.figure(C.FULL, 1.2)
    gs = fig.add_gridspec(2 * nblk, ncol)
    for bi in range(nblk):
        blk = ids[bi * ncol:(bi + 1) * ncol]
        axs = [[fig.add_subplot(gs[2 * bi + i, j]) for j in range(len(blk))] for i in range(2)]
        for j in range(len(blk)):
            axs[1][j].sharex(axs[0][j])
        ring_panels(fig, axs, ev, ex, blk, False)
        for j, cid in enumerate(blk):
            axs[0][j].set_title(cid, pad=7)
            axs[0][j].tick_params(labelbottom=False)
            axs[1][j].set_xlabel(r"$t^*$")
        axs[0][0].set_ylabel(r"$\Delta z_k/R_0$"); axs[1][0].set_ylabel(r"$R_k/R_0$")
    top_legend(fig, [Line2D([], [], color=C.REF_COLOR, lw=C.LW_REF, label="reference"),
                     Line2D([], [], color=C.RING_COLORS[0], label="MT-GINO ring 1"),
                     Line2D([], [], color=C.RING_COLORS[1], label="MT-GINO ring 2")])
    C.save(fig, A.out, "figA_all_cases_rings")


def figA_all_cases_errors(ev, ex):
    ids = [c for c in C.ORDER if c in ev]
    ncol = 5
    nrow = int(np.ceil(len(ids) / ncol))
    fig = C.figure(C.FULL, 0.19 * nrow)
    axs = np.atleast_2d(fig.subplots(nrow, ncol, sharey=True)).ravel()
    for ax, cid in zip(axs, ids):
        ro = ev[cid]["rollout"]
        t = C.tstar(ro["time"])
        ax.plot(t, C.arr(ro["set_distance_over_R"]), color=C.MODEL_COLOR)
        ax.plot(t, C.arr(ro["persistence_set_distance_over_R"]), color=C.PERSIST_COLOR, ls=":")
        if ex and cid in ex:
            re = ex[cid]["rollout"]
            ax.plot(C.tstar(re["time"]), C.arr(re["set_distance_over_R"]), color=C.EXACT_COLOR, ls="--")
        ax.set_yscale("log"); C.log_decades(ax); ax.set_title(cid, pad=2); ax.set_xlim(t[0], t[-1])
        ax.set_ylim(1e-3, 30)
    for ax in axs[len(ids):]:
        ax.axis("off")
    for i in range(0, len(axs), ncol):
        axs[i].set_ylabel(r"$D$")
    for j in range(ncol):
        used = list(range(j, len(ids), ncol))
        if used:
            axs[used[-1]].set_xlabel(r"$t^*$")
    top_legend(fig, [Line2D([], [], color=C.MODEL_COLOR, label="MT-GINO"),
                     Line2D([], [], color=C.EXACT_COLOR, ls="--", label="exact operator"),
                     Line2D([], [], color=C.PERSIST_COLOR, ls=":", label="persistence")])
    C.save(fig, A.out, "figA_all_cases_errors")


def fig_latent(lat_dir):
    """Sec. 11.6: PC1-PC3 of the projected latent field (the field the decoder samples) on y = 0 for S2 at three
    frames; PCs from the pooled nodes of the three frames; RdBu_r, symmetric per row, one colour bar per row;
    explained variance per PC on the left.  Data: export_latents.py (R7) with the paper model."""
    p = Path(lat_dir) / "latents.npz" if lat_dir else None
    if p is None or not p.is_file():
        print(f"[skip] fig_latent: {p} missing")
        return
    d = np.load(p)
    keys = sorted({f[:-len("_latent")] for f in d.files if f.endswith("_latent") and f.startswith("S2_")},
                  key=lambda k: int(k.split("_f")[1]))
    half = d["box_half"]
    Ls = [d[k + "_latent"].astype(np.float64) for k in keys]           # [W, nz, ny, nx]
    W = Ls[0].shape[0]
    X = np.concatenate([L.reshape(W, -1).T for L in Ls])
    mu = X.mean(0)
    _, sv, Vt = np.linalg.svd(X - mu, full_matrices=False)
    var = sv ** 2 / (sv ** 2).sum()
    pcs = Vt[:3]
    slices = []
    for L in Ls:
        P = np.einsum("cw,wzyx->czyx", pcs, L - mu[:, None, None, None])
        ny = P.shape[2]
        slices.append(P[:, :, ny // 2 - 1:ny // 2 + 1, :].mean(2) if ny % 2 == 0 else P[:, :, ny // 2, :])
    # height 0.55 FULL as in the brief; fixed-aspect panels need only ~0.6 FULL of width (wider = blank margins)
    fig = plt.figure(figsize=(0.6 * C.FULL, 0.55 * C.FULL), layout="compressed")
    axs = fig.subplots(3, len(keys), sharex=True, sharey=True)
    for i in range(3):
        v = max(np.abs(sl[i]).max() for sl in slices)
        for j, (k, sl) in enumerate(zip(keys, slices)):
            ax = axs[i, j]
            nz, nx = sl.shape[1:]
            xs = np.linspace(-half[0], half[0], nx) / C.R0_NOMINAL
            zs = np.linspace(-half[2], half[2], nz) / C.R0_NOMINAL
            im = ax.pcolormesh(xs, zs, sl[i], cmap="RdBu_r", vmin=-v, vmax=v, shading="auto", rasterized=True)
            xp = (d[k + "_x"] - d[k + "_center"]) / C.R0_NOMINAL
            m = np.abs(xp[:, 1]) < 0.15
            ax.scatter(xp[m, 0], xp[m, 2], s=0.15, c="k", lw=0)
            ax.set_aspect("equal")
            ax.set_xticks([-2, 0, 2])
            ax.set_yticks([-2, 0, 2])
            ax.tick_params(labelbottom=(i == 2), labelleft=(j == 0))
            if i == 0:
                ax.set_title(rf"S2, $t^\ast={float(d[k + '_tstar']):.1f}$")
            if j == 0:
                ax.set_ylabel(f"PC{i + 1} ({100 * var[i]:.0f}%)\n" r"$(z-z_c)/R_0$")
            if i == 2:
                ax.set_xlabel(r"$(x-x_c)/R_0$")
        cb = fig.colorbar(im, ax=list(axs[i, :]), fraction=0.02, pad=0.01)
        cb.ax.tick_params(labelsize=6)
    NUMBERS["fig_latent"] = {"frames": keys, "explained_variance_pc1_3": [float(v) for v in var[:3]],
                             "explained_variance_cum3": float(var[:3].sum()), "channels": int(W)}
    C.save(fig, A.out, "fig_latent")


ev_global = None


def main():
    global A, ev_global
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", required=True, help="R1 evaluation of the paper model (all 19 cases, trajectories)")
    ap.add_argument("--exact", default=None, help="R2 exact operator, model's substeps")
    ap.add_argument("--s2ck", default=None, help="stage-2 checkpoint evaluation (fig_stage3)")
    ap.add_argument("--s2ck-proj", default=None, help="stage-2 checkpoint + net-circulation projection (fig_stage3)")
    ap.add_argument("--windows", default=None)
    ap.add_argument("--timing", default=None)
    ap.add_argument("--fmm", default=None)
    ap.add_argument("--history-s12", default=None, help="history.json of the stage 1-2 run")
    ap.add_argument("--history-s3", default=None, help="history.json of the stage-3 (fine-tune) run")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--latents", default=None, help="export_latents.py output dir (fig_latent)")
    ap.add_argument("--analysis", default=str(C.ROOT / ".experiments/paper_ft/analysis"),
                    help="latent_probes.json, greens_function.json, nearfield_profile.json (fig_interp)")
    ap.add_argument("--data-root", default=str(C.ROOT / "processed_data/vortex_rings_v2"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None)
    A = ap.parse_args()
    ev = ev_global = C.load_eval(A.eval)
    opt = lambda p: C.load_eval(p) if p and (Path(p) / "metrics.json").is_file() else None  # noqa: E731
    ex, s12, s12p = opt(A.exact), opt(A.s2ck), opt(A.s2ck_proj)
    jobs = {"fig_fields": lambda: fig_fields(ev), "fig_tf_accuracy": lambda: fig_tf_accuracy(ev),
            "fig_parity": fig_parity, "fig_rings": lambda: fig_rings(ev, ex),
            "fig_snapshots": lambda: fig_snapshots(ev), "fig_error_growth": lambda: fig_error_growth(ev, ex),
            "fig_transfer": lambda: fig_transfer(ev, ex), "fig_out_of_regime": lambda: fig_out_of_regime(ev),
            "fig_windows": lambda: fig_windows(A.windows), "fig_cost": lambda: fig_cost(A.timing),
            "fig_stage3": lambda: fig_stage3(ev, s12, s12p),
            "figA_training": lambda: figA_training(A.history_s12, A.history_s3),
            "figA_all_cases_rings": lambda: figA_all_cases_rings(ev, ex),
            "figA_all_cases_errors": lambda: figA_all_cases_errors(ev, ex),
            "fig_latent": lambda: fig_latent(A.latents),
            "fig_interp": lambda: fig_interp(A.analysis)}
    numbers_path = Path(A.out) / "figure_numbers.json"
    if numbers_path.is_file():
        NUMBERS.update(json.loads(numbers_path.read_text()))
    for key, fn in jobs.items():
        if A.only and key not in A.only:
            continue
        print(f"== {key}")
        try:
            fn()
        except Exception as exc:  # one failing figure should not stop the others
            import traceback
            traceback.print_exc()
            print(f"[error] {key}: {exc}")
    Path(A.out).mkdir(parents=True, exist_ok=True)
    numbers_path.write_text(json.dumps(NUMBERS, indent=1, default=float))


if __name__ == "__main__":
    main()
