"""Paper figures P01, P03-P14, P16-P19 of the revision instructions (vector PDF + PNG preview).

    python scripts/paper/figures.py --eval-all $EV/all --exact $EV/exact_sub2 --windows $PAPER/measurements/windows.json \
        --timing $PAPER/measurements/timing.json --latents $PAPER/measurements/latents --history $RUN/history.json \
        --checkpoint $CKPT --out $PAPER/figures [--only P04 P07]

Needs: R1 evaluation (with --save-trajectories), R2 exact-operator evaluation, R5 windows, R6 timing, R7
latents; P01, P04 and P06 decode fields with the checkpoint (GPU or CPU).  A figure whose input is missing
is skipped with a message.  Field panels (P01, P04) are evaluated on a fine y = 0 plane (the exact field by
direct Biot-Savart summation of the true particles, the model by decoding at the same points); the printed
relL2 is the error on the full Eulerian target grid of the frame.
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
from matplotlib.lines import Line2D  # noqa: E402

A = None   # parsed args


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


def load_case(cid, fields=True):
    torch = lazy_torch()
    from gino.data.vortex_frames import CaseData
    e = dict(C.manifest_entries(A.data_root, (cid,)))[cid]
    dev = torch.device(A.device)
    return CaseData(Path(A.data_root) / e["file"], dev, fields, "cpu")


def plane_fields(x, g, s, X, Z, model=None):
    """|u| and omega_y on the y = 0 plane at points (X, Z): exact (model=None) or decoded."""
    torch = lazy_torch()
    from gino.data.vortex_raw import winckelmans_velocity_jacobian
    from gino.training.vortex_trainer import decode_chunked, vorticity_from_jacobian
    q = torch.stack((torch.as_tensor(X.ravel()), torch.zeros(X.size, dtype=torch.float64),
                     torch.as_tensor(Z.ravel())), -1).to(x.device, x.dtype)
    with torch.no_grad():
        if model is None:
            u, J = winckelmans_velocity_jacobian(q, x, g, s, chunk=2048)
        else:
            u, J = decode_chunked(model, model.encode(x, g, s), q, chunk=16384)
        w = vorticity_from_jacobian(J)
    return u.norm(dim=-1).cpu().numpy().reshape(X.shape), w[:, 1].cpu().numpy().reshape(X.shape)


def ring_labels(case):
    from evaluate_vortex import ring_labels_for
    lab, n = ring_labels_for(case)
    return lab.cpu().numpy(), n


def frame_at_tstar(case, ts):
    t = C.TSTAR * (case.time.cpu().numpy() - float(case.time[0]))
    return int(np.argmin(np.abs(t - ts))), t


def hbar(fig, axes, mappable, label, gap=0.075, height=0.016):
    """Horizontal colour bar below a group of (equal-aspect) axes, placed after the layout is fixed."""
    fig.canvas.draw()
    axes = list(np.ravel(axes))
    boxes = [ax.get_position() for ax in axes]
    x0, x1 = min(b.x0 for b in boxes), max(b.x1 for b in boxes)
    y0 = min(b.y0 for b in boxes)
    cax = fig.add_axes([x0 + 0.1 * (x1 - x0), y0 - gap, 0.8 * (x1 - x0), height])
    cb = fig.colorbar(mappable, cax=cax, orientation="horizontal")
    cb.set_label(label, labelpad=1)
    cb.ax.tick_params(labelsize=6)
    return cb


# --------------------------------------------------------------------- P01
def p01():
    if not need(A.checkpoint):
        return
    torch = lazy_torch()
    case = load_case("T6", False)
    lab, _ = ring_labels(case)
    fig, axs = plt.subplots(2, 3, figsize=(C.FULL, 4.6), sharex=True)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.94, bottom=0.2, hspace=0.12, wspace=0.25)
    ims = []
    for j, ts in enumerate((0.0, 8.0, 16.0)):
        f, t = frame_at_tstar(case, ts)
        x, g, s = case.frame(f)
        xn, gn = x.cpu().numpy(), g.cpu().numpy()
        zc = float(np.average(xn[:, 2], weights=np.linalg.norm(gn, axis=1)))
        ax = axs[0, j]
        for k in range(2):
            m = lab == k
            ax.scatter(xn[m, 0], xn[m, 2], s=0.4, color=C.RING_COLORS[k], lw=0, rasterized=True)
        sel = np.arange(0, len(xn), 20)
        gs = gn[sel] / np.abs(gn).max() * 0.25
        ax.quiver(xn[sel, 0], xn[sel, 2], gs[:, 0], gs[:, 2], angles="xy", scale_units="xy", scale=1, width=0.003,
                  color="k", alpha=0.6)
        ax.set_title(rf"$t^\ast={t[f]:.1f}$")
        X, Z = np.meshgrid(np.linspace(-2.2, 2.2, 177), np.linspace(zc - 2.0, zc + 2.0, 161))
        sp, _ = plane_fields(x, g, s, X, Z)
        ims.append((axs[1, j], X, Z, sp))
        for a in axs[:, j]:
            a.set_ylim(zc - 2.0, zc + 2.0); a.set_aspect("equal"); a.grid(False)
    vmax = max(np.percentile(sp, 99.5) for *_, sp in ims)
    for ax, X, Z, sp in ims:
        im = ax.pcolormesh(X, Z, sp, cmap="Blues", vmin=0, vmax=vmax, shading="auto", rasterized=True)
        ax.set_xlabel(r"$x/R_0$")
    axs[0, 0].set_ylabel(r"$z/R_0$"); axs[1, 0].set_ylabel(r"$z/R_0$")
    axs[0, 0].text(-0.38, 0.5, "Lagrangian evolution", transform=axs[0, 0].transAxes, rotation=90, va="center", ha="center")
    axs[1, 0].text(-0.38, 0.5, "Eulerian reconstruction", transform=axs[1, 0].transAxes, rotation=90, va="center", ha="center")
    C.panel(axs[0, 0], "a"); C.panel(axs[1, 0], "b")
    hbar(fig, axs[1, :], im, r"$|\mathbf{u}|$ (exact, $y=0$)", gap=0.1)
    C.save(fig, A.out, "schematic_vortex_rings")


# --------------------------------------------------------------------- P03
def p03():
    fig = plt.figure(figsize=(0.8 * C.FULL, 2.9))
    ax = fig.add_axes([0.08, 0.14, 0.52, 0.8])
    marker = {"train": ("o", "none"), "val": ("s", None), "test_in": ("D", None), "test_oor": ("^", None),
              "grid64": ("x", None)}
    offs = {"T4": -0.07, "V1": 0.07, "V3": -0.07, "V4": 0.07, "T6": -0.07, "G1": 0.07}
    seen = set()
    for cid, _, g, d, r, n, *_ in C.CASES:
        if d is None or cid == "O2":
            continue
        mk, face = marker[g]
        col = C.GROUP_COLORS[g]
        area = 14 * n / 1440
        ax.scatter(d + offs.get(cid, 0.0), r, s=area, marker=mk, facecolors=(face or col) if mk != "x" else col,
                   edgecolors=col, linewidths=0.9, label=None if g in seen else C.GROUP_LABELS[g], zorder=3)
        seen.add(g)
        lab_off = {"V3": (-4, 3, "right"), "V4": (0, -11, "center"), "T6": (0, 6, "center"), "G1": (4, 3, "left"),
                   "T4": (-4, 3, "right"), "V1": (4, 3, "left")}
        dx, dy, ha = lab_off.get(cid, (3, 4, "left"))
        ax.annotate(cid, (d + offs.get(cid, 0.0), r), xytext=(dx, dy), textcoords="offset points", fontsize=6, ha=ha)
    ax.add_patch(plt.Rectangle((0.75, 0.5), 1.25, 0.5, fill=False, ls="--", lw=0.8, color="#52514e"))
    ax.set_xlabel(r"$d/R_0$"); ax.set_ylabel(r"$\Gamma_2/\Gamma_1$")
    ax.set_xlim(0.5, 2.75); ax.set_ylim(0.15, 1.12)
    for n, lab in ((1440, "N=1440"), (2880, "N=2880"), (5760, "N=5760")):
        ax.scatter([], [], s=14 * n / 1440, marker="o", facecolors="none", edgecolors="k", lw=0.6, label=lab)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=6.5)
    txt = ("Not in the plane:\n"
           r"T8  isolated ring, $\Gamma=20$, $\sigma/R_0=0.08$, $N$=2880" "\n"
           r"O2  counter-rotating side-by-side pair," "\n" r"      lateral spacing 5, $\Gamma_2/\Gamma_1=-1$" "\n"
           r"O3  toroidal ring, $\Gamma=20$, $\sigma/R_0=0.15$, $N$=5140" "\n"
           r"O4  perturbed ring (mode 3), $\Delta t/4$")
    fig.text(0.62, 0.14, txt, fontsize=6.5, va="bottom", ha="left",
             bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#cccccc", lw=0.6))
    C.save(fig, A.out, "fig_dataset")


# --------------------------------------------------------------------- P04
def p04():
    if not need(A.checkpoint):
        return
    torch = lazy_torch()
    from evaluate_vortex import decode_field, rel_l2
    model, dev = model_and_device()
    case = load_case("S2", True)
    frames = (20, 40, 70)
    rows = []
    for f in frames:
        x, g, s = case.frame(f)
        xn, gn = x.cpu().numpy(), g.cpu().numpy()
        zc = float(np.average(xn[:, 2], weights=np.linalg.norm(gn, axis=1)))
        X, Z = np.meshgrid(np.linspace(-2.2, 2.2, 177), np.linspace(zc - 1.6, zc + 1.6, 129))
        st, wt = plane_fields(x, g, s, X, Z)
        sp, wp = plane_fields(x, g, s, X, Z, model)
        # error magnitude |u_hat - u| needs the vectors: recompute directly
        _, u, _ = decode_field(model, x, g, s, case.nodes, dev)
        rl = rel_l2(u, case.U[f].to(dev))
        from gino.data.vortex_raw import winckelmans_velocity
        q = torch.stack((torch.as_tensor(X.ravel()), torch.zeros(X.size, dtype=torch.float64),
                         torch.as_tensor(Z.ravel())), -1).to(dev, x.dtype)
        with torch.no_grad():
            ue = winckelmans_velocity(q, x, g, s)
            from gino.training.vortex_trainer import decode_chunked
            um, _ = decode_chunked(model, model.encode(x, g, s), q, chunk=16384)
        err = (um - ue).norm(dim=-1).cpu().numpy().reshape(X.shape)
        tsf = C.TSTAR * float(case.time[f] - case.time[0])
        rows.append(dict(X=X, Z=Z, st=st, sp=sp, err=err, wt=wt, wp=wp, xn=xn, rl=rl, ts=tsf))
    vs = max(np.percentile(np.r_[r["st"].ravel(), r["sp"].ravel()], 99.5) for r in rows)
    ve = max(np.percentile(r["err"], 99.5) for r in rows)
    vw = max(np.percentile(np.abs(r["wt"]), 99.5) for r in rows)
    fig, axs = plt.subplots(3, 5, figsize=(C.FULL, 4.3), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.95, bottom=0.2, hspace=0.08, wspace=0.08)
    for i, r in enumerate(rows):
        pts = r["xn"][np.abs(r["xn"][:, 1]) < 0.15]
        for j, (key, cmap, lo, hi) in enumerate((("st", "Blues", 0, vs), ("sp", "Blues", 0, vs), ("err", "Oranges", 0, ve),
                                                 ("wt", "RdBu_r", -vw, vw), ("wp", "RdBu_r", -vw, vw))):
            ax = axs[i, j]
            im = ax.pcolormesh(r["X"], r["Z"], r[key], cmap=cmap, vmin=lo, vmax=hi, shading="auto", rasterized=True)
            if j in (0, 3):
                ax.scatter(pts[:, 0], pts[:, 2], s=0.15, c="k", lw=0)
            ax.set_aspect("equal"); ax.grid(False)
            ax.set_ylim(r["Z"].min(), r["Z"].max())
            if j == 0:
                ax.set_ylabel(rf"$t^\ast={r['ts']:.1f}$" "\n" r"$z/R_0$")
            else:
                ax.set_yticklabels([])
            if i == 2:
                ax.set_xlabel(r"$x/R_0$")
            if j == 2:
                ax.text(0.03, 0.97, f"relL2 {r['rl']:.3f}", transform=ax.transAxes, va="top", fontsize=6.5,
                        bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
            if i == 0:
                ax.set_title(["exact $|\\mathbf{u}|$", "predicted $|\\mathbf{u}|$", "$|\\hat{\\mathbf{u}}-\\mathbf{u}|$",
                              "exact $\\omega_y$", "predicted $\\omega_y$"][j])
            if i == 2 and j in (1, 2, 4):
                pass
            r[f"im{j}"] = im
    for grp, im, lab in ((axs[:, 0:2], rows[0]["im0"], r"$|\mathbf{u}|$"),
                         (axs[:, 2], rows[0]["im2"], r"$|\hat{\mathbf{u}}-\mathbf{u}|$"),
                         (axs[:, 3:5], rows[0]["im3"], r"$\omega_y$")):
        hbar(fig, grp, im, lab, gap=0.11)
    C.save(fig, A.out, "fig_fields")


# --------------------------------------------------------------------- P05
def p05(ev):
    fig, (a, b) = plt.subplots(1, 2, figsize=(C.FULL, 2.6), gridspec_kw={"width_ratios": [1.15, 1]})
    qs = [("u", r"grid $\mathbf{u}$"), ("w", r"grid $\boldsymbol{\omega}$"), ("up", r"particle $\mathbf{u}$"),
          ("Jp", r"particle $\nabla\mathbf{u}$"), ("rate", r"$\dot{\boldsymbol{\Gamma}}/|\boldsymbol{\Gamma}|$")]
    groups = ["train", "val", "test_in", "test_oor", "grid64"]
    for qi, (q, _) in enumerate(qs):
        for gi, g in enumerate(groups):
            ids = [c for c in C.ORDER if C.group_of(c) == g and c in ev]
            v = [C.tf_means(ev[c])[q] for c in ids]
            y = len(qs) - 1 - qi + (gi - 2) * 0.13
            col = C.GROUP_COLORS[g]
            a.scatter(v, [y] * len(v), s=12, marker="o", facecolors="none" if g == "test_oor" else col,
                      edgecolors=col, lw=0.8, label=C.GROUP_LABELS[g] if qi == 0 else None, zorder=3)
    a.set_yticks(range(len(qs))); a.set_yticklabels([lab for _, lab in qs][::-1])
    a.set_xscale("log"); a.set_xlabel("time-mean relative $L^2$ error")
    a.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=3, fontsize=6)
    C.panel(a, "a")
    for cid, col in (("S1", C.GROUP_COLORS["test_in"]), ("S2", "#7a3db8")):
        if cid not in ev:
            continue
        tf = ev[cid]["teacher_forced"]
        t = C.TSTAR * (np.asarray(tf["time"]) - tf["time"][0])
        b.plot(t, C.arr(tf["u_rel_l2"]), "-", color=col, label=f"{cid} grid $\\mathbf{{u}}$")
        b.plot(t, C.arr(tf["w_rel_l2"]), "--", color=col, label=f"{cid} grid $\\boldsymbol{{\\omega}}$")
        b.plot(t, C.arr(tf["particle_u_rel_l2"]), ":", color=col, label=f"{cid} particle $\\mathbf{{u}}$")
        for te in C.rollout_summary(ev[cid])["events_true"]:
            b.axvline(te, color=col, lw=0.6, alpha=0.5)
    b.set_xlabel(r"$t^\ast$"); b.set_ylabel("relative $L^2$ error"); b.set_yscale("log")
    b.legend(fontsize=6, ncol=2)
    C.panel(b, "b")
    C.save(fig, A.out, "fig_tf_accuracy")


# --------------------------------------------------------------------- P06
def p06():
    if not need(A.checkpoint):
        return
    torch = lazy_torch()
    from evaluate_vortex import decode_particles, rel_l2
    from gino.training.vortex_trainer import gamma_rate_target
    model, dev = model_and_device()
    case = load_case("S2", False)
    f = case.n_frames // 2
    x, g, s = case.frame(f)
    with torch.no_grad():
        up, Jp, rate = decode_particles(model, model.encode(x, g, s), x, g)
    ut = case.u_p[f]
    rt = gamma_rate_target(case.J_p[f], g)
    fig, axs = plt.subplots(1, 2, figsize=(0.8 * C.FULL, 2.75))
    for ax, (p, t, lab, letter) in zip(axs, ((up, ut, r"$\mathbf{u}_p$", "a"),
                                             (rate, rt, r"$\dot{\boldsymbol{\Gamma}}_p/|\boldsymbol{\Gamma}_p|$", "b"))):
        pn, tn = p.cpu().numpy().ravel(), t.cpu().numpy().ravel()
        lo, hi = np.percentile(tn, [0.2, 99.8])
        hb = ax.hexbin(tn, pn, gridsize=70, bins="log", cmap="Blues", extent=(lo, hi, lo, hi), mincnt=1, lw=0)
        ax.plot([lo, hi], [lo, hi], color=C.EXACT_COLOR, lw=0.9)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
        ax.set_xlabel(f"exact {lab} (components)"); ax.set_ylabel(f"predicted {lab}")
        ax.text(0.04, 0.96, f"relL2 {rel_l2(p, t):.3f}", transform=ax.transAxes, va="top")
        C.panel(ax, letter)
    cb = fig.colorbar(hb, ax=axs, fraction=0.03, pad=0.02)
    cb.set_label("particle count")
    C.save(fig, A.out, "fig_parity")


# --------------------------------------------------------------------- P07
def p07(ev, ex):
    ids = [c for c in ("S1", "S2", "V4") if c in ev]
    fig, axs = plt.subplots(2, len(ids), figsize=(C.FULL, 3.8), sharex="col")
    axs = np.atleast_2d(axs).reshape(2, -1)
    for j, cid in enumerate(ids):
        ro = ev[cid]["rollout"]
        t = C.tstar(ro["time"])
        s = C.rollout_summary(ev[cid])
        for i, key in enumerate(("ring_z", "ring_R")):
            ax = axs[i, j]
            tr, pr = C.arr(ro[key + "_true"]), C.arr(ro[key + "_pred"])
            for k in range(tr.shape[1]):
                ax.plot(t, tr[:, k], "-", color="k", lw=1.6)
                ax.plot(t, pr[:, k], "--", color=C.RING_COLORS[k], lw=1.2)
                if ex and cid in ex:
                    re = ex[cid]["rollout"]
                    ax.plot(C.tstar(re["time"]), C.arr(re[key + "_pred"])[:, k], ":", color=C.RING_COLORS[k], lw=1.0)
            for te in s["events_true"]:
                ax.axvspan(te - 0.15, te + 0.15, color="#d9d9d9", lw=0, zorder=0)
            if j == 0:
                ax.set_ylabel(r"$z_k/R_0$" if i == 0 else r"$R_k/R_0$")
            if i == 1:
                ax.set_xlabel(r"$t^\ast$")
        _, _, g, d, r, n, *_ = C.BY_ID[cid]
        axs[0, j].set_title(rf"{cid}, {C.GROUP_LABELS[g]}" "\n" rf"$d/R_0$={d:g}, $\Gamma_2/\Gamma_1$={r:g}, $N$={n}",
                            fontsize=7)
        C.panel(axs[0, j], "abc"[j]); C.panel(axs[1, j], "def"[j])
    handles = [Line2D([], [], color="k", lw=1.6, label="FLOWVPM"),
               Line2D([], [], color=C.RING_COLORS[0], ls="--", label="MT-GINO ring 1"),
               Line2D([], [], color=C.RING_COLORS[1], ls="--", label="MT-GINO ring 2"),
               Line2D([], [], color="#555555", ls=":", label="exact operator, same integrator"),
               plt.Rectangle((0, 0), 1, 1, color="#d9d9d9", label="true pass-through")]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.04))
    fig.subplots_adjust(bottom=0.16)
    C.save(fig, A.out, "fig_ring_dynamics")


# --------------------------------------------------------------------- P08
def p08(traj_dir):
    p = Path(traj_dir) / f"{C.BY_ID['S2'][1]}.npz"
    if not need(p):
        return
    d = np.load(p)
    t = C.TSTAR * (d["time"] - d["time"][0])
    lab = d["labels"]
    fig, axs = plt.subplots(1, 4, figsize=(C.FULL, 2.3), sharey=False)
    for ax, ts in zip(axs, (0.0, 6.0, 12.0, 23.0)):
        k = int(np.argmin(np.abs(t - ts)))
        xt, xp = d["x_true"][k], d["x_pred"][k]
        ax.scatter(xt[:, 0], xt[:, 2], s=0.6, color="#9a9a9a", lw=0, rasterized=True)
        for r in range(int(lab.max()) + 1):
            m = lab == r
            ax.scatter(xp[m, 0], xp[m, 2], s=0.4, color=C.RING_COLORS[r % 2], lw=0, rasterized=True)
        ax.set_aspect("equal"); ax.set_title(rf"$t^\ast={t[k]:.1f}$")
        ax.set_xlabel(r"$x/R_0$")
        zc = np.nanmean(xt[:, 2])
        ax.set_ylim(zc - 1.8, zc + 1.8); ax.set_xlim(-1.8, 1.8)
    axs[0].set_ylabel(r"$z/R_0$")
    handles = [Line2D([], [], marker="o", ls="", color="#9a9a9a", ms=3, label="FLOWVPM"),
               Line2D([], [], marker="o", ls="", color=C.RING_COLORS[0], ms=3, label="MT-GINO ring 1"),
               Line2D([], [], marker="o", ls="", color=C.RING_COLORS[1], ms=3, label="MT-GINO ring 2")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    C.save(fig, A.out, "fig_rollout_snapshots")


# --------------------------------------------------------------------- P09
def p09(ev, ex):
    fig, axs = plt.subplots(1, 3, figsize=(C.FULL, 2.5))
    for cid in C.LEAPFROG:
        if cid not in ev:
            continue
        g = C.group_of(cid)
        s = C.rollout_summary(ev[cid])
        lw = 1.6 if g == "test_in" else 0.8
        col = C.GROUP_COLORS[g]
        axs[0].plot(s["t"], s["e_x"], "--", color=col, lw=lw)
        axs[0].plot(s["t"], s["e_persist"], "--", color=C.PERSIST_COLOR, lw=0.5, alpha=0.6)
        axs[1].plot(s["t"], s["e_ring"], "--", color=col, lw=lw)
        axs[2].plot(s["t"], C.arr(ev[cid]["rollout"]["sum_abs_gamma_drift"]), "--", color=col, lw=lw)
        if ex and cid in ("S1", "S2") and cid in ex:
            se = C.rollout_summary(ex[cid])
            axs[0].plot(se["t"], se["e_x"], ":", color=C.EXACT_COLOR, lw=1.2)
            axs[1].plot(se["t"], se["e_ring"], ":", color=C.EXACT_COLOR, lw=1.2)
            axs[2].plot(se["t"], C.arr(ex[cid]["rollout"]["sum_abs_gamma_drift"]), ":", color=C.EXACT_COLOR, lw=1.2)
    for eps in (0.1, 0.25):
        axs[1].axhline(eps, color="k", ls="-.", lw=0.6)
    labels = [r"$e_x$", r"$e_{\mathrm{ring}}$", r"$|\Sigma|\Gamma|_{\mathrm{pred}}-\Sigma|\Gamma|_{\mathrm{true}}|/\Sigma|\Gamma|_{\mathrm{true}}$"]
    for i, ax in enumerate(axs):
        ax.set_yscale("log"); ax.set_xlabel(r"$t^\ast$"); ax.set_ylabel(labels[i]); C.panel(ax, "abc"[i])
    axs[0].set_ylim(5e-3, 20); axs[1].set_ylim(1e-3, 5); axs[2].set_ylim(1e-4, 1)
    handles = [Line2D([], [], color=C.GROUP_COLORS[g], ls="--", lw=1.6 if g == "test_in" else 0.8, label=C.GROUP_LABELS[g])
               for g in ("train", "val", "test_in", "test_oor", "grid64")]
    handles += [Line2D([], [], color=C.PERSIST_COLOR, ls="--", lw=0.6, label="persistence"),
                Line2D([], [], color=C.EXACT_COLOR, ls=":", lw=1.2, label="exact operator (S1, S2)")]
    fig.legend(handles=handles, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.07), fontsize=6)
    fig.subplots_adjust(bottom=0.25, wspace=0.35)
    C.save(fig, A.out, "fig_error_growth")


# --------------------------------------------------------------------- P10
def p10(ev):
    fig, (a, b) = plt.subplots(1, 2, figsize=(C.FULL, 3.6), gridspec_kw={"width_ratios": [1, 1.25]})
    marks = ["o", "s", "^", "D", "v", "P", "X"]
    tmax = 0
    for cid in C.ORDER:
        if cid not in ev or cid not in C.LEAPFROG or C.group_of(cid) == "test_oor" and cid != "O1":
            continue
        s = C.rollout_summary(ev[cid])
        col = C.GROUP_COLORS[C.group_of(cid)]
        tmax = max(tmax, s["t_end"])
        for k, tt, tp in s["matches"]:
            if tp is None:
                a.scatter(tt, s["t_end"] * 1.02, marker="x", color="#d62728", s=16, lw=0.9, zorder=4)
            else:
                a.scatter(tt, tp, marker=marks[min(k, 6)], s=14, facecolors=col, edgecolors=col, lw=0.6, zorder=3)
    a.plot([0, tmax], [0, tmax], color="k", lw=0.6)
    a.set_xlim(0, tmax * 1.04); a.set_ylim(0, tmax * 1.06); a.set_aspect("equal")
    a.set_xlabel(r"true pass-through time $t^\ast$"); a.set_ylabel(r"predicted $t^\ast$")
    h = [Line2D([], [], marker=marks[k], ls="", color="#555555", ms=4, label=f"event {k + 1}") for k in range(5)]
    h += [Line2D([], [], marker="x", ls="", color="#d62728", ms=4, label="missed")]
    h += [Line2D([], [], marker="o", ls="", color=C.GROUP_COLORS[g], ms=4, label=C.GROUP_LABELS[g])
          for g in ("train", "val", "test_in", "test_oor", "grid64")]
    a.legend(handles=h, fontsize=5.5, loc="upper left", ncol=2)
    C.panel(a, "a")
    ids = [c for c in C.ORDER if c in ev]
    y = np.arange(len(ids))[::-1]
    for yi, cid in zip(y, ids):
        s = C.rollout_summary(ev[cid])
        for off, eps, col in ((0.18, 0.1, C.RING_COLORS[0]), (-0.18, 0.25, C.RING_COLORS[1])):
            b.barh(yi + off, s[f"vpt{eps}"], height=0.34, color=col)
            if s[f"vpt{eps}_never"]:
                b.text(s[f"vpt{eps}"] + 0.2, yi + off, r"$\geq$", va="center", fontsize=6)
    b.set_yticks(y); b.set_yticklabels(ids, fontsize=6)
    for lab, cid in zip(b.get_yticklabels(), ids):
        lab.set_color(C.GROUP_COLORS[C.group_of(cid)])
    b.set_xlabel(r"valid prediction time $t^\ast$")
    b.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C.RING_COLORS[0], label=r"VPT$_{0.1}$"),
                      plt.Rectangle((0, 0), 1, 1, color=C.RING_COLORS[1], label=r"VPT$_{0.25}$")],
             loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    b.grid(axis="y", visible=False)
    C.panel(b, "b")
    C.save(fig, A.out, "fig_passthrough")


# --------------------------------------------------------------------- P11
def p11(ev, lat_dir):
    fig, axs = plt.subplots(1, 4, figsize=(C.FULL, 2.2))
    for cid, ls in (("V3", "-"), ("V4", "--")):
        if cid in ev:
            tf = ev[cid]["teacher_forced"]
            t = C.TSTAR * (np.asarray(tf["time"]) - tf["time"][0])
            axs[0].plot(t, C.arr(tf["u_rel_l2"]), ls, color=C.GROUP_COLORS["val"], label=cid)
            axs[1].plot(t, C.arr(tf["particle_u_rel_l2"]), ls, color=C.GROUP_COLORS["val"], label=cid)
    axs[0].set_ylabel(r"grid $\mathbf{u}$ relL2"); axs[1].set_ylabel(r"particle $\mathbf{u}$ relL2")
    sr = Path(lat_dir) / "superres.json" if lat_dir else None
    if sr and sr.is_file():
        rows = json.loads(sr.read_text())["rows"]
        t = [r["tstar"] for r in rows]
        for k, lab, col in (("exact_field", "exact field", "k"), ("decoded_field", "decoded field", C.RING_COLORS[0]),
                            ("latent", "FNO latent", C.RING_COLORS[1]), ("encoder_grid", "encoder grid", "#1baf7a")):
            axs[2].plot(t, [r[k] for r in rows], label=lab, color=col)
        axs[2].set_yscale("log")
    axs[2].set_ylabel("relative difference V3 vs V4")
    for cid, ls, col in (("T6", "-", C.GROUP_COLORS["train"]), ("G1", "--", C.GROUP_COLORS["grid64"])):
        if cid in ev:
            tf = ev[cid]["teacher_forced"]
            t = C.TSTAR * (np.asarray(tf["time"]) - tf["time"][0])
            axs[3].plot(t, C.arr(tf["u_rel_l2"]), ls, color=col, label=f"{cid} (${32 if cid == 'T6' else 64}^3$)")
    axs[3].set_ylabel(r"grid $\mathbf{u}$ relL2")
    for i, ax in enumerate(axs):
        ax.set_xlabel(r"$t^\ast$"); ax.legend(fontsize=5.5); C.panel(ax, "abcd"[i])
    fig.subplots_adjust(wspace=0.55)
    C.save(fig, A.out, "fig_superres")


# --------------------------------------------------------------------- P12
def p12(timing):
    """Cost.  Headline (when present): time per saved frame = evolve the particles over one saved interval AND
    reconstruct (u, grad u) on a grid, for MT-GINO, the same FLOWVPM scheme with exact direct summation (GPU) and
    FLOWVPM's FMM (CPU).  Older timing files without frame data fall back to the per-evaluation cost."""
    if not need(timing):
        return
    T = json.loads(Path(timing).read_text())
    F = json.loads(Path(A.fmm).read_text()) if A.fmm and Path(A.fmm).is_file() else None
    use_frame = bool(T.get("frame"))
    kp, kf = ("frame", "frame_grid") if use_frame else ("particles", "field")
    fig, (a, b) = plt.subplots(1, 2, figsize=(0.9 * C.FULL, 2.6))
    sty = {"model_fixed_sigma": dict(ls="-", marker="o", color=C.RING_COLORS[0], label=r"MT-GINO, fixed $\sigma$"),
           "model_overlap_preserving": dict(ls="--", marker="o", color=C.RING_COLORS[0], mfc="white",
                                            label=r"MT-GINO, overlap-preserving $\sigma$"),
           "direct": dict(ls="-", marker="s", color="k", label="direct summation (GPU)")}
    fmm_col = "#eb6834"
    fsty = {"fmm_fixed_sigma": dict(ls="-", marker="^", color=fmm_col, label=r"FMM (FLOWVPM, CPU), fixed $\sigma$"),
            "fmm_overlap_preserving": dict(ls="--", marker="^", color=fmm_col, mfc="white",
                                           label=r"FMM (FLOWVPM, CPU), overlap-preserving $\sigma$")}
    pts = []
    for src, styles in ((T, sty), (F, fsty)):
        if not src:
            continue
        for name, kw in styles.items():
            r = [x for x in src.get(kp, []) if x["series"] == name and x.get("median_s") is not None]
            if r:
                a.plot([x["N"] for x in r], [x["median_s"] for x in r], ms=3.5, **kw)
                pts += r
    if pts:
        n1 = max(x["N"] for x in pts)
        d = [x for x in pts if x["series"] == "direct"]
        o = [x for x in pts if x["series"] == "model_overlap_preserving"] or pts
        Ns = np.geomspace(1440, n1, 20)
        y1 = 0.4 * o[-1]["median_s"] * Ns / o[-1]["N"]                 # slope-1 reference below the model curve
        a.plot(Ns, y1, color="#bbbbbb", lw=0.8, zorder=0)
        a.text(Ns[-1], y1[-1], r" $\propto N$", fontsize=6, color="#888888", va="center", ha="left")
        if d:
            y2 = 0.25 * d[0]["median_s"] * (Ns / d[0]["N"]) ** 2
            m = y2 <= 2 * max(x["median_s"] for x in pts)
            a.plot(Ns[m], y2[m], color="#bbbbbb", lw=0.8, zorder=0)
            a.text(Ns[m][-1], y2[m][-1], r" $\propto N^2$", fontsize=6, color="#888888", va="center", ha="left")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("particles $N$")
    if use_frame:
        ng = T["meta"]["frame"]["frame_grid"]
        a.set_ylabel(rf"time per frame [s] (evolve $\Delta t$ + field on ${ng}^3$)")
    else:
        a.set_ylabel(r"time per $(\mathbf{u},\nabla\mathbf{u})$ evaluation [s]")
    a.legend(fontsize=5, loc="lower right")
    for name, kw in (("model", dict(color=C.RING_COLORS[0], marker="o", label="MT-GINO")),
                     ("direct", dict(color="k", marker="s", label="direct summation (GPU)"))):
        r = [x for x in T.get(kf, []) if x["series"] == name and x.get("median_s") is not None]
        b.plot([x["M"] for x in r], [x["median_s"] for x in r], ms=3.5, **kw)
    hw = f"MT-GINO, direct: {T['meta']['gpu'].replace('NVIDIA GeForce ', '')}"
    if F:
        r = [x for x in F.get(kf, []) if x.get("median_s") is not None]
        b.plot([x["M"] for x in r], [x["median_s"] for x in r], ms=3.5, color=fmm_col, marker="^",
               label="FMM (FLOWVPM, CPU)")
        cpu = F["meta"]["cpu"].replace("(R)", "").replace("(TM)", "").replace("12th Gen ", "")
        hw += f"\nFMM: {cpu}, {F['meta']['threads']} threads"
    b.set_xscale("log"); b.set_yscale("log"); b.set_xlabel("grid nodes $M$")
    b.set_ylabel(r"time per frame [s] ($N=5760$)" if use_frame else r"field reconstruction time [s] ($N=5760$)")
    b.legend(fontsize=6)
    b.text(0.98, 0.02, hw, transform=b.transAxes, ha="right", va="bottom", fontsize=5.5, color="#666666")
    C.panel(a, "a"); C.panel(b, "b")
    fig.subplots_adjust(wspace=0.35)
    C.save(fig, A.out, "fig_cost")


# --------------------------------------------------------------------- P13
def p13(windows):
    if not need(windows):
        return
    W = json.loads(Path(windows).read_text())["windows"]
    fig, axs = plt.subplots(1, 2, figsize=(0.9 * C.FULL, 2.5))
    for op, col, lab in (("model", C.RING_COLORS[0], "MT-GINO"), ("exact", C.EXACT_COLOR, "exact operator")):
        ws = [w for w in W if w["operator"] == op]
        if not ws:
            continue
        for ax, key in zip(axs, ("e_x", "e_ring")):
            M = np.array([w[key] for w in ws], dtype=float)
            k = np.arange(M.shape[1])
            med = np.nanmedian(M, 0)
            lo, hi = np.nanpercentile(M, 10, 0), np.nanpercentile(M, 90, 0)
            ax.fill_between(k[1:], lo[1:], hi[1:], color=col, alpha=0.2, lw=0)
            ax.plot(k[1:], med[1:], color=col, ls="--" if op == "model" else ":", label=f"{lab} (n={len(ws)})")
    for ax, lab, letter in zip(axs, (r"$e_x$", r"$e_{\mathrm{ring}}$"), "ab"):
        ax.set_yscale("log"); ax.set_xlabel("intervals after the start frame"); ax.set_ylabel(lab)
        ax.legend(fontsize=6); C.panel(ax, letter)
    fig.subplots_adjust(wspace=0.3)
    C.save(fig, A.out, "fig_windows")


# --------------------------------------------------------------------- P14
def p14(ev):
    ids = [c for c in ("O1", "O2", "O3", "O4") if c in ev]
    if not ids:
        print("[skip] P14: no out-of-regime cases")
        return
    cols = dict(zip(("O1", "O2", "O3", "O4"), ("#1baf7a", "#2a78d6", "#eb6834", "#7a3db8")))
    fig, axs = plt.subplots(1, 3, figsize=(C.FULL, 2.4))
    for cid in ids:
        ro = ev[cid]["rollout"]
        k = np.asarray(ro["steps"])
        axs[0].plot(k, C.e_x(ro), "-", color=cols[cid], label=cid)
        axs[0].plot(k, C.e_persist(ro), "--", color=cols[cid], lw=0.7)
        axs[1].plot(k, C.arr(ro["outside_box_fraction"]), "-", color=cols[cid], label=cid)
        tf = ev[cid]["teacher_forced"]
        axs[2].plot(C.TSTAR * (np.asarray(tf["time"]) - tf["time"][0]), C.arr(tf["u_rel_l2"]), "-", color=cols[cid], label=cid)
    axs[0].set_yscale("log"); axs[0].set_xlabel("saved interval"); axs[0].set_ylabel(r"$e_x$ (dashed: persistence)")
    axs[1].set_xlabel("saved interval"); axs[1].set_ylabel("fraction outside the latent box")
    axs[2].set_xlabel(r"$t^\ast$"); axs[2].set_ylabel(r"teacher-forced grid $\mathbf{u}$ relL2"); axs[2].set_yscale("log")
    for i, ax in enumerate(axs):
        ax.legend(fontsize=6); C.panel(ax, "abc"[i])
    fig.subplots_adjust(wspace=0.4)
    C.save(fig, A.out, "fig_out_of_regime")


# --------------------------------------------------------------------- P16
def p16(lat_dir):
    p = Path(lat_dir) / "latents.npz" if lat_dir else None
    if not need(p):
        return
    d = np.load(p)
    keys = sorted({k.rsplit("_", 1)[0] for k in d.files if k.endswith("_latent")},
                  key=lambda k: (k[0] != "S", k))
    keys = [k[:-len("_latent")] if k.endswith("_latent") else k for k in keys]
    keys = sorted({k for k in (f.rsplit("_latent", 1)[0] for f in d.files if f.endswith("_latent"))},
                  key=lambda k: (not k.startswith("S2"), int(k.split("_f")[1]), k))
    half = d["box_half"]
    Ls = [d[k + "_latent"] for k in keys]                     # [W, nz, ny, nx]
    Wc = Ls[0].shape[0]
    Xall = np.concatenate([L.reshape(Wc, -1).T for L in Ls])
    mu = Xall.mean(0)
    _, _, Vt = np.linalg.svd(Xall - mu, full_matrices=False)
    pcs = Vt[:3]
    fig, axs = plt.subplots(3, len(keys), figsize=(C.FULL, 4.6), sharex=True, sharey=True)
    slices = []
    for k, L in zip(keys, Ls):
        nz, ny, nx = L.shape[1:]
        P = np.einsum("cw,wzyx->czyx", pcs, L - mu[:, None, None, None])
        j0 = ny // 2
        sl = P[:, :, j0 - 1:j0 + 1, :].mean(2) if ny % 2 == 0 else P[:, :, j0, :]
        slices.append(sl)
    for i in range(3):
        v = max(np.abs(sl[i]).max() for sl in slices)
        for j, (k, sl) in enumerate(zip(keys, slices)):
            ax = axs[i, j]
            nz, nx = sl.shape[1:]
            xs = np.linspace(-half[0], half[0], nx); zs = np.linspace(-half[2], half[2], nz)
            im = ax.pcolormesh(xs, zs, sl[i], cmap="RdBu_r", vmin=-v, vmax=v, shading="auto", rasterized=True)
            xp = d[k + "_x"] - d[k + "_center"]
            m = np.abs(xp[:, 1]) < 0.15
            ax.scatter(xp[m, 0], xp[m, 2], s=0.1, c="k", lw=0)
            ax.set_aspect("equal"); ax.grid(False)
            if i == 0:
                case, fr = k.split("_f")
                ax.set_title(rf"{case}, $t^\ast={float(d[k + '_tstar']):.1f}$")
            if j == 0:
                ax.set_ylabel(f"PC{i + 1}\n" r"$(z-z_c)/R_0$")
            if i == 2:
                ax.set_xlabel(r"$(x-x_c)/R_0$")
        cb = fig.colorbar(im, ax=axs[i, :], fraction=0.015, pad=0.01)
        cb.ax.tick_params(labelsize=6)
    C.save(fig, A.out, "fig_latent")


# --------------------------------------------------------------------- P17
def p17(history, op_epochs):
    if not need(history):
        return
    H = json.loads(Path(history).read_text())
    ep = np.array([h["epoch"] for h in H])
    g = lambda k: np.array([h.get(k, np.nan) if h.get(k) is not None else np.nan for h in H], dtype=float)  # noqa: E731
    fig, axs = plt.subplots(1, 3, figsize=(C.FULL, 2.4))
    for key, lab, col in (("grid_u", r"grid $\mathbf{u}$", C.RING_COLORS[0]), ("particle_u", r"particle $\mathbf{u}$", C.RING_COLORS[1]),
                          ("gamma_rate", r"$\dot{\boldsymbol{\Gamma}}/|\boldsymbol{\Gamma}|$", "#1baf7a")):
        axs[0].plot(ep, np.sqrt(g("train_" + key)), "--", color=col, lw=0.9)
        axs[0].plot(ep, g("val_" + key), "-", color=col, label=lab)
    axs[0].set_yscale("log"); axs[0].set_ylabel("relative $L^2$ error"); axs[0].legend(fontsize=6)
    axs[0].text(0.98, 0.98, "solid: validation\ndashed: training", transform=axs[0].transAxes, ha="right", va="top", fontsize=6)
    for key, lab, col in (("val_rollout_mean_position_error", "particle", C.RING_COLORS[0]),
                          ("val_rollout_ring_z_error", "ring centroid", C.RING_COLORS[1]),
                          ("val_rollout_ring_radius_error", "ring radius", "#1baf7a")):
        axs[1].plot(ep, g(key), "-o", ms=2, color=col, label=lab)
    axs[1].set_yscale("log"); axs[1].set_ylabel("100-step validation rollout error"); axs[1].legend(fontsize=6)
    lr, hz = g("lr"), g("horizon")
    axs[2].plot(ep, lr / np.nanmax(lr), color="k", label="learning rate")
    axs[2].step(ep, hz / np.nanmax(hz), where="mid", color=C.RING_COLORS[0], label="BPTT window $H$")
    axs[2].set_ylabel("normalized"); axs[2].legend(fontsize=6)
    for i, ax in enumerate(axs):
        ax.axvline(op_epochs + 0.5, color="k", ls="--", lw=0.6)
        ax.set_xlabel("epoch"); C.panel(ax, "abc"[i])
    fig.subplots_adjust(wspace=0.4)
    C.save(fig, A.out, "figA_training")


# --------------------------------------------------------------------- P18
def p18(ev):
    ids = [c for c in C.ORDER if c in ev]
    for key, name, ylab in (("ring_z", "figA_all_cases_rings", r"$z_k/R_0$"), ("ring_R", "figA_all_cases_rings_R", r"$R_k/R_0$")):
        nrow = int(np.ceil(len(ids) / 5))
        fig, axs = plt.subplots(nrow, 5, figsize=(C.FULL, 1.75 * nrow))
        axs = axs.ravel()
        for ax, cid in zip(axs, ids):
            ro = ev[cid]["rollout"]
            t = C.tstar(ro["time"])
            tr, pr = C.arr(ro[key + "_true"]), C.arr(ro[key + "_pred"])
            for k in range(tr.shape[1]):
                ax.plot(t, tr[:, k], "-", color="k", lw=1.2)
                ax.plot(t, pr[:, k], "--", color=C.RING_COLORS[k % 2], lw=1.0)
            ax.set_title(C.case_title(cid), fontsize=5.5)
            col = C.GROUP_COLORS[C.group_of(cid)]
            for sp in ("left", "bottom", "top", "right"):
                ax.spines[sp].set_visible(True); ax.spines[sp].set_color(col); ax.spines[sp].set_linewidth(1.0)
            ax.tick_params(labelsize=5.5)
        for ax in axs[len(ids):]:
            ax.axis("off")
        for ax in axs[::5]:
            ax.set_ylabel(ylab)
        for j in range(5):                       # x label on the lowest used panel of every column
            used = [i for i in range(j, len(ids), 5)]
            if used:
                axs[used[-1]].set_xlabel(r"$t^\ast$")
        fig.tight_layout(h_pad=0.6, w_pad=0.4)
        C.save(fig, A.out, name)


# --------------------------------------------------------------------- P19
def p19(ev):
    cols = [("train",), ("val",), ("test_in", "grid64"), ("test_oor",)]
    titles = ["training", "validation", r"test (in regime) + $64^3$", "test (out of regime)"]
    fig, axs = plt.subplots(2, 4, figsize=(C.FULL, 3.6), sharex=False)
    for j, groups in enumerate(cols):
        ids = [c for c in C.ORDER if c in ev and C.group_of(c) in groups]
        palette = plt.get_cmap("tab10")
        for n, cid in enumerate(ids):
            col = palette(n % 10)
            tf = ev[cid]["teacher_forced"]
            t = C.TSTAR * (np.asarray(tf["time"]) - tf["time"][0])
            y = C.arr(tf["u_rel_l2"])
            axs[0, j].plot(t, y, color=col, lw=0.9)
            axs[0, j].text(t[-1], y[-1], f" {cid}", fontsize=5.5, color=col, va="center")
            s = C.rollout_summary(ev[cid])
            axs[1, j].plot(s["t"], s["e_x"], color=col, lw=0.9)
            fin = np.isfinite(s["e_x"])
            if fin.any():
                i = np.nonzero(fin)[0][-1]
                axs[1, j].text(s["t"][i], s["e_x"][i], f" {cid}", fontsize=5.5, color=col, va="center")
        axs[0, j].set_title(titles[j]); axs[0, j].set_yscale("log"); axs[1, j].set_yscale("log")
        axs[1, j].set_xlabel(r"$t^\ast$")
    axs[0, 0].set_ylabel(r"TF grid $\mathbf{u}$ relL2"); axs[1, 0].set_ylabel(r"rollout $e_x$")
    for i, ax in enumerate(axs.ravel()):
        C.panel(ax, "abcdefgh"[i])
    fig.subplots_adjust(wspace=0.35, hspace=0.35)
    C.save(fig, A.out, "figA_all_cases_errors")


def main():
    global A
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-all", required=True)
    ap.add_argument("--exact", default=None)
    ap.add_argument("--traj", default=None, help="default: <eval-all>/trajectories")
    ap.add_argument("--windows", default=None)
    ap.add_argument("--timing", default=None)
    ap.add_argument("--fmm", default=None, help="FLOWVPM FMM timing json from scripts/paper/timing_fmm.jl (optional)")
    ap.add_argument("--latents", default=None)
    ap.add_argument("--history", default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--data-root", default=str(C.ROOT / "processed_data/vortex_rings_v2"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None, help="e.g. P04 P07")
    A = ap.parse_args()
    ev = C.load_eval(A.eval_all)
    ex = C.load_eval(A.exact) if A.exact and (Path(A.exact) / "metrics.json").is_file() else None
    op_epochs = int((ev["_meta"].get("train_config") or {}).get("operator_epochs") or 30)
    jobs = {"P01": p01, "P03": p03, "P04": p04, "P05": lambda: p05(ev), "P06": p06, "P07": lambda: p07(ev, ex),
            "P08": lambda: p08(A.traj or Path(A.eval_all) / "trajectories"), "P09": lambda: p09(ev, ex),
            "P10": lambda: p10(ev), "P11": lambda: p11(ev, A.latents), "P12": lambda: p12(A.timing),
            "P13": lambda: p13(A.windows), "P14": lambda: p14(ev), "P16": lambda: p16(A.latents),
            "P17": lambda: p17(A.history, op_epochs), "P18": lambda: p18(ev), "P19": lambda: p19(ev)}
    for key, fn in jobs.items():
        if A.only and key not in A.only:
            continue
        print(f"== {key}")
        try:
            fn()
        except Exception as exc:  # keep going: one failing figure should not stop the others
            import traceback
            traceback.print_exc()
            print(f"[error] {key}: {exc}")


if __name__ == "__main__":
    main()
