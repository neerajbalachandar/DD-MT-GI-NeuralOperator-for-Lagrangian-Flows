"""Item 4: the learned Green's function G_theta(q; x_p, mu) = d u_theta(q) / d Gamma_p (paper Sec. 11.2).

States: S1 and S2 at frames 20, 60, 100, 140; per state 64 particles p (uniform, seeded).  Queries q = x_p +
rho sigma_p d with rho log-spaced over [0.25, 30] (24 values) along 26 directions d (cube faces, edges, corners);
queries outside the latent box of the state are dropped.  The operator alone is differentiated (encoder, FNO,
decoder and near field; no integrator).  The frame centre depends on |Gamma|, so its derivative is included.

Derivative.  PyTorch has no forward-mode derivative for grid_sampler_3d (the trilinear read-out of the decoder),
so torch.func.jvp cannot be used.  G is computed by central finite differences in Gamma_p with the whole model in
float64 (step h = 1e-2 |Gamma_p|); the model is linear-plus-smooth in Gamma_p and the steps 1e-2 and 1e-3 agree
to ~3e-4 relative (checked on the first state and written to the output).

Exact: d u / d Gamma_p = q_sigma(r) [r]_x, r = q - x_p, q_sigma(r) = -(r^2 + 5/2 s^2) / (4 pi (r^2 + s^2)^(5/2))
(gino.data.vortex_raw.winckelmans_velocity; checked against finite differences of it).  With the axial vector of
the skew part a = ((G32 - G23), (G13 - G31), (G21 - G12)) / 2 the exact kernel has a = q_sigma(r) r.

Reported per rho (median, 10-90 % over p, states, directions): skew defect ||sym G||_F / ||G||_F; the radial
profile a . r_hat against q_sigma(r) |r|; the transverse part ||a - (a . r_hat) r_hat|| / ||a||; the state
dependence = spread across the 8 states of the per-state median of a . r_hat, relative to its mean.

    python scripts/paper_ft/greens_function.py --out-dir .experiments/paper_ft/analysis --fig-dir .experiments/paper_ft/figures
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, HERE):
    sys.path.insert(0, str(p))
import common as C  # noqa: E402
from gino.data.vortex_frames import CaseData  # noqa: E402
from gino.data.vortex_raw import winckelmans_velocity  # noqa: E402


def to_float64(model):
    model = model.double()
    for t in itertools.chain(model.parameters(), model.buffers()):
        if t.is_complex():
            t.data = t.data.to(torch.complex128)
    return model


def directions(dev):
    d = [v for v in itertools.product((-1, 0, 1), repeat=3) if any(v)]
    d = torch.tensor(d, dtype=torch.float64, device=dev)
    return d / d.norm(dim=-1, keepdim=True)                                   # 26 unit vectors


def skew(r):
    z = torch.zeros_like(r[..., 0])
    return torch.stack((torch.stack((z, -r[..., 2], r[..., 1]), -1), torch.stack((r[..., 2], z, -r[..., 0]), -1),
                        torch.stack((-r[..., 1], r[..., 0], z), -1)), -2)


def q_sigma(r2, s):
    s2 = s * s
    return -(r2 + 2.5 * s2) / (4.0 * math.pi * (r2 + s2) ** 2.5)


def axial(G):
    return 0.5 * torch.stack((G[..., 2, 1] - G[..., 1, 2], G[..., 0, 2] - G[..., 2, 0], G[..., 1, 0] - G[..., 0, 1]), -1)


@torch.no_grad()
def learned_G(model, x, g, s, p, Q, hrel):
    h = hrel * float(g[p].norm())
    cols = []
    for j in range(3):
        gp, gm = g.clone(), g.clone()
        gp[p, j] += h
        gm[p, j] -= h
        up = model.decode(model.encode(x, gp, s), Q)[0]
        um = model.decode(model.encode(x, gm, s), Q)[0]
        cols.append((up - um) / (2.0 * h))
    return torch.stack(cols, -1)                                               # [Q, 3, 3], G_ij = du_i/dGamma_j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=".experiments/checkpoints/vortex_gino_finetune/best_model.pt")
    ap.add_argument("--data-root", default="processed_data/vortex_rings_v2")
    ap.add_argument("--cases", nargs="+", default=["S1", "S2"])
    ap.add_argument("--frames", nargs="+", type=int, default=[20, 60, 100, 140])
    ap.add_argument("--particles", type=int, default=64)
    ap.add_argument("--no-fig", action="store_true")
    ap.add_argument("--replot", action="store_true", help="redraw fig_greens from the saved JSON")
    ap.add_argument("--h", type=float, default=1e-2, help="finite-difference step relative to |Gamma_p|")
    ap.add_argument("--out-dir", default=".experiments/paper_ft/analysis")
    ap.add_argument("--fig-dir", default=".experiments/paper_ft/figures")
    args = ap.parse_args()
    dev = torch.device("cuda")
    model, _ = C.load_operator(args.checkpoint, dev, "model")
    model = to_float64(model)
    if args.replot:
        d = json.loads((Path(args.out_dir) / "greens_function.json").read_text())
        return plot(d["bins"], d["summary"]["rc_over_sigma"], args.fig_dir)
    rho = torch.logspace(math.log10(0.25), math.log10(30.0), 24, dtype=torch.float64, device=dev)
    D = directions(dev)
    gen = torch.Generator().manual_seed(0)
    rec = {k: [] for k in ("state", "rho_i", "skew", "a_r", "exact_a_r", "trans")}
    fd_check = None
    states, sig_all = [], []
    for cid, e in C.manifest_entries(args.data_root, args.cases):
        case = CaseData(Path(args.data_root) / e["file"], dev, False)
        for t in args.frames:
            si = len(states)
            states.append(f"{cid}@{t}")
            x, g, s = (v.double() for v in case.frame(t))
            enc = model.encode(x, g, s)
            c, half = enc["center"], enc["half"]
            ps = torch.randperm(len(x), generator=gen)[:args.particles].tolist()
            sig_all += s[ps].tolist()
            for p in ps:
                off = (rho[:, None, None] * s[p] * D[None]).reshape(-1, 3)          # [24*26, 3]
                rho_i = torch.arange(len(rho), device=dev).repeat_interleave(len(D))
                Q = x[p] + off
                inside = ((Q - c).abs() <= half).all(-1)
                Q, off, rho_i = Q[inside], off[inside], rho_i[inside]
                G = learned_G(model, x, g, s, p, Q, args.h)
                if fd_check is None:
                    G2 = learned_G(model, x, g, s, p, Q, args.h / 10)
                    r2 = (off * off).sum(-1)
                    Gex = q_sigma(r2, s[p])[:, None, None] * skew(off)
                    fde = []
                    for j in range(3):
                        gp, gm = g.clone(), g.clone()
                        gp[p, j] += 1e-6
                        gm[p, j] -= 1e-6
                        fde.append((winckelmans_velocity(Q, x, gp, s) - winckelmans_velocity(Q, x, gm, s)) / 2e-6)
                    fde = torch.stack(fde, -1)
                    fd_check = {"learned_fd_step_h_vs_h_over_10_rel": float((G - G2).norm() / G2.norm()),
                                "exact_formula_vs_fd_of_winckelmans_velocity_rel": float((Gex - fde).norm() / fde.norm())}
                    print(f"[greens] checks: {fd_check}", flush=True)
                r = off.norm(dim=-1)
                rhat = off / r[:, None]
                a = axial(G)
                a_r = (a * rhat).sum(-1)
                sym = 0.5 * (G + G.transpose(-1, -2))
                rec["state"].append(torch.full_like(r, si))
                rec["rho_i"].append(rho_i.double())
                rec["skew"].append(torch.linalg.matrix_norm(sym) / torch.linalg.matrix_norm(G).clamp_min(1e-300))
                rec["a_r"].append(a_r)
                rec["exact_a_r"].append(q_sigma(r * r, s[p]) * r)
                rec["trans"].append((a - a_r[:, None] * rhat).norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-300))
            print(f"[greens] {cid} frame {t}: {len(ps)} particles", flush=True)
    R = {k: torch.cat(v).cpu().numpy() for k, v in rec.items()}
    R["rho_i"] = R["rho_i"].astype(int)
    R["state"] = R["state"].astype(int)
    rho_np = rho.cpu().numpy()
    sigma0 = float(np.median(sig_all))
    rc_over_sigma = float(model.near.cutoff) / sigma0

    def q3(v):
        return [float(np.median(v)), float(np.percentile(v, 10)), float(np.percentile(v, 90))] if len(v) else [None] * 3

    bins = []
    for i, rv in enumerate(rho_np):
        m = R["rho_i"] == i
        per_state = [np.median(R["a_r"][m & (R["state"] == k)]) for k in range(len(states)) if (m & (R["state"] == k)).any()]
        ps_ = np.asarray(per_state)
        bins.append({"rho": float(rv), "n": int(m.sum()), "skew_defect": q3(R["skew"][m]),
                     "a_dot_rhat": q3(R["a_r"][m]), "exact_q_r": float(np.median(R["exact_a_r"][m])) if m.any() else None,
                     "ratio_learned_over_exact": q3(R["a_r"][m] / R["exact_a_r"][m]),
                     "transverse": q3(R["trans"][m]),
                     "state_spread_std_over_mean": float(np.std(ps_) / abs(np.mean(ps_))) if len(ps_) > 1 else None,
                     "state_spread_range_over_mean": float(np.ptp(ps_) / abs(np.mean(ps_))) if len(ps_) > 1 else None,
                     "sign_flips": float(np.mean(np.sign(R["a_r"][m]) != np.sign(R["exact_a_r"][m]))) if m.any() else None})
    rr = rho_np[R["rho_i"]]
    summary = {"states": states, "sigma_median": sigma0, "particles_per_state": args.particles, "queries": int(len(R["skew"])),
               "rc_over_sigma": rc_over_sigma, "derivative": "central finite differences, float64 model",
               "frame_centre_derivative_included": True, "checks": fd_check,
               "skew_defect_median": {"all": float(np.median(R["skew"])),
                                      "rho<rc/sigma": float(np.median(R["skew"][rr < rc_over_sigma])),
                                      "rho>=rc/sigma": float(np.median(R["skew"][rr >= rc_over_sigma]))},
               "transverse_median": {"all": float(np.median(R["trans"])),
                                     "rho<rc/sigma": float(np.median(R["trans"][rr < rc_over_sigma])),
                                     "rho>=rc/sigma": float(np.median(R["trans"][rr >= rc_over_sigma]))},
               "profile_ratio_median": {"rho<rc/sigma": float(np.median((R["a_r"] / R["exact_a_r"])[rr < rc_over_sigma])),
                                        "rho>=rc/sigma": float(np.median((R["a_r"] / R["exact_a_r"])[rr >= rc_over_sigma]))},
               "state_spread_median_over_rho": float(np.median([b["state_spread_std_over_mean"] for b in bins
                                                                if b["state_spread_std_over_mean"] is not None]))}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "greens_function.json").write_text(json.dumps({"summary": summary, "bins": bins}, indent=1))
    print(json.dumps(summary, indent=1))

    if not args.no_fig:
        plot(bins, rc_over_sigma, args.fig_dir)


def plot(bins, rc_over_sigma, fig_dir):
    """fig_greens: radial profile -a.r_hat, learned (median, 10-90 % band) against exact, log-log."""
    import matplotlib.pyplot as plt
    rho_np = np.array([b["rho"] for b in bins])
    C.style()
    fig = C.figure(C.HALF, 0.75)
    ax = fig.add_subplot(111)
    med = np.array([-b["a_dot_rhat"][0] for b in bins])
    lo = np.array([-b["a_dot_rhat"][2] for b in bins])
    hi = np.array([-b["a_dot_rhat"][1] for b in bins])
    ex = np.array([-b["exact_q_r"] for b in bins])
    floor = 1e-2 * ex.min()                                                   # band below this = sign flips
    ax.fill_between(rho_np, np.clip(lo, floor, None), np.clip(hi, floor, None), color=C.MODEL_COLOR, alpha=0.2, lw=0)
    ax.plot(rho_np, np.where(med > 0, med, np.nan), color=C.MODEL_COLOR, lw=C.LW_DATA, label="MT-GINO")
    ax.plot(rho_np, ex, color=C.REF_COLOR, lw=C.LW_REF, label="exact")
    ax.axvline(rc_over_sigma, color="k", ls=":", lw=0.6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(floor, 3 * ex.max())
    ax.set_xlim(rho_np[0], rho_np[-1])
    ax.set_xlabel(r"$\rho = r/\sigma_p$")
    ax.set_ylabel(r"$-\mathbf{a}\cdot\hat{\mathbf{r}}$")
    ax.legend(frameon=False, loc="lower left")
    C.save(fig, fig_dir, "fig_greens")
    plt.close(fig)


if __name__ == "__main__":
    main()
