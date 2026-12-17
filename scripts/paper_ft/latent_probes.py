"""Item 7a: linear (ridge) probes of the latent field (paper Sec. 11, fig_probes).

Latent states: h_t, t = 0..4, the FNO's hidden field after the lifting (t = 0) and after each of the 4 Fourier
layers (t = 1..4), domain padding removed, and 'out' = the projected latent the decoder samples.  They are read by
running the FNO's own modules in the order of neuralop's FNO.forward (no hook in the model; the model is not
changed).  Each latent node sits at  centre - half + (i, j, k) spacing  (24 x 24 x 28 nodes).

Targets at the latent nodes, exact (float64), Winckelmans kernel:
  omega  vorticity (closed form, as in fix_grid_vorticity.py)
  u      velocity
  u_far  velocity from the particles farther than r_c = 0.3 from the node (the part not given by the near field)
  psi    vector potential  psi = sum_p G(r) Gamma_p,  G = (r^2 + 3/2 s^2) / (4 pi (r^2 + s^2)^(3/2));  curl psi = u
         is checked by finite differences and written to the output.
A linear map (with intercept) from the W latent channels of one node to the 3 components of the target at that
node is fit by ridge on the training cases T1-T8 (every 10th frame from 10), lambda chosen on validation V1-V4, and
the relative L2 error reported on S1, S2 (and the validation/training errors).  Normal equations are accumulated
in float64, so no feature matrix is stored.

    python scripts/paper_ft/latent_probes.py
"""
from __future__ import annotations

import argparse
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
from fix_grid_vorticity import exact_vorticity  # noqa: E402
from gino.data.vortex_frames import CaseData  # noqa: E402
from gino.data.vortex_raw import winckelmans_velocity  # noqa: E402

TARGETS = ("omega", "u", "u_far", "psi")
SPLITS = {"train": ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"], "val": ["V1", "V2", "V3", "V4"],
          "test": ["S1", "S2"]}


@torch.no_grad()
def hidden_states(model, x, g, s):
    """[h_0, ..., h_L, out], each [n_nodes, W] (node order k, j, i = z, y, x), plus node positions [n_nodes, 3]."""
    center = model.frame_center(x, g)
    half, spacing = model.box(x.device, x.dtype)
    idx = (x - center + half) / spacing
    gamma_hat = g / (model.gamma_scale * spacing.prod())
    grid = model.encoder(idx, gamma_hat, s / spacing.mean(), model.res).unsqueeze(0)
    fno = model.fno
    h = fno.positional_embedding(grid) if fno.positional_embedding is not None else grid
    h = fno.lifting(h)
    states = [h]
    if fno.domain_padding is not None:
        h = fno.domain_padding.pad(h)
    for i in range(fno.n_layers):
        h = fno.fno_blocks(h, i)
        states.append(fno.domain_padding.unpad(h) if fno.domain_padding is not None else h)
    states.append(fno.projection(states[-1]))
    ref = model.fno(grid)
    assert torch.allclose(states[-1], ref, atol=1e-5 * float(ref.abs().max())), "manual FNO pass differs"
    nx, ny, nz = model.res
    kk, jj, ii = torch.meshgrid(torch.arange(nz, device=x.device), torch.arange(ny, device=x.device),
                                torch.arange(nx, device=x.device), indexing="ij")
    ijk = torch.stack((ii, jj, kk), -1).reshape(-1, 3).to(x.dtype)
    nodes = center - half + ijk * spacing
    return [st[0].reshape(st.shape[1], -1).t() for st in states], nodes


@torch.no_grad()
def targets(q, x, g, s, rc, chunk=1024):
    q, x, g, s = (v.double() for v in (q, x, g, s))
    s2 = (s * s)[None]
    u, uf, psi = [], [], []
    for a in range(0, len(q), chunk):
        r = q[a:a + chunk, None, :] - x[None]
        r2 = (r * r).sum(-1)
        d = r2 + s2
        f = (r2 + 2.5 * s2) / d.pow(2.5)
        rxg = torch.linalg.cross(r, g[None].expand_as(r), dim=-1)
        k = -f.unsqueeze(-1) * rxg / (4.0 * math.pi)
        u.append(k.sum(1))
        uf.append((k * (r2 >= rc * rc).unsqueeze(-1)).sum(1))
        G = (r2 + 1.5 * s2) / (4.0 * math.pi * d.pow(1.5))
        psi.append((G.unsqueeze(-1) * g[None]).sum(1))
    return {"omega": exact_vorticity(q, x, g, s), "u": torch.cat(u), "u_far": torch.cat(uf), "psi": torch.cat(psi)}


def curl_check(x, g, s, dev, n=256, h=1e-4):
    gen = torch.Generator(device="cpu").manual_seed(1)
    c = x.double().mean(0)
    q = (c + (torch.rand(n, 3, generator=gen, dtype=torch.float64) - 0.5).to(dev) * 3.0)
    J = torch.zeros(n, 3, 3, dtype=torch.float64, device=dev)                    # J[:, i, j] = d psi_i / d q_j
    for j in range(3):
        e = torch.zeros(3, dtype=torch.float64, device=dev)
        e[j] = h
        J[:, :, j] = (targets(q + e, x, g, s, 0.3)["psi"] - targets(q - e, x, g, s, 0.3)["psi"]) / (2 * h)
    curl = torch.stack((J[:, 2, 1] - J[:, 1, 2], J[:, 0, 2] - J[:, 2, 0], J[:, 1, 0] - J[:, 0, 1]), -1)
    u = winckelmans_velocity(q, x.double(), g.double(), s.double())
    return float((curl - u).norm() / u.norm())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=".experiments/checkpoints/vortex_gino_finetune/best_model.pt")
    ap.add_argument("--data-root", default="processed_data/vortex_rings_v2")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--out", default=".experiments/paper_ft/analysis/latent_probes.json")
    ap.add_argument("--fig-dir", default=".experiments/paper_ft/figures")
    ap.add_argument("--replot", action="store_true")
    args = ap.parse_args()
    if args.replot:
        return plot(json.loads(Path(args.out).read_text()), args.fig_dir)
    dev = torch.device("cuda")
    model, _ = C.load_operator(args.checkpoint, dev, "model")
    rc = float(model.near.cutoff)
    stats = {}                                                 # (unit, layer, target) -> [XtX, XtY, YtY]
    curl_err = None
    layer_names = None
    for split, ids in SPLITS.items():
        for cid, e in C.manifest_entries(args.data_root, ids):
            case = CaseData(Path(args.data_root) / e["file"], dev, False)
            units = [split] + ([f"test:{cid}"] if split == "test" else [])
            for t in range(10, case.n_frames, args.every):
                x, g, s = case.frame(t)
                H, nodes = hidden_states(model, x, g, s)
                layer_names = [str(i) for i in range(len(H) - 1)] + ["out"]
                Y = targets(nodes, x, g, s, rc)
                if curl_err is None:
                    curl_err = curl_check(x, g, s, dev)
                    print(f"[probes] curl psi vs u: {curl_err:.2e}", flush=True)
                for li, h in enumerate(H):
                    X = torch.cat((h.double(), torch.ones(len(h), 1, dtype=torch.float64, device=dev)), 1)
                    XtX = X.t() @ X
                    for tn in TARGETS:
                        XtY, YtY = X.t() @ Y[tn], (Y[tn] * Y[tn]).sum()
                        for un in units:
                            st = stats.setdefault((un, li, tn), [0.0, 0.0, 0.0])
                            st[0] = st[0] + XtX
                            st[1] = st[1] + XtY
                            st[2] = st[2] + YtY
            print(f"[probes] {split} {cid} done", flush=True)

    def err(beta, st):
        XtX, XtY, YtY = st
        sse = YtY - 2.0 * (beta * XtY).sum() + (beta * (XtX @ beta)).sum()
        return float(torch.sqrt(sse.clamp_min(0.0) / YtY))

    res = {"layers": layer_names, "targets": list(TARGETS), "curl_psi_vs_u_rel": curl_err, "r_c": rc,
           "splits": SPLITS, "frames": f"every {args.every}th from 10", "probe": {}}
    for li, ln in enumerate(layer_names):
        for tn in TARGETS:
            XtX, XtY, _ = stats[("train", li, tn)]
            n = XtX.shape[0]
            scale = float(torch.diagonal(XtX)[:-1].mean())
            best = None
            for lam in np.logspace(-10, 1, 23):
                reg = torch.eye(n, dtype=XtX.dtype, device=XtX.device) * lam * scale
                reg[-1, -1] = 0.0                                  # intercept not penalised
                beta = torch.linalg.solve(XtX + reg, XtY)
                ev = err(beta, stats[("val", li, tn)])
                if best is None or ev < best[0]:
                    best = (ev, float(lam), beta)
            ev, lam, beta = best
            row = {"lambda_rel": lam, "train": err(beta, stats[("train", li, tn)]), "val": ev,
                   "test": err(beta, stats[("test", li, tn)])}
            for cid in SPLITS["test"]:
                row[f"test_{cid}"] = err(beta, stats[(f"test:{cid}", li, tn)])
            res["probe"].setdefault(ln, {})[tn] = row
            print(f"[probes] h_{ln:3s} {tn:6s} lam {lam:.0e}  train {row['train']:.4f}  val {ev:.4f}  "
                  f"test {row['test']:.4f}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    plot(res, args.fig_dir)


def plot(res, fig_dir):
    import matplotlib.pyplot as plt
    C.style()
    fig = C.figure(C.HALF, 0.75)
    ax = fig.add_subplot(111)
    layers = res["layers"]
    xs = np.arange(len(layers))
    labels = {"omega": r"$\boldsymbol{\omega}$", "u": r"$\mathbf{u}$", "u_far": r"$\mathbf{u}_{\mathrm{far}}$",
              "psi": r"$\boldsymbol{\psi}$"}
    colors = {"omega": "#D55E00", "u": C.MODEL_COLOR, "u_far": "#56B4E9", "psi": "#009E73"}
    for tn in res["targets"]:
        ax.plot(xs, [res["probe"][ln][tn]["test"] for ln in layers], marker="o", color=colors[tn], label=labels[tn])
    ax.set_xticks(xs)
    ax.set_xticklabels([f"$h_{l}$" if l != "out" else "latent" for l in layers])
    ax.set_ylim(0, 1)
    ax.set_xlabel("FNO stage")
    ax.set_ylabel("probe error (test)")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12), columnspacing=0.8)
    C.save(fig, fig_dir, "fig_probes")
    plt.close(fig)


if __name__ == "__main__":
    main()
