"""Item 7b: spectral response of the processor (paper Sec. 11.3) and of the whole operator.

Mode 'latent' (Sec. 11.3, the main result).  State S2, frame 60.  The encoded grid E (FNO input, C channels on the
24 x 24 x 28 latent nodes) is perturbed by a single Fourier mode along y,  E + eps s_c cos(2 pi m j / n_y)  (s_c:
RMS of channel c of E; the same for every x, z node), m = 1..12 (m = 12 is the grid Nyquist mode); physical
wavenumber k = 2 pi m / (n_y dy).  After each FNO stage t (h_0 = lifting, h_1..h_4 = Fourier layers, 'out' = the
projected latent) the response dh_t = h_t[E + dE] - h_t[E] is projected on cos and sin of the same mode along y at
every (channel, x, z); amplitude A_t = RMS over (channel, x, z) of sqrt(a^2 + b^2); gain G_t(k) = A_t / A_in.  Also:
purity = share of ||dh_t||^2 at that mode, and linearity ||dh(eps) - 2 dh(eps/2)|| / ||dh(eps)||.  The Biot-Savart
multiplier falls as |k|^-1; the log-log slope of G_out(k) over m = 1..10 is compared with -1.  Model in float64.

Mode 'gamma' (supplementary, physical space).  State S2, frame 60.  Perturbation of the strengths  Gamma_p -> Gamma_p (1 + eps cos(k y_p))  for k log-spaced over
[0.5, 40] (lengths in the data's units; the latent spacing is 0.243, so the latent Nyquist wavenumber is ~12.9,
and the FNO keeps 12 modes in y over the padded box, k_max ~ 2 pi 12 / (1.25 * 5.6) ~ 10.8;
1/sigma = 10).  Response  du_k = u[Gamma (1 + eps cos ky)] - u[Gamma]  at the particles and at the case's 32^3
grid nodes, for the paper model (float64, see greens_function.py) and for the exact regularised Biot-Savart sum.

Reported per k: ||du_model|| / ||du_exact|| (transfer ratio), the relative error ||du_model - du_exact|| /
||du_exact||, and linearity  ||du(eps) - 2 du(eps/2)|| / ||du(eps)||; the log-log slope of ||du|| against k over the
k range where the exact response is power-law (fit separately for model and exact).

    python scripts/paper_ft/spectral_response.py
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
from gino.data.vortex_frames import CaseData  # noqa: E402
from gino.data.vortex_raw import winckelmans_velocity  # noqa: E402
from greens_function import to_float64  # noqa: E402
from latent_probes import hidden_states  # noqa: E402  (also checks the manual FNO pass against model.fno)


@torch.no_grad()
def fno_states(model, grid):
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
    return [st[0] for st in states]                                         # [W, nz, ny, nx] each


def mode_amplitude(d, m):
    """d [C, nz, ny, nx]; amplitude of mode m along y (RMS over C, z, x of sqrt(a^2 + b^2)) and purity."""
    ny = d.shape[2]
    j = torch.arange(ny, device=d.device, dtype=d.dtype)
    c, s = torch.cos(2 * math.pi * m * j / ny), torch.sin(2 * math.pi * m * j / ny)
    nyq = (2 * m == ny)
    a = torch.einsum("czyx,y->czx", d, c) * (1.0 if nyq else 2.0) / ny
    b = torch.zeros_like(a) if nyq else torch.einsum("czyx,y->czx", d, s) * 2.0 / ny
    amp = torch.sqrt((a * a + b * b).mean())
    energy = ((a * a + b * b) * (ny if nyq else ny / 2)).sum()
    return float(amp), float(energy / (d * d).sum())


@torch.no_grad()
def latent_mode(model, x, g, s, eps, fit_m):
    center = model.frame_center(x, g)
    half, spacing = model.box(x.device, x.dtype)
    idx = (x - center + half) / spacing
    grid = model.encoder(idx, g / (model.gamma_scale * spacing.prod()), s / spacing.mean(), model.res).unsqueeze(0)
    base = fno_states(model, grid)
    ny = grid.shape[3]
    dy = float(spacing[1])
    sc = grid[0].pow(2).mean(dim=(1, 2, 3)).sqrt()                          # [C]
    names = [f"h_{i}" for i in range(len(base) - 1)] + ["out"]
    rows = []
    for m in range(1, ny // 2 + 1):
        j = torch.arange(ny, device=x.device, dtype=x.dtype)
        wave = torch.cos(2 * math.pi * m * j / ny)
        out = {"m": m, "k": 2 * math.pi * m / (ny * dy)}
        resp = {}
        for tag, e in (("eps", eps), ("half", eps / 2)):
            dE = e * sc[:, None, None, None] * wave[None, None, :, None]
            st = fno_states(model, grid + dE.unsqueeze(0))
            resp[tag] = [a - b for a, b in zip(st, base)]
            if tag == "eps":
                a_in, _ = mode_amplitude(dE, m)
        for name, d, dh in zip(names, resp["eps"], resp["half"]):
            amp, pur = mode_amplitude(d, m)
            out[name] = {"gain": amp / a_in, "purity": pur,
                         "linearity_defect": float((d - 2 * dh).norm() / d.norm())}
        rows.append(out)
        print(f"[spectral/latent] m={m:2d} k={out['k']:.2f}  " + "  ".join(
            f"{n}: G {out[n]['gain']:.3g} pur {out[n]['purity']:.2f}" for n in names), flush=True)
    km = np.array([r["k"] for r in rows])
    sel = np.array([fit_m[0] <= r["m"] <= fit_m[1] for r in rows])
    summ = {"perturbation": "E + eps s_c cos(2 pi m j / n_y), per-channel RMS s_c", "eps": eps, "n_y": ny, "dy": dy,
            "fit_m": list(fit_m), "biot_savart_slope": -1.0, "stages": {}}
    for n in names:
        gn = np.array([r[n]["gain"] for r in rows])
        summ["stages"][n] = {"slope": float(np.polyfit(np.log(km[sel]), np.log(gn[sel]), 1)[0]),
                             "purity_median": float(np.median([r[n]["purity"] for r in rows])),
                             "linearity_defect_median": float(np.median([r[n]["linearity_defect"] for r in rows])),
                             "linearity_defect_max": float(np.max([r[n]["linearity_defect"] for r in rows]))}
    return summ, rows


@torch.no_grad()
def model_u(model, x, g, s, qs, chunk=8192):
    enc = model.encode(x, g, s)
    return [torch.cat([model.decode(enc, q[a:a + chunk], need_gradient=False)[0] for a in range(0, len(q), chunk)])
            for q in qs]


def slope(k, y, lo, hi):
    m = (k >= lo) & (k <= hi) & (y > 0)
    return float(np.polyfit(np.log(k[m]), np.log(y[m]), 1)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=".experiments/checkpoints/vortex_gino_finetune/best_model.pt")
    ap.add_argument("--data-root", default="processed_data/vortex_rings_v2")
    ap.add_argument("--case", default="S2")
    ap.add_argument("--frame", type=int, default=60)
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--n-k", type=int, default=16)
    ap.add_argument("--fit", nargs=2, type=float, default=[0.5, 10.0], help="k range of the log-log slope fit")
    ap.add_argument("--eps-latent", type=float, default=1e-3)
    ap.add_argument("--fit-m", nargs=2, type=int, default=[1, 10])
    ap.add_argument("--out", default=".experiments/paper_ft/analysis/spectral_response.json")
    args = ap.parse_args()
    dev = torch.device("cuda")
    model, _ = C.load_operator(args.checkpoint, dev, "model")
    model = to_float64(model)
    (cid, e), = C.manifest_entries(args.data_root, [args.case])
    case = CaseData(Path(args.data_root) / e["file"], dev, False)
    x, g, s = (v.double() for v in case.frame(args.frame))
    hidden_states(model, x, g, s)                                           # asserts the manual FNO pass is exact
    lat_summary, lat_rows = latent_mode(model, x, g, s, args.eps_latent, args.fit_m)
    print(json.dumps(lat_summary, indent=1))
    nodes = case.nodes.to(dev).double()
    qs = {"particles": x, "grid": nodes}
    base_m = dict(zip(qs, model_u(model, x, g, s, list(qs.values()))))
    base_e = {n: winckelmans_velocity(q, x, g, s) for n, q in qs.items()}
    ks = np.logspace(math.log10(0.5), math.log10(40.0), args.n_k)
    rows = []
    for k in ks:
        row = {"k": float(k)}
        for eps_name, eps in (("eps", args.eps), ("half", args.eps / 2)):
            gk = g * (1.0 + eps * torch.cos(k * x[:, 1:2]))
            um = dict(zip(qs, model_u(model, x, gk, s, list(qs.values()))))
            for n, q in qs.items():
                row[f"du_model_{eps_name}_{n}"] = um[n] - base_m[n]
                row[f"du_exact_{eps_name}_{n}"] = winckelmans_velocity(q, x, gk, s) - base_e[n]
        out = {"k": float(k)}
        for n in qs:
            dm, de = row[f"du_model_eps_{n}"], row[f"du_exact_eps_{n}"]
            dmh = row[f"du_model_half_{n}"]
            out[n] = {"norm_model": float(dm.norm()), "norm_exact": float(de.norm()),
                      "transfer_ratio": float(dm.norm() / de.norm()), "rel_error": float((dm - de).norm() / de.norm()),
                      "linearity_defect": float((dm - 2 * dmh).norm() / dm.norm()),
                      "exact_linearity": float((de - 2 * row[f"du_exact_half_{n}"]).norm() / de.norm())}
        rows.append(out)
        print(f"[spectral] k={k:6.2f}  " + "  ".join(
            f"{n}: ratio {out[n]['transfer_ratio']:.3f} err {out[n]['rel_error']:.3f} lin {out[n]['linearity_defect']:.1e}"
            for n in qs), flush=True)
    summary = {"state": f"{cid}@{args.frame}", "eps": args.eps, "perturbation": "Gamma_p (1 + eps cos(k y_p))",
               "fit_range_k": args.fit}
    for n in qs:
        km = np.array([r["k"] for r in rows])
        ym = np.array([r[n]["norm_model"] for r in rows])
        ye = np.array([r[n]["norm_exact"] for r in rows])
        summary[n] = {"slope_model": slope(km, ym, *args.fit), "slope_exact": slope(km, ye, *args.fit),
                      "linearity_defect_median": float(np.median([r[n]["linearity_defect"] for r in rows])),
                      "linearity_defect_max": float(np.max([r[n]["linearity_defect"] for r in rows])),
                      "transfer_ratio_median_in_fit": float(np.median([r[n]["transfer_ratio"] for r in rows
                                                                       if args.fit[0] <= r["k"] <= args.fit[1]])),
                      "rel_error_median_in_fit": float(np.median([r[n]["rel_error"] for r in rows
                                                                  if args.fit[0] <= r["k"] <= args.fit[1]]))}
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"latent": {"summary": dict(lat_summary, state=f"{cid}@{args.frame}"), "rows": lat_rows},
                                "summary": summary, "rows": rows, "checkpoint": args.checkpoint}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
