"""Replace the stored grid vorticity by the exact vorticity of the stored particles (item 1 follow-up).

FLOWVPM's computefluiddomain evaluates the grid fields after inserting probe particles at the nodes; the
velocity was already replaced for this reason (gino.data.vortex_raw.add_exact_grid_velocity).  The check of
scripts/paper_ft/check_targets.py showed that the vorticity is contaminated in the same way (1-2 % of the peak
vorticity at nodes far from every particle; > 1 % relative L2 error on 13 of 19 cases, up to 19 % on a frame).

The exact vorticity is the curl of the regularised (Winckelmans) Biot-Savart velocity of the stored particles,
    w(q) = 1/(4 pi) sum_p [ 2 f(r^2) Gamma_p - 2 f'(r^2) r x (r x Gamma_p) ],  r = q - x_p,
    f = (r^2 + 5/2 s^2) / (r^2 + s^2)^(5/2),
which is vorticity_from_jacobian(winckelmans_velocity_jacobian(...)) written without the 3x3 per pair (checked
against it on one frame before anything is written).  The original array is kept in the archive as
``grid_vorticity_flowvpm`` and the relative L2 change over all frames as ``exact_grid_vorticity_vs_flowvpm_rel_l2``;
an archive that already has ``grid_vorticity_flowvpm`` is skipped.

    python scripts/paper_ft/fix_grid_vorticity.py --data-root processed_data/vortex_rings_v2
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from gino.data.vortex_raw import winckelmans_velocity_jacobian  # noqa: E402
from gino.training.vortex_trainer import vorticity_from_jacobian  # noqa: E402


@torch.no_grad()
def exact_vorticity(q, x, gamma, sigma, chunk=2048):
    s2 = (sigma * sigma).unsqueeze(0)
    out = []
    for a in range(0, len(q), chunk):
        r = q[a:a + chunk, None, :] - x[None]
        r2 = (r * r).sum(-1)
        d = r2 + s2
        f = (r2 + 2.5 * s2) / d.pow(2.5)
        fp = d.pow(-2.5) - 2.5 * (r2 + 2.5 * s2) / d.pow(3.5)
        rg = (r * gamma[None]).sum(-1)
        rxrxg = r * rg.unsqueeze(-1) - r2.unsqueeze(-1) * gamma[None]          # r x (r x Gamma)
        w = (2.0 * f.unsqueeze(-1) * gamma[None] - 2.0 * fp.unsqueeze(-1) * rxrxg).sum(1)
        out.append(w / (4.0 * math.pi))
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="processed_data/vortex_rings_v2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dry-run", action="store_true", help="check the formula only, write nothing")
    args = ap.parse_args()
    dev = torch.device(args.device)
    root = Path(args.data_root)
    manifest = json.loads((root / "manifest.json").read_text())

    # formula check against the full Jacobian on one frame (float64)
    with np.load(root / manifest["cases"][0]["file"]) as z:
        q = torch.as_tensor(z["grid_nodes"][::7], device=dev, dtype=torch.float64)
        x, g, s = (torch.as_tensor(z[k][50], device=dev, dtype=torch.float64) for k in ("x", "gamma", "sigma"))
    w_ref = vorticity_from_jacobian(winckelmans_velocity_jacobian(q, x, g, s, chunk=512)[1])
    err = float((exact_vorticity(q, x, g, s) - w_ref).norm() / w_ref.norm())
    print(f"[fix-W] closed form vs curl of the exact Jacobian: rel {err:.2e}", flush=True)
    if err > 1e-10:
        raise SystemExit("formula check failed")
    if args.dry_run:
        return

    for e in manifest["cases"]:
        path = root / e["file"]
        with np.load(path) as z:
            arrays = {k: z[k] for k in z.files}
        if "grid_vorticity_flowvpm" in arrays:
            print(f"[fix-W] {e['name']}: already fixed, skipped", flush=True)
            continue
        nodes = torch.as_tensor(arrays["grid_nodes"], device=dev, dtype=torch.float32)
        exact = np.empty_like(arrays["grid_vorticity"])
        for t in range(len(arrays["x"])):
            x, g, s = (torch.as_tensor(arrays[k][t], device=dev, dtype=torch.float32) for k in ("x", "gamma", "sigma"))
            exact[t] = exact_vorticity(nodes, x, g, s).cpu().numpy()
        orig = arrays["grid_vorticity"]
        rel = float(np.linalg.norm(exact.astype(np.float64) - orig) / np.linalg.norm(exact.astype(np.float64)))
        arrays["grid_vorticity_flowvpm"] = orig
        arrays["grid_vorticity"] = exact
        arrays["exact_grid_vorticity_vs_flowvpm_rel_l2"] = np.asarray(rel)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **arrays)
        tmp.replace(path)
        print(f"[fix-W] {e['name']}: FLOWVPM grid W vs exact relL2 = {rel:.4f} (all {len(exact)} frames)", flush=True)


if __name__ == "__main__":
    main()
