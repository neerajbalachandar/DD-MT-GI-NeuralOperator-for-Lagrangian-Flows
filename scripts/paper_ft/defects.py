"""Item 5: structural defects of the learned operator (paper Sec. 11, tab:defects).

The exact regularised Biot-Savart operator is linear in Gamma (superposition, homogeneity) and rotation
equivariant; it has zero defect in all three.  For the paper model the defects are measured on the states V1-V4,
S1, S2 at frames 20, 90, 160, with relative L2 norms over the case's 32^3 grid nodes (all nodes, all components),
separately for u and for grad u.

* superposition  D = ||u[pair] - u[ring 1] - u[ring 2]|| / ||u[pair]||, rings from frame-0 membership
  (gino.data.vortex_frames.ring_membership).  Two variants:
    own      - every particle set encoded in its own co-moving frame (the model as used);
    common   - all three encoded with the box centred at the pair's centroid (VortexGINO.encode(center=...),
               an optional override that defaults to the model's own frame), which isolates the nonlinearity
               of the FNO from the frame shift.
* homogeneity    D = ||u[alpha Gamma] - alpha u[Gamma]|| / ||alpha u[Gamma]||, alpha in {-1, 0.5, 2}.
* rotation       states rotated by R about the axis through the |Gamma|-weighted centroid c: x' = c + R(x - c),
  Gamma' = R Gamma, queries q' = c + R(q - c);  D_u = ||u'(q') - R u(q)|| / ||u||,
  D_grad = ||J'(q') - R J R^T|| / ||J||.  Rotations: 17, 45, 90 degrees about the ring axis (unit impulse
  direction, z for these coaxial pairs) and 90 degrees about x (ring axis turned across the anisotropic box).
* accuracy (for scale)  teacher-forced E(u), E(grad u) against the exact operator on the same nodes.  grad u on the
  32^3 nodes is dominated by nodes far (> 10 sigma) from every particle, where the model's gradient is poor; the
  harness itself was checked with the exact operator (rotation defect 1e-7, superposition 1e-16).

    python scripts/paper_ft/defects.py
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
from gino.data.vortex_frames import CaseData, ring_membership  # noqa: E402
from gino.data.vortex_raw import winckelmans_velocity_jacobian  # noqa: E402


def rot(axis, deg):
    a = axis / axis.norm()
    t = math.radians(deg)
    K = torch.tensor([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], dtype=a.dtype, device=a.device)
    return torch.eye(3, dtype=a.dtype, device=a.device) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


@torch.no_grad()
def field(model, x, g, s, q, center=None, chunk=8192):
    enc = model.encode(x, g, s, center=center)
    us, Js = [], []
    for a in range(0, len(q), chunk):
        u, J = model.decode(enc, q[a:a + chunk])
        us.append(u)
        Js.append(J)
    return torch.cat(us), torch.cat(Js)


def rel(a, b):
    return float((a - b).norm() / b.norm())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=".experiments/checkpoints/vortex_gino_finetune/best_model.pt")
    ap.add_argument("--data-root", default="processed_data/vortex_rings_v2")
    ap.add_argument("--cases", nargs="+", default=list(C.ABLATION_CASES))
    ap.add_argument("--frames", nargs="+", type=int, default=[20, 90, 160])
    ap.add_argument("--out", default=".experiments/paper_ft/analysis/defects.json")
    args = ap.parse_args()
    dev = torch.device("cuda")
    model, _ = C.load_operator(args.checkpoint, dev, "model")
    rows = []
    for cid, e in C.manifest_entries(args.data_root, args.cases):
        case = CaseData(Path(args.data_root) / e["file"], dev, False)
        lab = ring_membership(case.x[0], 2)
        q = case.nodes.to(dev).float()
        for t in args.frames:
            x, g, s = case.frame(t)
            r = {"state": f"{cid}@{t}"}
            u0, J0 = field(model, x, g, s, q)
            ue, Je = winckelmans_velocity_jacobian(q.double(), x.double(), g.double(), s.double())
            r["accuracy_u"] = rel(u0.double(), ue)              # teacher-forced error on the same nodes, for scale
            r["accuracy_grad"] = rel(J0.double(), Je)
            # superposition
            parts = [(x[lab == k], g[lab == k], s[lab == k]) for k in range(2)]
            u1, J1 = field(model, *parts[0], q)
            u2, J2 = field(model, *parts[1], q)
            r["superposition_own_u"] = rel(u1 + u2, u0)
            r["superposition_own_grad"] = rel(J1 + J2, J0)
            c = model.frame_center(x, g)
            u1c, J1c = field(model, *parts[0], q, center=c)
            u2c, J2c = field(model, *parts[1], q, center=c)
            r["superposition_common_u"] = rel(u1c + u2c, u0)
            r["superposition_common_grad"] = rel(J1c + J2c, J0)
            # homogeneity
            for al in (-1.0, 0.5, 2.0):
                ua, Ja = field(model, x, al * g, s, q)
                r[f"homogeneity_{al:g}_u"] = rel(ua, al * u0)
                r[f"homogeneity_{al:g}_grad"] = rel(Ja, al * J0)
            # rotation
            w = g.norm(dim=-1, keepdim=True)
            cen = (w * x).sum(0) / w.sum()
            imp = 0.5 * torch.linalg.cross(x, g, dim=-1).sum(0)
            for name, axis, deg in (("17", imp, 17.0), ("45", imp, 45.0), ("90", imp, 90.0),
                                    ("90x", torch.tensor([1.0, 0.0, 0.0], device=dev), 90.0)):
                R = rot(axis.float(), deg)
                xr = cen + (x - cen) @ R.T
                qr = cen + (q - cen) @ R.T
                ur, Jr = field(model, xr, g @ R.T, s, qr)
                Ru = u0 @ R.T
                RJR = R @ J0 @ R.T
                r[f"rotation_{name}_u"] = rel(ur, Ru)
                r[f"rotation_{name}_grad"] = rel(Jr, RJR)
            rows.append(r)
            print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else str(v) for k, v in r.items()), flush=True)
    keys = [k for k in rows[0] if k != "state"]
    summary = {k: {"median": float(np.median([r[k] for r in rows])), "max": float(np.max([r[k] for r in rows])),
                   "argmax": rows[int(np.argmax([r[k] for r in rows]))]["state"]} for k in keys}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "states": rows, "checkpoint": args.checkpoint,
                               "norm": "relative L2 over the case's 32^3 grid nodes, all components"}, indent=1))
    for k, v in summary.items():
        print(f"{k:32s} median {v['median']:.4f}  max {v['max']:.4f} ({v['argmax']})")


if __name__ == "__main__":
    main()
