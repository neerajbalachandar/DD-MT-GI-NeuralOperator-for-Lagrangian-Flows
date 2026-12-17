"""Item 2: conditioning of the stretching term (paper Sec. 6.2, Prop. conditioning, contribution 3).

a. kappa_p = ||grad u||_2 ||Gamma_p|| / ||(grad u)^T Gamma_p|| per particle from the reference data (stored particle
   gradient, which is FLOWVPM's FMM gradient completed with the self term; item 1c: within 0.41 % of direct
   summation), spectral norm, in-regime cases V1-V4, S1, S2, every 10th frame from frame 10.
b. teacher-forced with the paper model on the same frames, against the exact rate s = (grad u)^T Gamma / ||Gamma||:
   E(rate from the predicted gradient) = E((grad u_theta)^T Gamma / ||Gamma||), E(grad u_theta) and E(s_theta)
   (the rate head).  Relative L2 over all particles and components of a frame, averaged over frames.

    python scripts/paper_ft/stretching_conditioning.py --out .experiments/paper_ft/analysis/stretching_conditioning.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "scripts", HERE):
    sys.path.insert(0, str(p))
import common as C  # noqa: E402
from evaluate_vortex import decode_particles  # noqa: E402
from gino.data.vortex_frames import CaseData  # noqa: E402
from gino.training.vortex_trainer import gamma_rate_target  # noqa: E402


def rel(a, b):
    return float((a - b).norm() / b.norm())


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=".experiments/checkpoints/vortex_gino_finetune/best_model.pt")
    ap.add_argument("--data-root", default="processed_data/vortex_rings_v2")
    ap.add_argument("--cases", nargs="+", default=list(C.ABLATION_CASES))
    ap.add_argument("--out", default=".experiments/paper_ft/analysis/stretching_conditioning.json")
    args = ap.parse_args()
    dev = torch.device("cuda")
    model, _ = C.load_operator(args.checkpoint, dev, "model")
    kappa_all, per_case = [], {}
    for cid, e in C.manifest_entries(args.data_root, args.cases):
        case = CaseData(Path(args.data_root) / e["file"], dev, False)
        frames = [t for t in range(10, case.n_frames, 10) if bool(case.valid_p[t])]
        kap, rows = [], []
        for t in frames:
            x, g, s = case.frame(t)
            J = case.J_p[t].double()
            gd = g.double()
            num = torch.linalg.matrix_norm(J, ord=2) * gd.norm(dim=-1)
            den = torch.einsum("nji,nj->ni", J, gd).norm(dim=-1)
            kap.append((num / den.clamp_min(1e-300)).cpu().numpy())
            s_true = gamma_rate_target(case.J_p[t], g)                       # (grad u)^T Gamma / |Gamma|
            enc = model.encode(x, g, s)
            _, Jp, rate = decode_particles(model, enc, x, g)
            rows.append({"frame": t,
                         "E_rate_from_gradient": rel(gamma_rate_target(Jp, g), s_true),
                         "E_grad_u": rel(Jp, case.J_p[t]),
                         "E_rate_head": rel(rate, s_true)})
        k = np.concatenate(kap)
        kappa_all.append(k)
        m = {key: float(np.mean([r[key] for r in rows])) for key in ("E_rate_from_gradient", "E_grad_u", "E_rate_head")}
        per_case[cid] = {"kappa": {"median": float(np.median(k)), "p10": float(np.percentile(k, 10)),
                                   "p90": float(np.percentile(k, 90)), "n_particles": int(len(k))},
                         "teacher_forced": m, "frames": rows}
        print(f"[kappa] {cid}: kappa median {np.median(k):.1f} (p10 {np.percentile(k, 10):.1f}, p90 "
              f"{np.percentile(k, 90):.1f}) | E(rate from grad u) {m['E_rate_from_gradient']:.3f}  "
              f"E(grad u) {m['E_grad_u']:.4f}  E(s head) {m['E_rate_head']:.4f}", flush=True)
    k = np.concatenate(kappa_all)
    summary = {"kappa": {"median": float(np.median(k)), "p10": float(np.percentile(k, 10)),
                         "p90": float(np.percentile(k, 90)), "mean": float(np.mean(k)), "n": int(len(k)),
                         "definition": "||grad u||_2 ||Gamma|| / ||(grad u)^T Gamma||, stored completed particle gradient"},
               "teacher_forced_in_regime_mean": {key: float(np.mean([per_case[c]["teacher_forced"][key] for c in per_case]))
                                                 for key in ("E_rate_from_gradient", "E_grad_u", "E_rate_head")},
               "cases": list(per_case), "frames": "every 10th from frame 10", "checkpoint": args.checkpoint}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "per_case": per_case}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
