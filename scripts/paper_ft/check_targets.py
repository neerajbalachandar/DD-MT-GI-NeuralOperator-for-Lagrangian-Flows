"""Item 1: integrity of the training targets (paper Sec. 8.2).

For every case of manifest.json and frames 10, 90, 170:
  a. grid vorticity: ||W_stored - W_exact|| / ||W_exact||, W_exact = curl of the exact Winckelmans gradient
     at the grid nodes (STOP condition: > 1 % on any case);
  b. grid velocity: the stored exact_grid_velocity_vs_flowvpm_rel_l2 (FLOWVPM probe-particle velocity vs
     the exact field of the stored particles, all frames), min/median/max over 32^3 cases and G1 (64^3);
     plus a recomputation check of the stored (replaced) grid velocity at the three frames;
  c. particle gradient: ||J_stored - J_exact|| / ||J_exact|| with J_exact from direct summation including the
     self term; J_stored is FLOWVPM's FMM gradient completed with the self term (both the stored completed
     array and particle_jacobian_flowvpm + self term are checked);
  d. saved interval: 10 * dt_mean (t* = Gamma_1 t / R0^2, Gamma_1 = 10, R0 = 1).

    python scripts/paper_ft/check_targets.py --out .experiments/paper_ft/analysis/targets.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from gino.data.vortex_raw import self_induced_jacobian, winckelmans_velocity_jacobian  # noqa: E402
from gino.training.vortex_trainer import vorticity_from_jacobian  # noqa: E402


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="processed_data/vortex_rings_v2")
    ap.add_argument("--frames", nargs="+", type=int, default=[10, 90, 170])
    ap.add_argument("--out", default=".experiments/paper_ft/analysis/targets.json")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = torch.device(args.device)
    root = Path(args.data_root)
    manifest = json.loads((root / "manifest.json").read_text())
    rows = []
    for e in manifest["cases"]:
        cid = C.case_id(e["name"]) or e["name"]
        with np.load(root / e["file"]) as z:
            a = {k: z[k] for k in z.files}
        nodes = torch.as_tensor(a["grid_nodes"], device=dev, dtype=torch.float64)
        r = {"id": cid, "name": e["name"], "grid": int(round(len(a["grid_nodes"]) ** (1 / 3))),
             "dt_mean": float(e["dt_mean"]), "saved_interval_tstar": float(C.TSTAR * e["dt_mean"]),
             "stored_exact_grid_velocity_vs_flowvpm_rel_l2": float(a["exact_grid_velocity_vs_flowvpm_rel_l2"])
             if "exact_grid_velocity_vs_flowvpm_rel_l2" in a else None,
             "frames": {}}
        for t in args.frames:
            x = torch.as_tensor(a["x"][t], device=dev, dtype=torch.float64)
            g = torch.as_tensor(a["gamma"][t], device=dev, dtype=torch.float64)
            s = torch.as_tensor(a["sigma"][t], device=dev, dtype=torch.float64)
            Ug, Jg = winckelmans_velocity_jacobian(nodes, x, g, s, chunk=512)
            Wg = vorticity_from_jacobian(Jg).cpu().numpy()
            _, Jp = winckelmans_velocity_jacobian(x, x, g, s, chunk=512)
            Jp = Jp.cpu().numpy()
            f = {"grid_vorticity_rel_l2": rel(a["grid_vorticity"][t].astype(np.float64), Wg),
                 "grid_velocity_stored_vs_recomputed_rel_l2": rel(a["grid_velocity"][t].astype(np.float64),
                                                                   Ug.cpu().numpy()),
                 "particle_J_stored_rel_l2": rel(a["particle_jacobian"][t].astype(np.float64), Jp)}
            if "particle_jacobian_flowvpm" in a:
                full = a["particle_jacobian_flowvpm"][t].astype(np.float64) + self_induced_jacobian(
                    a["gamma"][t], a["sigma"][t])
                f["particle_J_flowvpm_plus_self_rel_l2"] = rel(full, Jp)
                f["particle_J_flowvpm_without_self_rel_l2"] = rel(a["particle_jacobian_flowvpm"][t].astype(np.float64), Jp)
            r["frames"][str(t)] = f
            print(f"[targets] {cid:3s} t={t:3d}  W {f['grid_vorticity_rel_l2']:.4%}  U(recomp) "
                  f"{f['grid_velocity_stored_vs_recomputed_rel_l2']:.2e}  J {f['particle_J_stored_rel_l2']:.4%}",
                  flush=True)
            del Ug, Jg
        r["grid_vorticity_rel_l2_max"] = max(v["grid_vorticity_rel_l2"] for v in r["frames"].values())
        rows.append(r)
    order = {k: i for i, k in enumerate(C.ORDER)}
    rows.sort(key=lambda r: order.get(r["id"], 99))
    g32 = [r["stored_exact_grid_velocity_vs_flowvpm_rel_l2"] for r in rows if r["grid"] == 32]
    g64 = [r["stored_exact_grid_velocity_vs_flowvpm_rel_l2"] for r in rows if r["grid"] == 64]
    Jall = [v["particle_J_stored_rel_l2"] for r in rows for v in r["frames"].values()]
    Wall = [r["grid_vorticity_rel_l2_max"] for r in rows]
    summary = {
        "frames": args.frames,
        "grid_vorticity_rel_l2": {"min": min(Wall), "median": float(np.median(Wall)), "max": max(Wall),
                                  "worst_case": max(rows, key=lambda r: r["grid_vorticity_rel_l2_max"])["id"]},
        "stop_grid_vorticity_over_1pct": [r["id"] for r in rows if r["grid_vorticity_rel_l2_max"] > 0.01],
        "flowvpm_grid_velocity_rel_l2_32": {"min": min(g32), "median": float(np.median(g32)), "max": max(g32)},
        "flowvpm_grid_velocity_rel_l2_64": {"min": min(g64), "median": float(np.median(g64)), "max": max(g64)},
        "particle_J_rel_l2": {"min": min(Jall), "median": float(np.median(Jall)), "max": max(Jall)},
        "saved_interval_tstar": {r["id"]: round(r["saved_interval_tstar"], 4) for r in rows},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "cases": rows}, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"[targets] wrote {out}")


if __name__ == "__main__":
    main()
