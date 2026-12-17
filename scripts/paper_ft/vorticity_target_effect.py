"""Item 1 follow-up: how much the contaminated stored grid vorticity changes the teacher-forced E(omega) of a
model.  E(omega) is computed against the stored W (as in evaluate_vortex.py) and against the exact vorticity
of the stored particles, on every 10th frame of the given cases.

    python scripts/paper_ft/vorticity_target_effect.py --checkpoint <ckpt> --out <json>
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from evaluate_vortex import decode_field  # noqa: E402
from gino.data.vortex_frames import CaseData  # noqa: E402
from gino.data.vortex_raw import winckelmans_velocity_jacobian  # noqa: E402
from gino.training.vortex_trainer import vorticity_from_jacobian  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=".experiments/checkpoints/vortex_gino_finetune/best_model.pt")
    ap.add_argument("--data-root", default="processed_data/vortex_rings_v2")
    ap.add_argument("--cases", nargs="+", default=["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8",
                                                   "V1", "V2", "V3", "V4", "S1", "S2"])
    ap.add_argument("--out", default=".experiments/paper_ft/analysis/vorticity_target_effect.json")
    args = ap.parse_args()
    dev = torch.device("cuda")
    model, _ = C.load_operator(args.checkpoint, dev, "model")
    res = {}
    for cid, e in C.manifest_entries(args.data_root, args.cases):
        case = CaseData(Path(args.data_root) / e["file"], dev, True)
        rows = []
        for t in range(0, case.n_frames, 10):
            x, g, s = case.frame(t)
            with torch.no_grad():
                _, u, w = decode_field(model, x, g, s, case.nodes, dev)
                _, J = winckelmans_velocity_jacobian(case.nodes.double(), x.double(), g.double(), s.double(), chunk=512)
            We = vorticity_from_jacobian(J).float(); Ws = case.W[t]
            rows.append({"frame": t,
                         "E_w_vs_stored": float((w - Ws).norm() / Ws.norm()),
                         "E_w_vs_exact": float((w - We).norm() / We.norm()),
                         "target_error": float((Ws - We).norm() / We.norm())})
        m = {k: float(np.mean([r[k] for r in rows])) for k in ("E_w_vs_stored", "E_w_vs_exact", "target_error")}
        res[cid] = {"mean": m, "frames": rows}
        print(f"[w-target] {cid}: E(w) vs stored {m['E_w_vs_stored']:.4f}  vs exact {m['E_w_vs_exact']:.4f}  "
              f"(target error {m['target_error']:.4f})", flush=True)
    groups = {"training": [c for c in res if c.startswith("T")], "in_regime": [c for c in res if c[0] in "VS"]}
    summary = {gname: {k: float(np.mean([res[c]["mean"][k] for c in ids])) for k in ("E_w_vs_stored", "E_w_vs_exact", "target_error")}
               for gname, ids in groups.items() if ids}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"checkpoint": args.checkpoint, "summary": summary, "cases": res}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
