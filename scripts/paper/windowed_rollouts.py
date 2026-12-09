"""R5: windowed rollouts (horizon 60 intervals, start frames 1, 11, 21, ...) on every validation and test
case, for the learned operator and for the exact operator inside the same time stepper.

    python scripts/paper/windowed_rollouts.py --checkpoint $CKPT --out $PAPER/measurements/windows.json

Writes per-window e_x(k) = <|x_hat - x|>/R0 and e_ring(k) for k = 0..H (R0 = the case's initial ring
radius), plus metadata.  Figure P13 pools all windows (median and 10-90 % band).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(C.ROOT / "scripts"))
from evaluate_vortex import ring_labels_for, ring_state  # noqa: E402
from gino.data.vortex_frames import CaseData  # noqa: E402


@torch.no_grad()
def window(model, case, start, H, labels, n_rings, R0):
    x, g, s = case.x[start].clone(), case.gamma[start].clone(), case.sigma[start]
    ex, er = [0.0], [0.0]
    for k in range(1, H + 1):
        f = start + k
        if np.isfinite(ex[-1]):
            x, g, _ = model.step(x, g, s, float(case.dt[f - 1]))
        if not (torch.isfinite(x).all() and torch.isfinite(g).all()):
            ex.append(float("nan")); er.append(float("nan")); x.fill_(float("nan")); continue
        ex.append(float((x - case.x[f]).norm(dim=-1).mean()) / R0)
        zt, rt, _, _ = ring_state(case.x[f], case.gamma[f], labels, n_rings)
        zp, rp, _, _ = ring_state(x, g, labels, n_rings)
        er.append(float(np.mean([np.hypot(a - b, c - d) for a, b, c, d in zip(zp, zt, rp, rt)])) / R0)
    return ex, er


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-root", default=str(C.ROOT / "processed_data/vortex_rings_v2"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--operators", nargs="+", default=["model", "exact"])
    ap.add_argument("--cases", nargs="*", default=None, help="case IDs (default: V1-V4, S1-S2, O1-O4, G1)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = torch.device(args.device)
    ids = args.cases or [c for c in C.ORDER if C.group_of(c) != "train"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res = {"meta": {"checkpoint": str(Path(args.checkpoint).resolve()), "horizon": args.horizon,
                    "first": args.first, "every": args.every}, "windows": []}
    if out.is_file():                       # resume: keep finished (case, operator) pairs
        old = json.loads(out.read_text())
        if old.get("meta", {}).get("horizon") == args.horizon:
            res["windows"] = old["windows"]
    done = {(w["case_id"], w["operator"]) for w in res["windows"]}
    for op in args.operators:
        model, _ = C.load_operator(args.checkpoint, dev, op)
        for cid, e in C.manifest_entries(args.data_root, ids):
            if (cid, op) in done:
                continue
            t0 = time.time()
            case = CaseData(Path(args.data_root) / e["file"], dev, False, "cpu")
            labels, n_rings = ring_labels_for(case)
            R0 = max(v for v in ring_state(case.x[0], case.gamma[0], labels, n_rings)[1] if np.isfinite(v))
            starts = list(range(args.first, case.n_frames - args.horizon, args.every))
            for st in starts:
                ex, er = window(model, case, st, args.horizon, labels, n_rings, R0)
                res["windows"].append({"case_id": cid, "group": C.group_of(cid), "operator": op, "start": st,
                                       "e_x": ex, "e_ring": er,
                                       "tstar": [C.TSTAR * float(case.time[st + k] - case.time[st])
                                                 for k in range(args.horizon + 1)]})
            out.write_text(json.dumps(res))
            print(f"[R5] {op:5s} {cid}: {len(starts)} windows, final median e_x="
                  f"{np.nanmedian([w['e_x'][-1] for w in res['windows'] if w['case_id'] == cid and w['operator'] == op]):.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            del case
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    print(f"[R5] wrote {out}")


if __name__ == "__main__":
    main()
