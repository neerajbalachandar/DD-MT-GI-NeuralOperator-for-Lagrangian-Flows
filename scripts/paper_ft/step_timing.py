"""Wall time of one saved interval (model.step) at a real state, for the model-choice comparison (brief 0.1).

    python scripts/paper_ft/step_timing.py --checkpoints s2ck=<ckpt> ft=<ckpt> --out <json>

Same GPU, same state (S2 = leapfrog_N320_d1p250_g1p000, frame 0, N = 2880), each checkpoint with its own
configuration (FT: net-circulation projection on).  CUDA synchronisation, 5 warm-up calls, median of 30.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from gino.data.vortex_frames import load_split  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints", nargs="+", required=True, metavar="NAME=PATH")
    ap.add_argument("--data-root", default="processed_data/vortex_rings_v2")
    ap.add_argument("--case", default="leapfrog_N320_d1p250_g1p000")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = torch.device(args.device)
    case = load_split(args.data_root, "test", dev, names=[args.case], load_fields=False)[0]
    rows = []
    for spec in args.checkpoints:
        name, path = spec.split("=", 1)
        model, _ = C.load_operator(path, dev, "model")
        dtype = next(model.parameters()).dtype
        x, g, s = (t.to(dtype) for t in case.frame(args.frame))
        dt = float(case.dt[args.frame])

        def call():
            with torch.no_grad():
                model.step(x, g, s, dt)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
        for _ in range(args.warmup):
            call()
        ts = []
        for _ in range(args.reps):
            t0 = time.perf_counter(); call(); ts.append(time.perf_counter() - t0)
        rows.append({"model": name, "checkpoint": path, "conservation": dict(model.conservation),
                     "N": int(len(x)), "median_s": statistics.median(ts), "times_s": ts})
        print(f"[step-timing] {name:6s} N={len(x)}  {1e3 * statistics.median(ts):.2f} ms per saved interval "
              f"(conservation {dict(model.conservation)})", flush=True)
    gpu = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"meta": {"gpu": gpu, "case": args.case, "frame": args.frame,
                                                   "warmup": args.warmup, "reps": args.reps, "statistic": "median"},
                                          "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
