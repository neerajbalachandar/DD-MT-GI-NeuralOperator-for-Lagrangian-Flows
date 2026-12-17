"""Item 8a: does a fixed (absolute-frame) latent box at the co-moving grid spacing fit into GPU memory?

The co-moving box (half extents 2.8, 2.8, 3.3; 24 x 24 x 28 nodes; spacing ~0.24) moves with the rings.  A box
fixed in space must cover the whole trajectory (absolute_center z = 5.5, half extents 2.8, 2.8, 8.3), which at the
same spacing needs 24 x 24 x 70 nodes.  One training step as in stage 2/3 is run for each configuration:
frames_per_step operator losses + one dynamics loss through H intervals, backward, optimizer step, and the peak
allocated GPU memory (torch.cuda.max_memory_allocated) or the out-of-memory error is recorded.

    python scripts/paper_ft/fixed_box_memory.py --out .experiments/paper_ft/analysis/fixed_box_memory.json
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
from gino.data.vortex_frames import load_split  # noqa: E402
from gino.model.vortex_operator import VortexGINO  # noqa: E402
from gino.training.vortex_trainer import VortexTrainer, estimate_scales  # noqa: E402
from gino.utils import load_config  # noqa: E402

CONFIGS = {
    "comoving_24x24x28": [],
    "fixed_24x24x70_modes_12x12x14": ["model.frame=absolute", "model.absolute_center=[0.0,0.0,5.5]",
                                      "model.box_half_extent=[2.8,2.8,8.3]", "model.latent_resolution=[24,24,70]"],
    "fixed_24x24x70_modes_12x12x35": ["model.frame=absolute", "model.absolute_center=[0.0,0.0,5.5]",
                                      "model.box_half_extent=[2.8,2.8,8.3]", "model.latent_resolution=[24,24,70]",
                                      "model.fno_modes=[12,12,35]"],
}


def one_step(cfg, train, val, device, horizon, run_dir):
    model = VortexGINO(cfg["model"]).to(device)
    sc = estimate_scales(train, model)
    model.set_scales(sc["gamma_scale"], sc["velocity_scale"], sc["gradient_scale"],
                     [0.05 * sc["velocity_scale"]] * 3 + [1.0] * 3, gamma_rate_scale=sc["gamma_rate_scale"],
                     dt_ref=sc["dt_ref"])
    tcfg = dict(cfg["training"])
    tr = VortexTrainer(model, train, val, tcfg, run_dir, device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    tr.opt.zero_grad(set_to_none=True)
    batch = int(tcfg.get("frames_per_step", 4))
    case = max(train, key=lambda c: c.n_particles)
    for b in range(batch):
        loss, _ = tr.operator_loss(case, 20 + 10 * b)
        (loss / batch).backward()
    loss, _ = tr.dynamics_loss(case, 20, horizon)
    loss.backward()
    tr.opt.step()
    torch.cuda.synchronize()
    return {"peak_allocated_GiB": torch.cuda.max_memory_allocated(device) / 2 ** 30,
            "peak_reserved_GiB": torch.cuda.max_memory_reserved(device) / 2 ** 30,
            "params_M": sum(p.numel() for p in model.parameters()) / 1e6, "particles": int(case.n_particles)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/vortex_gino_full.yaml")
    ap.add_argument("--horizons", nargs="+", type=int, default=[6, 10], help="6 = stage-2 maximum, 10 = stage 3")
    ap.add_argument("--out", default=".experiments/paper_ft/analysis/fixed_box_memory.json")
    args = ap.parse_args()
    dev = torch.device("cuda")
    run_dir = Path("/tmp") / "fixed_box_memory_unused"
    rows = {"gpu": torch.cuda.get_device_name(dev),
            "gpu_total_GiB": torch.cuda.get_device_properties(dev).total_memory / 2 ** 30, "runs": []}
    base = load_config(ROOT / args.config, [])
    root = ROOT / base["data"]["root"]
    train = load_split(root, "train", dev)
    val = load_split(root, "val", dev)[:1]
    for name, sets in CONFIGS.items():
        cfg = load_config(ROOT / args.config, sets)
        for h in args.horizons:
            torch.manual_seed(0); np.random.seed(0)
            r = {"config": name, "overrides": sets, "horizon": h}
            try:
                r.update(one_step(cfg, train, val, dev, h, run_dir))
                r["status"] = "fits"
            except torch.cuda.OutOfMemoryError as e:
                r["status"] = "out of memory"
                r["error"] = str(e).splitlines()[0][:300]
            torch.cuda.empty_cache()
            print(f"[mem] {name:32s} H={h:2d}: {r['status']}"
                  + (f"  peak {r['peak_allocated_GiB']:.2f} GiB allocated, {r['peak_reserved_GiB']:.2f} reserved"
                     if r["status"] == "fits" else f"  ({r.get('error', '')[:120]})"), flush=True)
            rows["runs"].append(r)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
