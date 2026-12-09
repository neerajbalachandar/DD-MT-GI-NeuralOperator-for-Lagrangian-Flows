"""R7: export FNO latents (figure P16) and the V3-vs-V4 discretisation differences (figure P11c).

    python scripts/paper/export_latents.py --checkpoint $CKPT --out $PAPER/measurements/latents

Writes
  <out>/latents.npz      latent [W, nz, ny, nx] and encoder grid [C, nz, ny, nx] of S2 at frames 20/40/70
                         and of V3 and V4 at frame --vframe, with the box centre/half-extent and particles
  <out>/superres.json    per frame (every --every frames): relative difference V3 vs V4 of the exact grid
                         velocity, the decoded grid velocity, the FNO latent and the encoder grid,
                         ||a(V4) - a(V3)|| / ||a(V3)||
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from gino.data.vortex_frames import CaseData  # noqa: E402
from gino.data.vortex_raw import winckelmans_velocity  # noqa: E402
from gino.training.vortex_trainer import decode_chunked  # noqa: E402


@torch.no_grad()
def encode_full(model, x, g, s):
    """Encoder grid (FNO input) and the latent enc['latent'] of one particle set."""
    enc = model.encode(x, g, s)
    half, spacing = model.box(x.device, x.dtype)
    idx = (x - enc["center"] + half) / spacing
    grid = model.encoder(idx, g / (model.gamma_scale * spacing.prod()), s / spacing.mean(), model.res)
    return enc, grid


def rel(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-root", default=str(C.ROOT / "processed_data/vortex_rings_v2"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--s2-frames", nargs="+", type=int, default=[20, 40, 70])
    ap.add_argument("--vframe", type=int, default=40)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, _ = C.load_operator(args.checkpoint, dev)
    files = {cid: e["file"] for cid, e in C.manifest_entries(args.data_root, ("S2", "V3", "V4"))}
    load = lambda cid, fields: CaseData(Path(args.data_root) / files[cid], dev, fields, "cpu")  # noqa: E731

    arrays = {}
    s2 = load("S2", False)
    for f in args.s2_frames:
        x, g, s = s2.frame(f)
        enc, grid = encode_full(model, x, g, s)
        key = f"S2_f{f}"
        arrays[key + "_latent"] = enc["latent"][0].cpu().numpy()
        arrays[key + "_encoder"] = grid.cpu().numpy()
        arrays[key + "_center"] = enc["center"].cpu().numpy()
        arrays[key + "_x"] = x.cpu().numpy()
        arrays[key + "_tstar"] = np.float64(C.TSTAR * float(s2.time[f] - s2.time[0]))
    del s2

    v3, v4 = load("V3", True), load("V4", True)
    # the two archives use different grid z-ranges: compare both discretisations on the V3 grid nodes
    assert v3.n_frames == v4.n_frames
    for cid, case in (("V3", v3), ("V4", v4)):
        x, g, s = case.frame(args.vframe)
        enc, grid = encode_full(model, x, g, s)
        key = f"{cid}_f{args.vframe}"
        arrays[key + "_latent"] = enc["latent"][0].cpu().numpy()
        arrays[key + "_encoder"] = grid.cpu().numpy()
        arrays[key + "_center"] = enc["center"].cpu().numpy()
        arrays[key + "_x"] = x.cpu().numpy()
        arrays[key + "_tstar"] = np.float64(C.TSTAR * float(case.time[args.vframe] - case.time[0]))
    arrays["box_half"] = np.asarray(model.box_half)
    arrays["latent_res_xyz"] = np.asarray(model.res)
    np.savez_compressed(out / "latents.npz", **arrays)

    rows = []
    nodes = v3.nodes.to(dev)
    for f in sorted(set(range(0, v3.n_frames, args.every)) | {v3.n_frames - 1}):
        e3, g3 = encode_full(model, *v3.frame(f))
        e4, g4 = encode_full(model, *v4.frame(f))
        u3, _ = decode_chunked(model, e3, nodes, chunk=16384)
        u4, _ = decode_chunked(model, e4, nodes, chunk=16384)
        x4, g4p, s4 = v4.frame(f)
        U4 = winckelmans_velocity(nodes, x4, g4p, s4)          # exact field of the V4 particles on the V3 grid
        rows.append({"frame": f, "tstar": C.TSTAR * float(v3.time[f] - v3.time[0]),
                     "exact_field": rel(U4, v3.U[f].to(dev)), "decoded_field": rel(u4, u3),
                     "latent": rel(e4["latent"], e3["latent"]), "encoder_grid": rel(g4, g3),
                     "center_shift": float((e4["center"] - e3["center"]).norm())})
    (out / "superres.json").write_text(json.dumps({"rows": rows}, indent=1))
    med = {k: float(np.median([r[k] for r in rows])) for k in ("exact_field", "decoded_field", "latent", "encoder_grid")}
    print(f"[R7] wrote {out / 'latents.npz'} and {out / 'superres.json'}; median V3-vs-V4 differences: {med}")


if __name__ == "__main__":
    main()
