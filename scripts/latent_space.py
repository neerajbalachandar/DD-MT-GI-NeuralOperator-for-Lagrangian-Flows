"""Export the data behind panel (b) of the concept figure: the GINO stages evaluated on one real frame.

Put this file in scripts/ of the repo and run, for the case and frame shown in panel (a):

    python scripts/latent_space.py --checkpoint .experiments/checkpoints/vortex_gino_full/best_model.pt \
        --case leapfrog_N160_d1p500_g1p000 --frame 38

Writes <out>/panel_b_data.npz (a few MB) and quick-look PNGs in <out>/. Send the .npz back.

What it saves (all in the plane of the rings, z = circulation centroid, which is the centre of the latent box):
  particles      x, y relative to the box centre, |Gamma_p| and sigma_p  (stage 1: input)
  box            half extent, spacing and resolution of the co-moving latent grid
  encoder slice  output of the StencilEncoder (the grid that enters the FNO), all channels     (stage 1 -> 2)
  latent slice   output of the FNO, all channels                                               (stage 2)
  plane fields   |u| and omega_z decoded by the model on a fine grid of query points, and the
                 exact regularized Biot-Savart values at the same points                       (stage 3)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from gino.model.vortex_operator import VortexGINO                      # noqa: E402
from gino.data.vortex_frames import load_split                         # noqa: E402
from gino.data.vortex_raw import winckelmans_velocity_jacobian         # noqa: E402
from gino.training.vortex_trainer import decode_chunked, vorticity_from_jacobian  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-root", default=str(HERE / "processed_data/vortex_rings_v2"))
    ap.add_argument("--case", required=True, help="case name as in manifest.json (e.g. leapfrog_N160_d1p500_g1p000)")
    ap.add_argument("--frame", type=int, default=38)
    ap.add_argument("--plane-res", type=int, default=200, help="query points per side of the decoded plane")
    ap.add_argument("--out", default=str(HERE / ".experiments/paper/panel_b"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = args.device

    ck = torch.load(args.checkpoint, map_location=dev, weights_only=False)
    model = VortexGINO(ck["model_config"]).to(dev)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    dtype = next(model.parameters()).dtype

    case = None
    for split in ("train", "val", "test"):
        found = load_split(args.data_root, split, dev, names=[args.case], load_fields=False)
        if found:
            case = found[0]
            break
    if case is None:
        raise SystemExit(f"case {args.case!r} not found in {args.data_root}/manifest.json")
    x, g, s = (t.to(dtype) for t in case.frame(args.frame))
    print(f"{case.name}  frame {args.frame}  t = {float(case.time[args.frame]):.6f}  N = {len(x)}")

    with torch.no_grad():
        # stage 1 -> 2: the encoder grid, exactly as in VortexGINO.encode
        center = model.frame_center(x, g)
        half, spacing = model.box(x.device, x.dtype)
        idx = (x - center + half) / spacing
        gamma_hat = g / (model.gamma_scale * spacing.prod())
        sigma_cells = s / spacing.mean()
        grid = model.encoder(idx, gamma_hat, sigma_cells, model.res)        # [C, nz, ny, nx]
        latent = model.fno(grid.unsqueeze(0))[0]                            # [W, nz, ny, nx]

        # slice through the box centre (= ring plane): linear interpolation between the two nearest z-planes
        kz = float(half[2] / spacing[2])
        k0 = int(np.floor(kz))
        w = kz - k0
        k1 = min(k0 + 1, grid.shape[1] - 1)
        enc_slice = ((1 - w) * grid[:, k0] + w * grid[:, k1]).cpu().numpy()       # [C, ny, nx]
        lat_slice = ((1 - w) * latent[:, k0] + w * latent[:, k1]).cpu().numpy()   # [W, ny, nx]

        # stage 3: decode on a fine grid of query points in the same plane, and the exact values there
        R = args.plane_res
        lin_x = torch.linspace(-float(half[0]), float(half[0]), R, device=dev, dtype=dtype)
        lin_y = torch.linspace(-float(half[1]), float(half[1]), R, device=dev, dtype=dtype)
        YY, XX = torch.meshgrid(lin_y, lin_x, indexing="ij")
        q = torch.stack((XX, YY, torch.zeros_like(XX)), -1).reshape(-1, 3) + center
        enc = model.encode(x, g, s)
        u_p, J_p = decode_chunked(model, enc, q, chunk=8192)
        u_e, J_e = winckelmans_velocity_jacobian(q, x, g, s, chunk=512)
        wz_p = vorticity_from_jacobian(J_p)[:, 2]
        wz_e = vorticity_from_jacobian(J_e)[:, 2]

    xr = (x - center).cpu().numpy()
    np.savez_compressed(
        out / "panel_b_data.npz",
        case=case.name, frame=args.frame, time=float(case.time[args.frame]),
        center=center.cpu().numpy(), half=half.cpu().numpy(), spacing=spacing.cpu().numpy(),
        res_xyz=np.array(model.res), fno_modes_xyz=np.array(model.cfg.get("fno_modes", [12, 12, 14])),
        particles_xy=xr[:, :2], particles_z=xr[:, 2],
        gamma_mag=g.norm(dim=-1).cpu().numpy(), sigma=s.cpu().numpy(),
        enc_slice=enc_slice, lat_slice=lat_slice, kz=kz,
        plane_x=lin_x.cpu().numpy(), plane_y=lin_y.cpu().numpy(),
        umag_pred=u_p.norm(dim=-1).reshape(R, R).cpu().numpy(),
        umag_exact=u_e.norm(dim=-1).reshape(R, R).cpu().numpy(),
        wz_pred=wz_p.reshape(R, R).cpu().numpy(), wz_exact=wz_e.reshape(R, R).cpu().numpy(),
    )
    rel = float((u_p - u_e).norm() / u_e.norm())
    print(f"saved {out / 'panel_b_data.npz'}   relative L2 of |u| on the plane: {rel:.3f}")

    # quick-look PNGs (for checking only; the panel is drawn from the .npz)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ext = [-float(half[0]), float(half[0]), -float(half[1]), float(half[1])]
        ce = int(np.argmax(enc_slice.reshape(len(enc_slice), -1).std(1)))
        cl = int(np.argmax(lat_slice.reshape(len(lat_slice), -1).std(1)))
        fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
        ax[0].scatter(xr[:, 0], xr[:, 1], s=0.3, c=g.norm(dim=-1).cpu().numpy(), cmap="coolwarm")
        ax[0].set_title("particles")
        ax[1].imshow(enc_slice[ce], origin="lower", extent=ext, cmap="RdBu_r")
        ax[1].set_title(f"encoder channel {ce}")
        ax[2].imshow(lat_slice[cl], origin="lower", extent=ext, cmap="RdBu_r")
        ax[2].set_title(f"FNO output channel {cl}")
        ax[3].imshow(u_p.norm(dim=-1).reshape(R, R).cpu().numpy(), origin="lower", extent=ext, cmap="viridis")
        ax[3].set_title("decoded |u|")
        for a in ax:
            a.set_aspect("equal")
        fig.savefig(out / "panel_b_quicklook.png", dpi=150, bbox_inches="tight")
        print(f"quick look: {out / 'panel_b_quicklook.png'}")
    except Exception as e:                                          # plotting is optional
        print("quick-look plot skipped:", e)


if __name__ == "__main__":
    main()