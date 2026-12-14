"""R8: how far the vortex cores rotate per saved interval (justifies the 2 RK4 substeps of the model).

    python scripts/paper/core_rotation.py --out $PAPER/measurements/core_rotation.json

Reads the stored FLOWVPM data only (no model).  For every particle of a ring, in the meridional (r, z) plane:
    centre line  (R_c, Z_c)  = |Gamma|-weighted mean of the ring's particle (r, z), r about the ring's own axis
    offset       (dr, dz)    = particle (r, z) - (R_c, Z_c),       rho = |(dr, dz)|
    Omega_p                  = (dr * u_z' - dz * u_r') / rho^2,   u' = particle velocity - |Gamma|-weighted ring mean
    theta                    = |Omega_p| * dt_saved                (rotation about the core centre per saved interval)
u is the stored FLOWVPM particle velocity.  As a cross-check the angle actually swept between consecutive saved
frames is also measured (it aliases at pi, so it is only reliable for theta below ~2.5).

Statistics over the 7 leapfrog training cases (the isolated ring is reported separately: Gamma = 20 and half the dt),
every --stride-th frame, both rings, particles with rho < 0.2.  Also writes the amplitude factor |R(i theta)| of one
RK4 step, two RK4 substeps and explicit Euler for pure rotation at the measured values.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

EDGES = [0.0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2]
PCT = (10, 50, 90, 99)


def ring_labels(x0):
    """0/1 per particle: the rings start coaxial and separated in z; one label if there is no gap."""
    zs = np.sort(x0[:, 2])
    gaps = np.diff(zs)
    i = int(np.argmax(gaps))
    if gaps[i] > 0.3:
        return (x0[:, 2] > 0.5 * (zs[i] + zs[i + 1])).astype(int)
    return np.zeros(len(x0), int)


def meridional(x, u, w):
    """Offsets from the |Gamma|-weighted core centre line and relative velocity, in the (r, z) plane."""
    c = (w[:, None] * x[:, :2]).sum(0) / w.sum()
    dxy = x[:, :2] - c
    r = np.linalg.norm(dxy, axis=1)
    er = dxy / np.maximum(r, 1e-12)[:, None]
    ur, uz = (u[:, :2] * er).sum(1), u[:, 2]
    mean = lambda a: (w * a).sum() / w.sum()
    return r - mean(r), x[:, 2] - mean(x[:, 2]), ur - mean(ur), uz - mean(uz)


def case_angles(path, stride):
    d = np.load(path)
    X, U, t = d["x"].astype(np.float64), d["particle_velocity"].astype(np.float64), d["time"]
    w = np.linalg.norm(d["gamma"][0].astype(np.float64), axis=1)
    lab = ring_labels(X[0])
    rho_all, th_all, sw_all, core_mean = [], [], [], []
    for f in range(0, len(t) - 1, stride):
        dt = t[f + 1] - t[f]
        for k in range(lab.max() + 1):
            m = lab == k
            dr, dz, ur, uz = meridional(X[f][m], U[f][m], w[m])
            rho = np.hypot(dr, dz)
            th = np.abs((dr * uz - dz * ur) / np.maximum(rho ** 2, 1e-12)) * dt
            dr1, dz1, _, _ = meridional(X[f + 1][m], U[f + 1][m], w[m])
            sw = np.abs(np.angle(np.exp(1j * (np.arctan2(dz1, dr1) - np.arctan2(dz, dr)))))
            core = rho < EDGES[-1]
            rho_all.append(rho[core]); th_all.append(th[core]); sw_all.append(sw[core])
            core_mean.append(float((th[core] * w[m][core]).sum() / w[m][core].sum()))
    return (np.concatenate(rho_all), np.concatenate(th_all), np.concatenate(sw_all), np.array(core_mean),
            float(np.median(np.diff(t))), int(np.median(np.diff(d["steps"]))))


def pct(a):
    return {f"p{p}": float(np.percentile(a, p)) for p in PCT}


def amplitude(theta):
    R = lambda z: 1 + z + z ** 2 / 2 + z ** 3 / 6 + z ** 4 / 24
    return {"theta": float(theta), "euler": float(abs(1 + 1j * theta)), "rk4_1step": float(abs(R(1j * theta))),
            "rk4_2substeps": float(abs(R(0.5j * theta)) ** 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default="processed_data/vortex_rings_v2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=5, help="use every stride-th saved frame")
    args = ap.parse_args()
    man = json.loads((Path(args.data_root) / "manifest.json").read_text())
    cases, pooled = [], {"rho": [], "theta": [], "core_mean": []}
    for c in man["cases"]:
        if c["split"] != "train":
            continue
        rho, th, sw, cm, dt, spi = case_angles(Path(args.data_root) / f"{c['name']}.npz", args.stride)
        ok = th < 2.5                                   # swept angle aliases at pi
        row = {"case": c["name"], "dt_saved": dt, "solver_steps_per_interval": spi,
               "theta": pct(th), "theta_swept": pct(sw), "core_mean_theta": pct(cm),
               "median_abs_diff_velocity_vs_swept_below_2p5": float(np.median(np.abs(th[ok] - sw[ok])))}
        cases.append(row)
        print(f"[R8] {c['name']:36s} dt={dt:.4f} ({spi} solver steps)  theta p10/p50/p90/p99 = "
              + "/".join(f"{v:.2f}" for v in row["theta"].values())
              + "  swept p50/p90 = " + f"{row['theta_swept']['p50']:.2f}/{row['theta_swept']['p90']:.2f}")
        if not c["name"].startswith("isolated"):
            pooled["rho"].append(rho); pooled["theta"].append(th); pooled["core_mean"].append(cm)
    rho, th, cm = (np.concatenate(pooled[k]) for k in ("rho", "theta", "core_mean"))
    bins = []
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        s = th[(rho >= a) & (rho < b)]
        bins.append({"rho_min": a, "rho_max": b, "n": int(len(s)), **pct(s)})
        print(f"[R8] rho in [{a:.3f}, {b:.3f}):  n = {len(s):7d}  theta p10/p50/p90 = "
              f"{np.percentile(s, 10):.2f}/{np.percentile(s, 50):.2f}/{np.percentile(s, 90):.2f}")
    summary = {"theta_all_core": pct(th), "core_mean_theta": pct(cm), "by_rho": bins}
    print(f"[R8] |Gamma|-weighted core mean theta: median {np.median(cm):.2f}, p10-p90 "
          f"{np.percentile(cm, 10):.2f}-{np.percentile(cm, 90):.2f}")
    amp = [amplitude(v) for v in (1.0, float(np.median(cm)), 1.5, float(np.percentile(cm, 90)), 2.0, 2.5, 3.0)]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": {"data_root": args.data_root, "stride": args.stride,
                                        "pooled_cases": "train split without the isolated ring",
                                        "core_radius_cut": EDGES[-1],
                                        "definition": "theta = |Omega_p| dt_saved, Omega_p = meridional angular velocity "
                                                      "about the ring's |Gamma|-weighted core centre line"},
                               "summary": summary, "cases": cases, "amplitude_factor": amp}, indent=1))
    print(f"[R8] wrote {out}")


if __name__ == "__main__":
    main()
