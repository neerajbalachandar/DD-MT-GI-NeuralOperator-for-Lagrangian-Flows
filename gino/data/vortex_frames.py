"""GPU-resident frame store for the lossless vortex-ring archives (see vortex_raw.py)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch


class CaseData:
    """All frames of one case.  Field arrays can stay on CPU for very large grids."""

    def __init__(self, path, device, load_fields=True, field_device=None):
        with np.load(path) as z:
            self.name = Path(path).stem
            self.time = torch.as_tensor(z["time"], dtype=torch.float64)
            self.dt = (self.time[1:] - self.time[:-1]).to(torch.float32)
            self.x = torch.as_tensor(z["x"], device=device)
            self.gamma = torch.as_tensor(z["gamma"], device=device)
            self.sigma = torch.as_tensor(z["sigma"], device=device)
            self.u_p = torch.as_tensor(z["particle_velocity"], device=device)
            self.J_p = torch.as_tensor(z["particle_jacobian"], device=device)
            self.valid_p = torch.as_tensor(z["particle_velocity_valid"], device=device)
            self.nodes = torch.as_tensor(z["grid_nodes"], device=device)
            self.grid_shape_zyx = tuple(int(v) for v in z["grid_shape_zyx"])
            fd = field_device or device
            if load_fields:
                self.U = torch.as_tensor(z["grid_velocity"], device=fd)
                self.W = torch.as_tensor(z["grid_vorticity"], device=fd)
            else:
                self.U = self.W = None
        self.n_frames, self.n_particles = self.x.shape[:2]

    def frame(self, t):
        return self.x[t], self.gamma[t], self.sigma[t]


def load_split(root, split, device, names=None, load_fields=True, max_grid_nodes_on_gpu=40000):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    cases = []
    for entry in manifest["cases"]:
        if entry["split"] != split or (names and entry["name"] not in names):
            continue
        n_nodes = int(np.prod(entry["grid_shape_zyx"]))
        field_device = device if n_nodes <= max_grid_nodes_on_gpu else "cpu"
        case = CaseData(root / entry["file"], device, load_fields, field_device)
        case.meta = entry
        cases.append(case)
    return cases


def ring_membership(x0: torch.Tensor, n_rings: int = 2) -> torch.Tensor:
    """Assign particles to rings from the initial axial (z) positions (k-means in 1D)."""
    z = x0[:, 2]
    centers = torch.quantile(z, torch.linspace(0.1, 0.9, n_rings, device=z.device, dtype=z.dtype))
    for _ in range(20):
        label = (z.unsqueeze(1) - centers.unsqueeze(0)).abs().argmin(1)
        centers = torch.stack([z[label == k].mean() if (label == k).any() else centers[k] for k in range(n_rings)])
    return label


def ring_diagnostics(x: torch.Tensor, gamma: torch.Tensor, label: torch.Tensor, n_rings: int):
    """Circulation-weighted axial position and radius of each ring."""
    out = []
    w = gamma.norm(dim=-1)
    rad = x[:, :2].norm(dim=-1)
    for k in range(n_rings):
        m = label == k
        if not m.any():
            out.append((float("nan"), float("nan")))
            continue
        wk = w[m] / w[m].sum()
        out.append((float((wk * x[m, 2]).sum()), float((wk * rad[m]).sum())))
    return out


def ring_shape(x: torch.Tensor, gamma: torch.Tensor, label: torch.Tensor, k: int, n_modes: int = 6):
    """Shape diagnostics of ring k (circulation-weighted), all lengths in physical units.

    Returns a dict with
      centre      (x, y, z) ring centre,
      radius      mean distance of the particles from the ring's own axis,
      core        rms distance of the particles from the ring's core circle (core thickness),
      asymmetry   amplitude of azimuthal Fourier modes 1..n_modes of the radial and axial
                  particle displacement (0 for an axisymmetric ring),
      axis_offset distance of the ring centre from the z axis.
    """
    sel = label == k
    if not bool(sel.any()):
        nan = float("nan")
        return {"centre": (nan, nan, nan), "radius": nan, "core": nan, "asymmetry": nan, "axis_offset": nan}
    xs, w = x[sel], gamma[sel].norm(dim=-1)
    w = w / w.sum().clamp_min(1e-30)
    c = (w.unsqueeze(-1) * xs).sum(0)
    d = xs - c
    r = d[:, :2].norm(dim=-1)
    R = (w * r).sum()
    core = torch.sqrt((w * ((r - R) ** 2 + d[:, 2] ** 2)).sum())
    th = torch.atan2(d[:, 1], d[:, 0]).double()
    amp2 = 0.0
    for m in range(1, n_modes + 1):
        e = torch.exp(1j * m * th)
        amp2 += float(((w * (r - R)).to(torch.complex128) * e).sum().abs()) ** 2
        amp2 += float(((w * d[:, 2]).to(torch.complex128) * e).sum().abs()) ** 2
    return {"centre": tuple(float(v) for v in c), "radius": float(R), "core": float(core),
            "asymmetry": amp2 ** 0.5, "axis_offset": float(c[:2].norm())}


def chamfer_distance(a: torch.Tensor, b: torch.Tensor, chunk: int = 4096) -> float:
    """Symmetric mean nearest-neighbour distance between two particle sets (identity-free).

    Particle-identity errors are dominated by core particles orbiting inside the vortex core at a
    slightly wrong phase (physically irrelevant: the vorticity distribution is unchanged); the
    set distance measures how far the predicted particle cloud is from the true one.
    """
    def one_way(p, q):
        return torch.cat([torch.cdist(p[s:s + chunk], q).min(1).values for s in range(0, len(p), chunk)]).mean()
    return float(0.5 * (one_way(a, b) + one_way(b, a)))


def rotation_z(theta: float, device=None, dtype=torch.float32) -> torch.Tensor:
    c, s = math.cos(theta), math.sin(theta)
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=device, dtype=dtype)
