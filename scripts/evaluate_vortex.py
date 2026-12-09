"""Evaluate a trained VortexGINO: field reconstruction + long autoregressive particle rollouts.

    python scripts/evaluate_vortex.py --checkpoint .experiments/checkpoints/vortex_gino_full/best_model.pt
    python scripts/evaluate_vortex.py --quick                      # smoke test: 1 case, 20 steps
    python scripts/evaluate_vortex.py --cases leapfrog_N160_d1p500_g1p000 --rollout-steps 60

Outputs (default: <checkpoint dir>/evaluation_<checkpoint stem>/):
    metrics.json   per-case, per-frame / per-step arrays (teacher-forced fields, rollout) -- ALL cases
    summary.csv    one row per case with the headline numbers; rollout metrics at the horizons
                   30/60/90/120/180 steps (columns h<step>_*, steps clipped to the case length)
    summary.md     overall means per case group (validation / in-regime test / out-of-regime test) at the
                   rollout horizons, a per-case horizon table and a plain-language explanation of every metric
    plots/         PNG figures (see visualization/vortex_plots.py)
    figure_data/   per case <case>.npz (float32) with the raw arrays behind the publication figures
                   (y-plane field slices, rollout particle snapshots, ring / error time series); read by
                   scripts/make_paper_figures.py

Targets: the archives hold the EXACT Biot-Savart grid velocity of the stored particles (FLOWVPM's probe-
contaminated field is kept as grid_velocity_flowvpm) and particle J including the self-induced term.

Metric definitions
------------------
relL2(a, b) = ||a - b||_2 / ||b||_2 over all nodes/particles and components.
Teacher-forced: the operator is evaluated on the TRUE particles of a frame.
    amplitude ratio = <pred, true> / <true, true> (1 = right magnitude, <1 = too weak)
    vortex region   = grid nodes with |omega_true| >= 95th percentile of |omega_true|; far field = the rest.
    *_err_vortex_frac_of_total / *_err_far_frac_of_total = ||err on region|| / ||truth on the FULL grid||:
                   the share of the full-grid relL2 that comes from that region (the squares of the two add
                   up to the square of the full-grid relL2).  Normalising the far-field error by the (tiny)
                   far-field truth norm instead would give misleadingly large numbers.
    particle Gamma-rate relL2: the predicted relative circulation rate (dGamma/dt)/|Gamma| at the true particles
                   (model.gamma_rate on decoder features; J^T Gamma/|Gamma| of the predicted J for
                   gamma_dynamics='stretching') vs the exact (J_p^T Gamma)/|Gamma|.
Rollout: particles are advanced with model.step (model.substeps coupled RK4 substeps per saved interval +
    learned residual) from --start-frame, using only the model's own predictions (no truth after the start).
    set distance / R0 (PRIMARY position metric): identity-free symmetric mean nearest-neighbour (chamfer)
                   distance between the predicted and the true particle clouds (vortex_frames.chamfer_distance),
                   divided by the largest initial ring radius R0.
    particle-identity error / R0: mean_p |x_pred,p - x_true,p| / R0.  Includes the intra-core orbital phase:
                   particles orbit inside the vortex core, and a slightly wrong orbital phase moves them far from
                   "their" true particle although the vorticity distribution is almost unchanged, so this is
                   dominated by a physically irrelevant error (e.g. 0.10 vs set distance 0.03).
    persistence baseline: particles frozen at the start frame (what "no model" scores), same distances.
    ring shape (vortex_frames.ring_shape, per ring, circulation-weighted):
                   core thickness = rms distance of the ring's particles from its core circle;
                   asymmetry = amplitude of the azimuthal Fourier modes 1..6 of the radial + axial particle
                   displacement (0 for an axisymmetric ring) [length];
                   axis offset = distance of the ring centre (x, y) from the ring's initial axis (its true
                   centre at frame 0; the z axis for coaxial rings) [length];
                   core-thickness ratio = mean over rings of core_pred / core_true (1 = correct).
    impulse drift: |I_pred - I_true| / sum_k |I_k,true(start)| with the CENTRED impulse
                   I = 0.5 sum_p (x_p - c) x Gamma_p about the circulation-weighted centroid c (|Gamma| weights)
                   of the same state.  The impulse about the origin is origin-dependent as soon as the predicted
                   net circulation sum_p Gamma_p != 0 (the old definition is kept as impulse_drift_origin).
    net circulation: |sum_p Gamma_p| / sum_p |Gamma_p| (exactly 0 for closed rings; truth ~1e-4).
    sum|Gamma| drift: |S_pred - S_true| / S_true with S = sum_p |Gamma_p| (total circulation magnitude).
    out-of-box fraction: particles outside the co-moving latent box (model.box_half around the
                   circulation centroid); there the operator extrapolates.
    divergence (uses ONLY the predicted state, never the truth): a rollout stops (later steps NaN, "DIV@k" in
                   the table) when values become non-finite, when sum|Gamma| deviates from its start value by more
                   than --diverge-gamma-sum (fraction), or when the mean distance of a ring's particles from that
                   ring's circulation centroid grows beyond --diverge-spread x its start value.
Rings: particles are assigned to rings once, at frame 0 (they keep their identity); coaxial rings are
    clustered on z, the side-by-side free pair on x.  Ring radius = circulation-weighted distance from the
    ring's OWN axis (through its circulation centroid, along its own impulse direction).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from gino.data.vortex_frames import CaseData, chamfer_distance, ring_membership, ring_shape  # noqa: E402
from gino.model.vortex_operator import VortexGINO, circulation_centroid  # noqa: E402
import gino.model.vortex_operator as vo  # noqa: E402
from gino.training.vortex_trainer import decode_chunked, gamma_rate_target, vorticity_from_jacobian  # noqa: E402
from visualization import vortex_plots as vp  # noqa: E402

CHUNK = 16384
HORIZONS = (30, 60, 90, 120, 180)        # rollout steps at which summary.md / summary.csv report metrics
N_SNAPSHOTS = 7                         # rollout particle snapshots stored in figure_data (0, 30, ..., 180)

# Case groups for the overall summary.  The spatial-SR case reuses the initial condition of the TRAINING case
# leapfrog_N320_d1p000_g1p000 (only the output grid is finer), so it says nothing about generalization.
IN_REGIME_TEST = ("leapfrog_N160_d1p500_g1p000", "leapfrog_N320_d1p250_g1p000")
OUT_OF_REGIME_PREFIXES = ("test_outside_regime", "test_temporal_sr")
GROUPS = [("train", "(0) training cases"),
          ("val", "(a) validation cases"),
          ("test_in_regime", "(b) in-regime test cases (" + ", ".join(IN_REGIME_TEST) + ")"),
          ("test_out_of_regime", "(c) out-of-regime test cases (test_outside_regime*, test_temporal_sr*)")]


def case_group(name, split):
    if vp.is_seen_ic_sr(name):
        return "seen_ic_field_sr_check"
    if split == "val":
        return "val"
    if name in IN_REGIME_TEST:
        return "test_in_regime"
    if name.startswith(OUT_OF_REGIME_PREFIXES):
        return "test_out_of_regime"
    return split if split == "train" else "other_test"


# ------------------------------------------------------------------ helpers
# The model's radius_pairs is now fast and exact; the evaluator's former monkeypatch is kept as an alias only.
fast_radius_pairs = vo.radius_pairs


def rel_l2(pred, true):
    return float(torch.linalg.vector_norm(pred - true) / torch.linalg.vector_norm(true).clamp_min(1e-30))


def field_stats(pred, true):
    """relL2, amplitude ratio and Pearson correlation of two [Q,3] fields."""
    p, t = pred.reshape(-1).double(), true.reshape(-1).double()
    tt = float((t * t).sum())
    amp = float((p * t).sum() / max(tt, 1e-30))
    pc, tc = p - p.mean(), t - t.mean()
    corr = float((pc * tc).sum() / ((pc.norm() * tc.norm()).clamp_min(1e-30)))
    return rel_l2(pred, true), amp, corr


def region_frac_of_total(pred, true, mask):
    """||(pred - true)[mask]|| / ||true|| (FULL-field norm): the region's share of the full relL2."""
    return float(torch.linalg.vector_norm((pred - true)[mask]) / torch.linalg.vector_norm(true).clamp_min(1e-30))


def n_rings_for(name):
    if "leapfrog" in name or "free_pair" in name:
        return 2
    return 1


def cluster_1d(v, n):
    """1-D k-means of the values v into n clusters (labels ordered by cluster position)."""
    centers = torch.quantile(v, torch.linspace(0.1, 0.9, n, device=v.device, dtype=v.dtype))
    for _ in range(20):
        label = (v.unsqueeze(1) - centers.unsqueeze(0)).abs().argmin(1)
        centers = torch.stack([v[label == k].mean() if (label == k).any() else centers[k] for k in range(n)])
    return label


def ring_labels_for(case):
    """Ring membership from frame 0 (particles keep their identity).

    Coaxial (leapfrogging) rings are clustered on z; the side-by-side free pair (rings at x = 0 and x = sep,
    both with axes along z) is clustered on x.
    """
    n = n_rings_for(case.name)
    x0 = case.x[0]
    if n == 1:
        return torch.zeros(case.n_particles, dtype=torch.long, device=x0.device), 1
    if "free_pair" in case.name:
        return cluster_1d(x0[:, 0], 2), 2
    return ring_membership(x0, 2), 2


def ring_state(x, gamma, label, n_rings):
    """Per ring: circulation-weighted centroid z, radius about the ring's OWN axis, impulse and spread.

    The axis passes through the ring's circulation centroid along its own impulse direction (z when the
    impulse vanishes).  vortex_frames.ring_diagnostics measures the radius from the global z axis, which is
    wrong for the off-axis ring of the free pair; for coaxial rings both definitions coincide.
    Returns (z, R, impulse 0.5 sum x x Gamma, spread = mean distance of the ring's particles from its
    circulation centroid), each a list over rings.
    """
    w = gamma.norm(dim=-1)
    zs, rs, imps, spreads = [], [], [], []
    ez = torch.tensor([0.0, 0.0, 1.0], device=x.device, dtype=x.dtype)
    for k in range(n_rings):
        m = label == k
        if not bool(m.any()):
            zs.append(float("nan")); rs.append(float("nan")); spreads.append(float("nan"))
            imps.append(torch.full((3,), float("nan"), dtype=torch.float64))
            continue
        wk = w[m] / w[m].sum().clamp_min(1e-30)
        c = (wk.unsqueeze(-1) * x[m]).sum(0)
        imp = 0.5 * torch.cross(x[m], gamma[m], dim=-1).sum(0)
        nrm = imp.norm()
        axis = imp / nrm if bool(torch.isfinite(nrm)) and float(nrm) > 1e-12 else ez
        d = x[m] - c
        rad = (d - (d @ axis).unsqueeze(-1) * axis).norm(dim=-1)
        zs.append(float(c[2]))
        rs.append(float((wk * rad).sum()))
        spreads.append(float(d.norm(dim=-1).mean()))
        imps.append(imp.double().cpu())
    return zs, rs, imps, spreads


def ring_shapes(x, gamma, label, n_rings, axis0):
    """Per ring (lists): core thickness, asymmetry and axis offset from the ring's initial axis.

    axis0: [n_rings, 2] (x, y) of each ring's TRUE centre at frame 0 (the z axis for coaxial rings), so the
    side-by-side free pair (second ring at x = sep) gets a meaningful offset too.
    """
    cores, asyms, offs = [], [], []
    for k in range(n_rings):
        s = ring_shape(x, gamma, label, k)
        cores.append(s["core"]); asyms.append(s["asymmetry"])
        cx, cy = s["centre"][0], s["centre"][1]
        offs.append(math.hypot(cx - axis0[k][0], cy - axis0[k][1]))
    return cores, asyms, offs


def ring_axes0(case, labels, n_rings):
    """(x, y) of each ring's true circulation-weighted centre at frame 0."""
    out = []
    for k in range(n_rings):
        c = ring_shape(case.x[0], case.gamma[0], labels, k)["centre"]
        out.append((c[0], c[1]))
    return out


def net_circulation(g):
    """|sum_p Gamma_p| / sum_p |Gamma_p| (0 for closed vortex rings)."""
    return float(g.sum(0).norm() / g.norm(dim=-1).sum().clamp_min(1e-30))


def centred_impulse(x, g):
    """Linear impulse 0.5 sum_p (x_p - c) x Gamma_p about the circulation-weighted centroid c of (x, g)."""
    c = circulation_centroid(x, g)
    return 0.5 * torch.cross(x - c, g, dim=-1).sum(0).double().cpu()


def set_distance(a, b):
    """Identity-free chamfer distance; NaN for a diverged (non-finite) state."""
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        return float("nan")
    return chamfer_distance(a, b)


def _ratio_mean(p, t):
    v = [a / b for a, b in zip(p, t) if math.isfinite(a) and math.isfinite(b) and b > 0]
    return float(np.mean(v)) if v else float("nan")


def ring_descriptions(case, labels, n_rings):
    """Legend suffix per ring describing where it starts (frame 0), e.g. ' (starts at z=0.00, rel. |Γ| 1.00)'."""
    if n_rings == 1:
        return None
    out = []
    x0, g0 = case.x[0], case.gamma[0]
    for k in range(n_rings):
        m = labels == k
        c = x0[m].mean(0)
        circ = float(g0[m].norm(dim=-1).sum())
        out.append((c, circ))
    total = max(v[1] for v in out) or 1.0
    key = 0 if "free_pair" in case.name else 2
    return [f" (starts at {'xyz'[key]}={vp.fmt(float(c[key]), 2)}, rel. |Γ| {vp.fmt(circ / total, 2)})"
            for c, circ in out]


def ring_note(name):
    if "leapfrog" in name:
        return ("leapfrogging signature: the rear ring shrinks, speeds up and passes through the front ring, "
                "which grows and slows; z-curves cross, radii oscillate in antiphase")
    if "free_pair" in name:
        return ("counter-rotating side-by-side pair (rings at x = 0 and x = sep, clustered on x): the two rings "
                "travel in opposite z directions at nearly constant radius about their own axes")
    if "perturbed" in name:
        return "single ring with a mode-3 azimuthal perturbation (dt 4x smaller than training)"
    return "single ring: steady translation in z at nearly constant radius"


def outside_box_fraction(model, x, gamma):
    center = model.frame_center(x, gamma) if hasattr(model, "frame_center") else circulation_centroid(x, gamma)
    half = torch.tensor(model.box_half, device=x.device, dtype=x.dtype)
    return float(((x - center).abs() > half).any(-1).float().mean())


def nan_to_none(obj):
    if isinstance(obj, dict):
        return {k: nan_to_none(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [nan_to_none(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def grid_plane(case):
    """Indices / coordinates of the grid plane nearest y=0: returns (j, X[nz,nx], Z[nz,nx], y, flat_idx[nz*nx])."""
    nz, ny, nx = case.grid_shape_zyx
    nodes = case.nodes.reshape(nz, ny, nx, 3)
    j = int(nodes[0, :, 0, 1].abs().argmin())
    plane = nodes[:, j]
    flat = (torch.arange(nz).view(nz, 1) * ny + j) * nx + torch.arange(nx).view(1, nx)
    return j, plane[..., 0].cpu().numpy(), plane[..., 2].cpu().numpy(), float(plane[0, 0, 1]), flat.reshape(-1)


# --------------------------------------------------------------- evaluation
@torch.no_grad()
def decode_field(model, x, gamma, sigma, nodes, device):
    enc = model.encode(x, gamma, sigma)
    u, J = decode_chunked(model, enc, nodes.to(device), chunk=CHUNK)
    return enc, u, vorticity_from_jacobian(J)


@torch.no_grad()
def decode_particles(model, enc, x, gamma, chunk=CHUNK):
    """Velocity, gradient and the predicted relative circulation rate (dGamma/dt)/|Gamma| at the particles."""
    us, Js, rates = [], [], []
    for s in range(0, len(x), chunk):
        u, J, h = model.decode(enc, x[s:s + chunk], return_features=True)
        g = gamma[s:s + chunk]
        if getattr(model, "gamma_dynamics", "rate") == "stretching":
            rates.append(gamma_rate_target(J, g))          # the model integrates J^T Gamma itself
        else:
            rates.append(model.gamma_rate(h, g))
        us.append(u); Js.append(J)
    return torch.cat(us), torch.cat(Js), torch.cat(rates)


TF_KEYS = ("u_rel_l2", "w_rel_l2", "u_amp", "w_amp", "u_corr", "w_corr",
           "u_err_vortex_frac_of_total", "u_err_far_frac_of_total",
           "w_err_vortex_frac_of_total", "w_err_far_frac_of_total",
           "particle_u_rel_l2", "particle_J_rel_l2", "particle_gamma_rate_rel_l2")


@torch.no_grad()
def teacher_forced(model, case, frames, device):
    out = {k: [] for k in TF_KEYS}
    out["frames"] = list(frames)
    out["time"] = [float(case.time[t]) for t in frames]
    for t in frames:
        x, g, s = case.frame(t)
        enc, u, w = decode_field(model, x, g, s, case.nodes, device)
        U, W = case.U[t].to(device), case.W[t].to(device)
        wmag = W.norm(dim=-1)
        thr = torch.quantile(wmag[:min(len(wmag), 16_000_000)], 0.95)
        core = wmag >= thr
        ru, au, cu = field_stats(u, U)
        rw, aw, cw = field_stats(w, W)
        out["u_rel_l2"].append(ru); out["u_amp"].append(au); out["u_corr"].append(cu)
        out["w_rel_l2"].append(rw); out["w_amp"].append(aw); out["w_corr"].append(cw)
        out["u_err_vortex_frac_of_total"].append(region_frac_of_total(u, U, core))
        out["u_err_far_frac_of_total"].append(region_frac_of_total(u, U, ~core))
        out["w_err_vortex_frac_of_total"].append(region_frac_of_total(w, W, core))
        out["w_err_far_frac_of_total"].append(region_frac_of_total(w, W, ~core))
        if bool(case.valid_p[t]):
            up, Jp, rate = decode_particles(model, enc, x, g)
            out["particle_u_rel_l2"].append(rel_l2(up, case.u_p[t]))
            out["particle_J_rel_l2"].append(rel_l2(Jp, case.J_p[t]))
            out["particle_gamma_rate_rel_l2"].append(rel_l2(rate, gamma_rate_target(case.J_p[t], g)))
        else:                                   # FLOWVPM writes zeros for frame 0
            for k in ("particle_u_rel_l2", "particle_J_rel_l2", "particle_gamma_rate_rel_l2"):
                out[k].append(float("nan"))
        del enc, u, w, U, W
    return out


def divergence_reason(x, g, labels, n_rings, S0, spread0, crit):
    """Truth-free divergence test of a predicted state; returns a reason string or None."""
    if not (torch.isfinite(x).all() and torch.isfinite(g).all()):
        return "non-finite values"
    S = float(g.norm(dim=-1).sum())
    dev = abs(S / S0 - 1.0)
    if dev > crit["sum_abs_gamma_rel_change"]:
        return f"sum|Γ| changed by {dev:.0%} from its start value"
    sp = ring_state(x, g, labels, n_rings)[3]
    ratio = max(a / b for a, b in zip(sp, spread0) if b > 0)
    if ratio > crit["ring_spread_ratio"]:
        return f"ring spread grew to {ratio:.2f}x its start value"
    return None


@torch.no_grad()
def rollout(model, case, start, steps, field_every, integrator, device, labels, n_rings, crit, substeps=None):
    s = case.sigma[start]
    x, g = case.x[start].clone(), case.gamma[start].clone()
    x_start = x.clone()
    _, r0, imp0, spread0 = ring_state(x, g, labels, n_rings)
    R0 = max(v for v in r0 if math.isfinite(v))
    imp_norm = float(sum(float(v.norm()) for v in imp0)) or 1.0
    S0 = float(g.norm(dim=-1).sum())
    axis0 = ring_axes0(case, labels, n_rings)
    rec = {k: [] for k in ("steps", "time", "set_distance", "set_distance_over_R",
                           "persistence_set_distance_over_R",
                           "position_error", "position_error_over_R", "persistence_error",
                           "persistence_error_over_R", "gamma_rel_l2", "impulse_drift", "impulse_drift_origin",
                           "true_impulse_drift", "net_circulation_pred", "net_circulation_true",
                           "sum_abs_gamma_drift", "sum_abs_gamma_change", "true_sum_abs_gamma_change",
                           "ring_spread_ratio", "true_ring_spread_ratio",
                           "outside_box_fraction", "field_steps", "field_u_rel_l2", "field_w_rel_l2")}
    rec.update({k: [] for k in ("ring_z_true", "ring_z_pred", "ring_R_true", "ring_R_pred",
                                "ring_core_true", "ring_core_pred", "ring_asym_true", "ring_asym_pred",
                                "ring_axis_offset_true", "ring_axis_offset_pred", "core_ratio")})
    I_true0 = sum(imp0)
    Ic_true0 = centred_impulse(x, g)
    field_at = {k for k in range(0, steps + 1, field_every)} | {steps} | {h for h in HORIZONS if h <= steps}
    x_hist, g_hist = [x.cpu().numpy()], [g.cpu().numpy()]
    diverged_at, reason = None, None
    t_wall = time.time()
    for k in range(steps + 1):
        f = start + k
        if k > 0:
            if diverged_at is None:
                x, g, _ = model.step(x, g, s, float(case.dt[f - 1]), integrator, substeps=substeps)
                reason = divergence_reason(x, g, labels, n_rings, S0, spread0, crit)
                if reason is not None:
                    diverged_at = k      # this and all later steps are recorded as NaN
            if diverged_at is not None:
                x = torch.full_like(x, float("nan")); g = torch.full_like(g, float("nan"))
            x_hist.append(x.cpu().numpy())
            g_hist.append(g.cpu().numpy())
        xt, gt = case.x[f], case.gamma[f]
        err = float((x - xt).norm(dim=-1).mean())
        pers = float((x_start - xt).norm(dim=-1).mean())
        zt, rt, it, spt = ring_state(xt, gt, labels, n_rings)
        zp, rp, ip, spp = ring_state(x, g, labels, n_rings)
        St, Sp = float(gt.norm(dim=-1).sum()), float(g.norm(dim=-1).sum())
        rec["steps"].append(k); rec["time"].append(float(case.time[f]))
        sd = set_distance(x, xt)
        rec["set_distance"].append(sd); rec["set_distance_over_R"].append(sd / R0)
        rec["persistence_set_distance_over_R"].append(set_distance(x_start, xt) / R0)
        rec["position_error"].append(err); rec["position_error_over_R"].append(err / R0)
        rec["persistence_error"].append(pers); rec["persistence_error_over_R"].append(pers / R0)
        rec["gamma_rel_l2"].append(rel_l2(g, gt))
        Ic_true = centred_impulse(xt, gt)
        rec["impulse_drift"].append(float((centred_impulse(x, g) - Ic_true).norm()) / imp_norm)
        rec["impulse_drift_origin"].append(float((sum(ip) - sum(it)).norm()) / imp_norm)
        rec["true_impulse_drift"].append(float((Ic_true - Ic_true0).norm()) / imp_norm)
        rec["net_circulation_pred"].append(net_circulation(g))
        rec["net_circulation_true"].append(net_circulation(gt))
        ct, at, ot = ring_shapes(xt, gt, labels, n_rings, axis0)
        cp, apr, op = ring_shapes(x, g, labels, n_rings, axis0)
        rec["ring_core_true"].append(ct); rec["ring_core_pred"].append(cp)
        rec["ring_asym_true"].append(at); rec["ring_asym_pred"].append(apr)
        rec["ring_axis_offset_true"].append(ot); rec["ring_axis_offset_pred"].append(op)
        rec["core_ratio"].append(_ratio_mean(cp, ct))
        rec["sum_abs_gamma_drift"].append(abs(Sp - St) / max(St, 1e-30))
        rec["sum_abs_gamma_change"].append(Sp / S0 - 1.0)
        rec["true_sum_abs_gamma_change"].append(St / S0 - 1.0)
        rec["ring_spread_ratio"].append(max(a / b for a, b in zip(spp, spread0)))
        rec["true_ring_spread_ratio"].append(max(a / b for a, b in zip(spt, spread0)))
        rec["outside_box_fraction"].append(outside_box_fraction(model, x, g) if diverged_at is None else float("nan"))
        rec["ring_z_true"].append(zt); rec["ring_z_pred"].append(zp)
        rec["ring_R_true"].append(rt); rec["ring_R_pred"].append(rp)
        if k in field_at and diverged_at is None:
            _, u, w = decode_field(model, x, g, s, case.nodes, device)
            rec["field_steps"].append(k)
            rec["field_u_rel_l2"].append(rel_l2(u, case.U[f].to(device)))
            rec["field_w_rel_l2"].append(rel_l2(w, case.W[f].to(device)))
            del u, w
    rec["R0"] = R0
    rec["ring_axis0_xy"] = [list(a) for a in axis0]
    rec["start_frame"] = start
    rec["substeps"] = int(substeps or model.substeps)
    rec["diverged_at_step"] = diverged_at
    rec["diverged_reason"] = reason if diverged_at is not None else None
    rec["divergence_criteria"] = dict(crit)
    rec["steps_completed"] = (diverged_at - 1) if diverged_at is not None else steps
    rec["wall_time_s"] = time.time() - t_wall
    return rec, np.stack(x_hist), np.stack(g_hist)


# ------------------------------------------------------------------- plots
@torch.no_grad()
def slice_prediction(model, x, gamma, sigma, case, plane_idx, device):
    nodes = case.nodes[plane_idx.to(case.nodes.device)]
    enc = model.encode(x, gamma, sigma)
    u, J = decode_chunked(model, enc, nodes.to(device), chunk=CHUNK)
    return u.cpu().numpy(), vorticity_from_jacobian(J).cpu().numpy()


@torch.no_grad()
def slice_arrays(model, case, frame, x_pred, g_pred, device):
    """y-plane slice (grid plane nearest y = 0) of truth and the field decoded from (x_pred, g_pred)."""
    _, X, Z, y0, flat = grid_plane(case)
    nz, nx = X.shape
    u_p, w_p = slice_prediction(model, x_pred, g_pred, case.sigma[frame], case, flat, device)
    U = case.U[frame][flat.to(case.U.device)].cpu().numpy()
    W = case.W[frame][flat.to(case.W.device)].cpu().numpy()
    return {"X": X, "Z": Z, "y": y0, "frame": int(frame), "time": float(case.time[frame]),
            "speed_true": np.linalg.norm(U, axis=-1).reshape(nz, nx),
            "speed_pred": np.linalg.norm(u_p, axis=-1).reshape(nz, nx),
            "wy_true": W[:, 1].reshape(nz, nx), "wy_pred": w_p[:, 1].reshape(nz, nx),
            "err_u": np.linalg.norm(u_p - U, axis=-1).reshape(nz, nx)}


def compute_slices(model, case, res, x_hist, g_hist, device):
    """Teacher-forced slices at frames 0 / mid / last and the slice decoded from the last finite rollout state."""
    F = case.n_frames
    out = {"tf": [], "ro": None}
    for f in sorted({0, F // 2, F - 1}):
        x, g, _ = case.frame(f)
        out["tf"].append(slice_arrays(model, case, f, x, g, device))
    ro = res.get("rollout")
    if ro is not None:
        k_last = last_valid_step(ro, x_hist)
        f_last = ro["start_frame"] + k_last
        xp = torch.as_tensor(x_hist[k_last], device=device)
        gp = torch.as_tensor(g_hist[k_last], device=device)
        sl = slice_arrays(model, case, f_last, xp, gp, device)
        sl["step"] = k_last
        out["ro"] = sl
    return out


def last_valid_step(ro, x_hist):
    return [k for k in ro["steps"] if np.isfinite(x_hist[k]).all()][-1]


def make_slice_plot(path, title, sl, x_true_particles, x_pred=None, stats=None):
    X, Z = sl["X"], sl["Z"]
    xt = x_true_particles.cpu().numpy() if torch.is_tensor(x_true_particles) else np.asarray(x_true_particles)
    pt = xt[np.abs(xt[:, 1]) < 0.15][:, [0, 2]]
    pp = None
    zs = [xt[:, 2]]
    if x_pred is not None:
        xp = x_pred.cpu().numpy() if torch.is_tensor(x_pred) else np.asarray(x_pred)
        ok = np.isfinite(xp).all(1)
        pp = xp[ok & (np.abs(xp[:, 1]) < 0.15)][:, [0, 2]]
        if ok.any():
            zs.append(np.clip(xp[ok, 2], xt[:, 2].min() - 3, xt[:, 2].max() + 3))
    zall = np.concatenate(zs)
    crop = (float(zall.min()) - 2.0, float(zall.max()) + 2.0)
    vp.plot_field_slice(path, title=title, X=X, Z=Z, speed_true=sl["speed_true"], speed_pred=sl["speed_pred"],
                        wy_true=sl["wy_true"], wy_pred=sl["wy_pred"], y_plane=sl["y"],
                        particles_true=pt, particles_pred=pp, crop_z=crop, stats=stats, err_u=sl["err_u"])


def case_plots(res, fd, plot_dir):
    """Per-case figures, built ONLY from the result dict and the figure-data arrays (see figure_data), so that
    `--replot` can regenerate them without the model."""
    name, label = res["case"], vp.pretty_case(res["case"])
    tf = res["teacher_forced"]
    tf_lookup = {f: i for i, f in enumerate(tf["frames"])}
    base = {"X": fd["X"], "Z": fd["Z"], "y": float(fd["y_plane"])}
    for j, f in enumerate(fd["tf_frames"]):
        f = int(f)
        sl = dict(base, **{k: fd[f"tf_{k}"][j] for k in SLICE_KEYS})
        i = tf_lookup.get(f)
        stats = {"u_rel_l2": tf["u_rel_l2"][i], "w_rel_l2": tf["w_rel_l2"][i]} if i is not None else None
        make_slice_plot(plot_dir / f"field_slice_{name}_f{f:03d}.png",
                        f"Teacher-forced field reconstruction from the TRUE particles: {label}, frame {f} "
                        f"(t = {float(fd['tf_time'][j]):.3f})", sl, fd["tf_x_true"][j], None, stats)
    ro = res.get("rollout")
    if ro is None or "ro_slice_step" not in fd:
        return
    sl = dict(base, **{k: fd[f"ro_{k}"] for k in SLICE_KEYS})
    k_last, f_last = int(fd["ro_slice_step"]), int(fd["ro_slice_frame"])
    fi = ro["field_steps"].index(k_last) if k_last in ro["field_steps"] else None
    stats = {"u_rel_l2": ro["field_u_rel_l2"][fi], "w_rel_l2": ro["field_w_rel_l2"][fi]} if fi is not None else None
    snap_steps = [int(k) for k in fd["snap_steps"]]
    js = snap_steps.index(k_last)
    make_slice_plot(plot_dir / f"field_slice_rollout_{name}.png",
                    f"Field decoded from ROLLED-OUT particles after {k_last} autoregressive steps: {label}, "
                    f"frame {f_last} (t = {float(fd['ro_slice_time']):.3f})", sl, fd["snap_x_true"][js],
                    fd["snap_x_pred"][js], stats)
    # rollout snapshots (side + top view) at the stored snapshot steps
    n_rings = int(fd["n_rings"])
    desc = ro.get("ring_desc")
    snaps = [{"step": k, "time": ro["time"][k], "x_true": fd["snap_x_true"][j], "x_pred": fd["snap_x_pred"][j],
              "set_dist": ro["set_distance_over_R"][k]} for j, k in enumerate(snap_steps)]
    vp.plot_rollout_snapshots(plot_dir / f"rollout_snapshots_{name}.png", case_label=label, snapshots=snaps,
                              labels=fd["labels"], n_rings=n_rings, ref_radius=ro["R0"], ring_desc=desc,
                              diverged_at=ro["diverged_at_step"])
    t = np.array(ro["time"])
    t_div = ro["time"][ro["diverged_at_step"]] if ro["diverged_at_step"] else None
    vp.plot_ring_dynamics(plot_dir / f"ring_dynamics_{name}.png", case_label=label, time=t,
                          z_true=_arr2(ro["ring_z_true"]), z_pred=_arr2(ro["ring_z_pred"]),
                          r_true=_arr2(ro["ring_R_true"]), r_pred=_arr2(ro["ring_R_pred"]),
                          ring_desc=desc, diverged_time=t_div, note=ring_note(name))
    vp.plot_ring_shape(plot_dir / f"ring_shape_{name}.png", case_label=label, time=t,
                       core_true=_arr2(ro["ring_core_true"]), core_pred=_arr2(ro["ring_core_pred"]),
                       asym_true=_arr2(ro["ring_asym_true"]), asym_pred=_arr2(ro["ring_asym_pred"]),
                       off_true=_arr2(ro["ring_axis_offset_true"]), off_pred=_arr2(ro["ring_axis_offset_pred"]),
                       ring_desc=desc, diverged_time=t_div, free_pair="free_pair" in name)


SLICE_KEYS = ("speed_true", "speed_pred", "wy_true", "wy_pred", "err_u")


def _arr2(v):
    return np.array([[np.nan if a is None else a for a in row] for row in v], dtype=float)


def figure_data(case, res, slices, x_hist, labels, n_rings):
    """Small float32 arrays for scripts/make_paper_figures.py and `--replot` (one npz per case)."""
    f32 = lambda a: np.asarray(a, dtype=np.float32)  # noqa: E731
    d = {"case": np.array(case.name), "group": np.array(res["group"]), "n_rings": np.array(n_rings)}
    tfs = slices["tf"]
    d["X"], d["Z"], d["y_plane"] = f32(tfs[0]["X"]), f32(tfs[0]["Z"]), np.float32(tfs[0]["y"])
    d["tf_frames"] = np.array([s["frame"] for s in tfs])
    d["tf_time"] = f32([s["time"] for s in tfs])
    d["tf_x_true"] = f32(np.stack([case.x[s["frame"]].cpu().numpy() for s in tfs]))
    for key in SLICE_KEYS:
        d[f"tf_{key}"] = f32([s[key] for s in tfs])
    ro = res.get("rollout")
    if ro is None:
        return d
    sl = slices["ro"]
    d["ro_slice_step"], d["ro_slice_frame"], d["ro_slice_time"] = np.array(sl["step"]), np.array(sl["frame"]), \
        np.float32(sl["time"])
    for key in SLICE_KEYS:
        d[f"ro_{key}"] = f32(sl[key])
    start = ro["start_frame"]
    k_last = sl["step"]
    ks = sorted({int(round(v)) for v in np.linspace(0, k_last, N_SNAPSHOTS)})
    d["snap_steps"] = np.array(ks)
    d["snap_time"] = f32([ro["time"][k] for k in ks])
    d["snap_x_true"] = f32(np.stack([case.x[start + k].cpu().numpy() for k in ks]))
    d["snap_x_pred"] = f32(np.stack([x_hist[k] for k in ks]))
    d["labels"] = labels.cpu().numpy().astype(np.int8)
    d["R0"] = np.float32(ro["R0"])
    d["steps"] = np.array(ro["steps"])
    d["time"] = f32(ro["time"])
    for key in ("ring_z_true", "ring_z_pred", "ring_R_true", "ring_R_pred", "ring_core_true", "ring_core_pred",
                "ring_asym_true", "ring_asym_pred", "ring_axis_offset_true", "ring_axis_offset_pred"):
        d[key] = f32(_arr2(ro[key]))
    for key in ("set_distance_over_R", "persistence_set_distance_over_R", "position_error_over_R",
                "persistence_error_over_R", "core_ratio", "impulse_drift", "impulse_drift_origin",
                "true_impulse_drift", "net_circulation_pred", "net_circulation_true", "gamma_rel_l2",
                "sum_abs_gamma_drift"):
        d[key] = f32([np.nan if v is None else v for v in ro[key]])
    d["field_steps"] = np.array(ro["field_steps"])
    d["field_u_rel_l2"] = f32(ro["field_u_rel_l2"])
    d["field_w_rel_l2"] = f32(ro["field_w_rel_l2"])
    return d


@torch.no_grad()
def parity_plot(model, case, plot_dir, device):
    f = case.n_frames // 2
    if not bool(case.valid_p[f]):
        return
    x, g, s = case.frame(f)
    enc = model.encode(x, g, s)
    up, _, rate = decode_particles(model, enc, x, g)
    vp.plot_particle_parity(plot_dir / f"particle_velocity_parity_{case.name}.png",
                            case_label=vp.pretty_case(case.name), frame=f, time=float(case.time[f]),
                            u_true=case.u_p[f].cpu().numpy(), u_pred=up.cpu().numpy(),
                            rate_true=gamma_rate_target(case.J_p[f], g).cpu().numpy(), rate_pred=rate.cpu().numpy())


# ------------------------------------------------------------------ summary
def _mean(v):
    a = np.array([np.nan if x is None else x for x in v], float) if v else np.array([np.nan])
    return float(np.nanmean(a)) if np.isfinite(a).any() else float("nan")


def _nanmean_or_nan(v):
    a = np.array([np.nan if x is None else x for x in v], float)
    return float(np.nanmean(a)) if np.isfinite(a).any() else float("nan")


# Rollout metrics reported at the horizons: (column suffix, short name, plain-language explanation).
HORIZON_METRICS = [
    ("set_dist_over_R", "set distance / R0",
     "PRIMARY position metric: identity-free distance between the predicted and the true particle clouds "
     "(symmetric mean nearest-neighbour / chamfer distance) in units of the initial ring radius R0; "
     "0.05 = the clouds are on average 5% of a ring radius apart"),
    ("persist_set_dist_over_R", "persistence baseline: set distance / R0",
     "the same set distance if the particles had simply stayed where they started; the model must be well "
     "below this"),
    ("identity_err_over_R", "particle-identity error / R0 (includes intra-core orbital phase)",
     "mean distance between each predicted particle and the SAME particle in the truth; particles orbit inside "
     "the vortex core, so a slightly wrong orbital phase inflates this number although the vorticity "
     "distribution is almost unchanged -- read the set distance instead"),
    ("ring_z_err", "ring centroid |Δz|  [length]",
     "error of the rings' axial positions (circulation-weighted centroids, mean over rings): did the rings "
     "travel the right distance / leapfrog at the right time"),
    ("ring_R_err", "ring radius |ΔR|  [length]",
     "error of the ring radii about each ring's own axis (mean over rings)"),
    ("core_ratio", "core-thickness ratio pred/true",
     "predicted / true vortex core thickness (rms distance of a ring's particles from its core circle), mean "
     "over rings; 1 = correct, > 1 = the predicted cores have thickened (smeared vorticity)"),
    ("core_pred", "core thickness, prediction  [length]", "predicted core thickness, mean over rings"),
    ("core_true", "core thickness, truth  [length]", "true core thickness, mean over rings"),
    ("asym_pred", "ring asymmetry, prediction  [length]",
     "amplitude of the azimuthal Fourier modes 1-6 of the particles' radial and axial displacement, mean over "
     "rings; 0 for an axisymmetric ring (compare with the truth below)"),
    ("asym_true", "ring asymmetry, truth  [length]",
     "the same for the truth (~0 for the axisymmetric leapfrogging rings, nonzero for the perturbed ring)"),
    ("axis_offset_pred", "ring axis offset, prediction  [length]",
     "distance of the ring centre from the ring's initial axis (drift off axis), mean over rings; truth ~0"),
    ("field_u_rel_l2", "rollout grid velocity relL2",
     "velocity-field error when the field is decoded from the model's OWN rolled-out particles"),
    ("field_w_rel_l2", "rollout grid vorticity relL2", "the same for the vorticity field"),
    ("impulse_drift", "centred linear-impulse drift vs truth",
     "|I_pred - I_true| / Σ_rings |I_ring| with the impulse I = ½ Σ (x - c) × Γ taken about each state's own "
     "circulation centroid c (origin-independent; the impulse of an inviscid flow is conserved)"),
    ("net_circ_pred", "net circulation |ΣΓ|/Σ|Γ|, prediction",
     "conservation check: the vector sum of all particle circulations relative to their magnitudes; 0 for "
     "closed vortex rings (truth ~1e-4); a nonzero value means the rings no longer close"),
    ("diverged", "rollout diverged by this step (fraction of cases)",
     "share of rollouts that blew up before this step ({rule}); the other metrics are averaged over the "
     "remaining cases only"),
]
HORIZON_FMT = {"diverged": ".2f"}


def horizon_values(ro, h):
    """Rollout metrics at step min(h, last step) (dict keyed by the HORIZON_METRICS suffixes)."""
    steps = ro["steps"]
    k = min(h, steps[-1])
    i = steps.index(k)
    zt, zp = np.array(ro["ring_z_true"][i], float), np.array(ro["ring_z_pred"][i], float)
    rt, rp = np.array(ro["ring_R_true"][i], float), np.array(ro["ring_R_pred"][i], float)
    fs = ro["field_steps"]
    fu = ro["field_u_rel_l2"][fs.index(k)] if k in fs else float("nan")
    fw = ro["field_w_rel_l2"][fs.index(k)] if k in fs else float("nan")
    div = ro["diverged_at_step"] is not None and ro["diverged_at_step"] <= k
    return {"step": k,
            "set_dist_over_R": ro["set_distance_over_R"][i],
            "persist_set_dist_over_R": ro["persistence_set_distance_over_R"][i],
            "identity_err_over_R": ro["position_error_over_R"][i],
            "ring_z_err": _nanmean_or_nan(np.abs(zp - zt)),
            "ring_R_err": _nanmean_or_nan(np.abs(rp - rt)),
            "core_ratio": ro["core_ratio"][i],
            "core_pred": _nanmean_or_nan(ro["ring_core_pred"][i]),
            "core_true": _nanmean_or_nan(ro["ring_core_true"][i]),
            "asym_pred": _nanmean_or_nan(ro["ring_asym_pred"][i]),
            "asym_true": _nanmean_or_nan(ro["ring_asym_true"][i]),
            "axis_offset_pred": _nanmean_or_nan(ro["ring_axis_offset_pred"][i]),
            "field_u_rel_l2": fu if not div else float("nan"),
            "field_w_rel_l2": fw if not div else float("nan"),
            "impulse_drift": ro["impulse_drift"][i],
            "net_circ_pred": ro["net_circulation_pred"][i],
            "diverged": 1.0 if div else 0.0}


def summarize(res):
    tf, ro = res["teacher_forced"], res.get("rollout") or {}
    last = lambda v: float(v[-1]) if v and v[-1] is not None else float("nan")  # noqa: E731
    row = {"case": res["case"], "split": res["split"], "group": res["group"], "particles": res["particles"],
           "grid": "x".join(str(v) for v in res["grid_shape_zyx"]),
           "tf_u_rel_l2": _mean(tf["u_rel_l2"]), "tf_w_rel_l2": _mean(tf["w_rel_l2"]),
           "tf_u_err_vortex_frac_of_total": _mean(tf["u_err_vortex_frac_of_total"]),
           "tf_u_err_far_frac_of_total": _mean(tf["u_err_far_frac_of_total"]),
           "tf_w_err_vortex_frac_of_total": _mean(tf["w_err_vortex_frac_of_total"]),
           "tf_w_err_far_frac_of_total": _mean(tf["w_err_far_frac_of_total"]),
           "tf_u_amp": _mean(tf["u_amp"]), "tf_w_amp": _mean(tf["w_amp"]),
           "tf_u_corr": _mean(tf["u_corr"]), "tf_w_corr": _mean(tf["w_corr"]),
           "tf_particle_u_rel_l2": _mean(tf["particle_u_rel_l2"]),
           "tf_particle_J_rel_l2": _mean(tf["particle_J_rel_l2"]),
           "tf_particle_gamma_rate_rel_l2": _mean(tf["particle_gamma_rate_rel_l2"])}
    if ro:
        div = ro["diverged_at_step"] is not None
        row.update({
            "rollout_steps": ro["steps"][-1], "rollout_steps_completed": ro["steps_completed"],
            "rollout_diverged_at": ro["diverged_at_step"] if div else "",
            "rollout_diverged_reason": ro["diverged_reason"] or "",
            "ro_diverged": 1.0 if div else 0.0,
            "R0": ro["R0"]})
        for h in HORIZONS:
            hv = horizon_values(ro, h)
            row[f"h{h}_step"] = hv.pop("step")
            row.update({f"h{h}_{k}": v for k, v in hv.items()})
        row.update({
            "ro_final_set_dist_over_R": last(ro["set_distance_over_R"]),
            "ro_final_identity_err_over_R": last(ro["position_error_over_R"]),
            "ro_final_gamma_rel_l2": last(ro["gamma_rel_l2"]),
            "ro_final_sum_abs_gamma_drift": last(ro["sum_abs_gamma_drift"]),
            "ro_final_impulse_drift_centred": last(ro["impulse_drift"]),
            "ro_final_impulse_drift_origin": last(ro["impulse_drift_origin"]),
            "ro_max_outside_box_fraction": float(np.nanmax(np.array(ro["outside_box_fraction"], float))),
            "ro_wall_time_s": ro["wall_time_s"],
        })
    return row


GROUP_ABBREV = {"val": "val", "test_in_regime": "in-reg", "test_out_of_regime": "OOR",
                "seen_ic_field_sr_check": "seenIC", "train": "train", "other_test": "test"}


def print_table(rows):
    cols = [("case", 46, "s"), ("group_str", 6, "s"), ("tf_u_rel_l2", 6, ".3f"), ("tf_w_rel_l2", 6, ".3f"),
            ("tf_particle_u_rel_l2", 6, ".3f"), ("steps_str", 7, "s"),
            ("h30_set_dist_over_R", 6, ".3f"), ("h90_set_dist_over_R", 6, ".3f"), ("h180_set_dist_over_R", 6, ".3f"),
            ("h180_persist_set_dist_over_R", 7, ".3f"),
            ("h30_core_ratio", 6, ".2f"), ("h90_core_ratio", 6, ".2f"), ("h180_core_ratio", 6, ".2f"),
            ("h30_field_u_rel_l2", 6, ".3f"), ("h90_field_u_rel_l2", 6, ".3f"), ("h180_field_u_rel_l2", 6, ".3f")]
    heads = ["case", "group", "TF u", "TF ω", "TF u_p", "steps", "SD@30", "SD@90", "SD@180", "pers180",
             "co@30", "co@90", "co@180", "u@30", "u@90", "u@180"]
    print("  ".join(h.ljust(w) if i < 2 else h.rjust(w) for i, (h, (_, w, _f)) in enumerate(zip(heads, cols))))
    for r in rows:
        r = dict(r)
        div = r.get("rollout_diverged_at", "")
        r["steps_str"] = f"DIV@{div}" if div != "" else str(r.get("rollout_steps", "-"))
        r["group_str"] = GROUP_ABBREV.get(r.get("group"), r.get("group", ""))
        cells = []
        for i, (k, w, fmt) in enumerate(cols):
            v = r.get(k, "")
            try:
                s = format(v, fmt) if v != "" else "-"
            except (TypeError, ValueError):
                s = str(v)
            s = s[:w]
            cells.append(s.ljust(w) if i < 2 else s.rjust(w))
        print("  ".join(cells))


# Teacher-forced metrics (group means): metric key, short name, plain-language explanation.
OVERALL_METRICS = [
    ("tf_u_rel_l2", "TF grid velocity relL2",
     "error of the velocity field decoded from the TRUE particles, relative to the field's size (0 = perfect, 1 = "
     "as large as the field itself)"),
    ("tf_w_rel_l2", "TF grid vorticity relL2",
     "same for the vorticity (curl of the predicted velocity gradient); harder than velocity because vorticity "
     "is concentrated in thin cores"),
    ("tf_u_err_vortex_frac_of_total", "TF velocity error share: vortex region",
     "part of the full-grid velocity relL2 that comes from the 5% of nodes with the strongest vorticity"),
    ("tf_u_err_far_frac_of_total", "TF velocity error share: far field",
     "part of the full-grid velocity relL2 that comes from the remaining 95% of nodes (squares of the two "
     "shares add up to the square of the full relL2)"),
    ("tf_particle_u_rel_l2", "TF particle velocity relL2",
     "error of the velocity the model predicts AT the particles, which is what moves them in a rollout"),
    ("tf_particle_J_rel_l2", "TF particle velocity-gradient relL2",
     "error of the predicted velocity gradient at the particles (includes the self-induced term)"),
    ("tf_particle_gamma_rate_rel_l2", "TF particle circulation-rate relL2",
     "error of the predicted rate of change of each particle's circulation (vortex stretching), which "
     "drives the circulation in a rollout"),
    ("rollout_steps_completed", "rollout steps completed",
     "how many saved-frame intervals the model was rolled out before stopping or diverging"),
]


def _group_cell(vals, fmt=".4g"):
    vals = np.asarray(vals, float)
    n_ok = int(np.isfinite(vals).sum())
    if not n_ok:
        return f"- (n=0/{len(vals)})"
    s = format(float(np.nanmean(vals)), fmt)
    return s if n_ok == len(vals) else f"{s} (n={n_ok}/{len(vals)})"


def _md(s):
    """Escape '|' (as in |Δz|) inside a markdown table cell."""
    return str(s).replace("|", "\\|")


def _row_val(r, key):
    v = r.get(key, "")
    return np.nan if v == "" or v is None else float(v)


def overall_summary(rows, meta):
    """Markdown text with mean metrics per case group (seen-IC super-resolution case excluded)."""
    lines = ["# VortexGINO evaluation: overall summary", "",
             f"checkpoint `{meta['checkpoint']}` (epoch {meta['epoch']}), integrator {meta['integrator']} with "
             f"{meta['substeps']} substeps per saved interval" + (" -- QUICK smoke test" if meta.get("quick") else ""),
             "", "TF = teacher-forced (decoded from the TRUE particles); rollout = autoregressive from frame "
             f"{meta['start_frame']} using only the model's own predictions. Group means over the cases of each "
             "group (finite values only; '(n=a/b)' when only a of the b cases contribute).", ""]
    present = [g for g, _ in GROUPS if any(r["group"] == g for r in rows)]
    lines += ["## Teacher-forced field reconstruction (group means)", ""]
    lines += ["| metric | " + " | ".join(dict(GROUPS)[g] for g in present) + " |",
              "|" + "---|" * (len(present) + 1)]
    for key, short, _ in OVERALL_METRICS:
        cells = [_group_cell([_row_val(r, key) for r in rows if r["group"] == g]) for g in present]
        lines.append(f"| {_md(short)} | " + " | ".join(cells) + " |")
    lines += ["", "## Rollout metrics at increasing horizons (group means)", "",
              "Steps are saved-frame intervals (clipped to each case's length). Long horizons are reported for "
              "completeness; errors grow with the horizon.", ""]
    for g in present:
        grows = [r for r in rows if r["group"] == g]
        lines += [f"### {dict(GROUPS)[g]}  ({len(grows)} case{'s' if len(grows) != 1 else ''})", "",
                  "| metric | " + " | ".join(f"step {h}" for h in HORIZONS) + " |",
                  "|" + "---|" * (len(HORIZONS) + 1)]
        for suf, short, _ in HORIZON_METRICS:
            fmt = HORIZON_FMT.get(suf, ".3g")
            cells = [_group_cell([_row_val(r, f"h{h}_{suf}") for r in grows], fmt) for h in HORIZONS]
            lines.append(f"| {_md(short)} | " + " | ".join(cells) + " |")
        lines.append("")
    missing = [lab for g, lab in GROUPS if g not in present]
    if missing:
        lines += ["Not evaluated in this run: " + "; ".join(missing) + ".", ""]
    # per-case horizon table (all cases)
    hs = [h for h in (30, 90, 180) if h in HORIZONS]
    lines += ["## Per case: key rollout metrics at steps " + "/".join(str(h) for h in hs), "",
              "SD = set distance / R0 (persistence baseline in brackets), core = core-thickness ratio pred/true, "
              "u = rollout grid velocity relL2.", "",
              "| case | group | " + " | ".join(f"SD@{h}" for h in hs) + " | " +
              " | ".join(f"core@{h}" for h in hs) + " | " + " | ".join(f"u@{h}" for h in hs) + " |",
              "|" + "---|" * (2 + 3 * len(hs))]

    def c(r, key, fmt):
        v = _row_val(r, key)
        return format(v, fmt) if math.isfinite(v) else "-"
    for r in rows:
        sd = [f"{c(r, f'h{h}_set_dist_over_R', '.3f')} [{c(r, f'h{h}_persist_set_dist_over_R', '.2f')}]" for h in hs]
        co = [c(r, f"h{h}_core_ratio", ".2f") for h in hs]
        fu = [c(r, f"h{h}_field_u_rel_l2", ".3f") for h in hs]
        lines.append(f"| {r['case']} | {GROUP_ABBREV.get(r['group'], r['group'])} | " + " | ".join(sd + co + fu) + " |")
    lines += ["", "## Cases per group", ""]
    for g, lab in GROUPS:
        names = [r["case"] for r in rows if r["group"] == g]
        if names:
            lines.append(f"* {lab}: " + ", ".join(names))
    excluded = [r for r in rows if r["group"] not in dict(GROUPS)]
    if excluded:
        lines += ["", "Excluded from the group means above (still in the per-case table, metrics.json and "
                      "summary.csv):"]
        for r in excluded:
            why = ("seen IC: field super-resolution check only (same initial condition as the training case "
                   "leapfrog_N320_d1p000_g1p000; only the output grid is finer)"
                   if r["group"] == "seen_ic_field_sr_check" else f"group '{r['group']}'")
            lines.append(f"* {r['case']}: {why}")
    lines += ["", "## What the metrics mean", ""]
    rule = vp.divergence_rule_text([{"rollout": {"divergence_criteria": meta["divergence_criteria"]}}])
    for key, short, expl in OVERALL_METRICS:
        lines.append(f"* **{short}** (`{key}`): {expl}.")
    for suf, short, expl in HORIZON_METRICS:
        lines.append(f"* **{short}** (`h<step>_{suf}`): {expl.format(rule=rule)}.")
    lines.append("* R0 = largest initial ring radius of the case (circulation-weighted, about the ring's own axis).")
    return "\n".join(lines) + "\n"


def summary_plots(results, plot_dir, meta, ck_history=None):
    """All-case figures (error growth, teacher-forced errors, training curves)."""
    in_reg = [r for r in results if r["group"] in ("val", "test_in_regime")]
    rest = [r for r in results if r["group"] not in ("val", "test_in_regime")]
    if in_reg:
        vp.plot_error_vs_step(plot_dir / "error_vs_step.png", in_reg,
                              scope="leapfrogging validation + in-regime test cases")
    if rest:
        vp.plot_error_vs_step(plot_dir / "error_vs_step_out_of_regime.png", rest,
                              scope="out-of-regime test cases + 64³ seen-IC resolution check",
                              mean_groups=("test_out_of_regime",))
    vp.plot_field_error_vs_time(plot_dir / "field_error_vs_time.png", results)
    # The checkpoint stores the history only up to its own (best) epoch; prefer the run's full
    # history.json when it sits next to the checkpoint, and mark the evaluated epoch.
    history = ck_history or []
    hist_file = meta.get("history_file")
    if hist_file and Path(hist_file).is_file():
        try:
            full = json.loads(Path(hist_file).read_text())
            if len(full) >= len(history):
                history = full
        except (OSError, ValueError):
            pass
    ck_path = Path(meta["checkpoint"])
    tc = meta.get("train_config") or {}
    vp.plot_training_curves(plot_dir / "training_curves.png", history,
                            title=f"Training history of {ck_path.parent.name}; evaluated checkpoint "
                                  f"{ck_path.name} = epoch {meta.get('epoch')} (dotted line)",
                            selected_epoch=meta.get("epoch"),
                            operator_epochs=tc.get("operator_epochs"), total_epochs=tc.get("epochs"),
                            rollout_steps=tc.get("val_rollout_steps"), rollout_start=tc.get("val_rollout_start"))


def write_summaries(out, rows, meta):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else ("" if v is None else v)) for k, v in r.items()})
    summary_md = overall_summary(rows, meta)
    (out / "summary.md").write_text(summary_md)
    return summary_md


def replot(eval_dir):
    """Regenerate every figure except the particle parity plots from metrics.json + figure_data/ (no model)."""
    eval_dir = Path(eval_dir)
    data = json.loads((eval_dir / "metrics.json").read_text())
    plot_dir = eval_dir / "plots"
    for res in data["cases"]:
        fp = eval_dir / "figure_data" / f"{res['case']}.npz"
        if not fp.is_file():
            print(f"[replot] no figure data for {res['case']}; skipped")
            continue
        with np.load(fp) as z:
            fd = {k: z[k] for k in z.files}
        case_plots(res, fd, plot_dir)
        print(f"[replot] {res['case']}")
    summary_plots(data["cases"], plot_dir, data["meta"])
    write_summaries(eval_dir, [summarize(res) for res in data["cases"]], data["meta"])
    print(f"[replot] done: {plot_dir}, summary.csv, summary.md")


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=str(HERE / ".experiments/checkpoints/vortex_gino_full/best_model.pt"))
    ap.add_argument("--data-root", default=str(HERE / "processed_data/vortex_rings_v2"))
    ap.add_argument("--splits", nargs="+", default=["test", "val"])
    ap.add_argument("--cases", nargs="*", default=None, help="subset of case names (default: all in --splits)")
    ap.add_argument("--rollout-steps", type=int, default=None, help="default: to the end of each case")
    ap.add_argument("--start-frame", type=int, default=0)
    ap.add_argument("--field-every", type=int, default=10,
                    help="teacher-forced field metrics every N frames; rollout field metrics every N steps")
    ap.add_argument("--integrator", default=None, help="default: the checkpoint's training integrator (rk4)")
    ap.add_argument("--substeps", type=int, default=None, help="RK substeps per saved interval (default: model's)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--no-figure-data", action="store_true",
                    help="do not write <out>/figure_data/<case>.npz (raw arrays for scripts/make_paper_figures.py)")
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 case, 20 rollout steps, 3 field frames")
    ap.add_argument("--diverge-gamma-sum", type=float, default=0.5,
                    help="rollout counts as diverged when sum|Gamma| deviates from its start value by more than "
                         "this fraction (then NaN)")
    ap.add_argument("--diverge-spread", type=float, default=3.0,
                    help="rollout counts as diverged when the mean distance of a ring's particles from its "
                         "circulation centroid exceeds this multiple of its start value (then NaN)")
    ap.add_argument("--operator", choices=("model", "exact"), default="model",
                    help="'exact': replace the learned operator by direct Winckelmans Biot-Savart summation inside "
                         "the same stepper (substeps, relaxation; dGamma/dt = J^T Gamma, no residual). The "
                         "checkpoint still supplies the stepper settings.")
    ap.add_argument("--no-residual", action="store_true", help="ablation: switch off the learned residual")
    ap.add_argument("--no-relaxation", action="store_true", help="ablation: switch off the relaxation")
    ap.add_argument("--net-circulation-projection", action="store_true",
                    help="restore sum(Gamma) after every interval (also on if the checkpoint config enables it)")
    ap.add_argument("--impulse-projection", action="store_true",
                    help="restore the linear impulse 1/2 sum x x Gamma of the initial state after every interval")
    ap.add_argument("--pair-search", choices=("cdist", "cell"), default=None,
                    help="near-field neighbour search (identical pairs; 'cell' = cell list)")
    ap.add_argument("--no-teacher-forced", action="store_true",
                    help="skip teacher-forced metrics (rollout-only runs; TF entries are NaN)")
    ap.add_argument("--save-trajectories", action="store_true",
                    help="write <out>/trajectories/<case>.npz with every rolled-out particle position (float32), "
                         "the true positions and the ring labels (for the paper snapshot figures)")
    ap.add_argument("--exact-pairs", action="store_true",
                    help="no-op (kept for compatibility): the model's neighbour search is already fast and exact")
    ap.add_argument("--replot", default=None, metavar="EVAL_DIR",
                    help="only regenerate the figures (all but the parity plots), summary.csv and summary.md of an "
                         "existing evaluation directory from its metrics.json + figure_data/; no model or GPU needed")
    args = ap.parse_args()
    if args.replot:
        return replot(args.replot)
    crit = {"non_finite": True, "sum_abs_gamma_rel_change": args.diverge_gamma_sum,
            "ring_spread_ratio": args.diverge_spread}

    device = torch.device(args.device)
    ck_path = Path(args.checkpoint)
    out = Path(args.out) if args.out else ck_path.parent / f"evaluation_{ck_path.stem}"
    plot_dir = out / "plots"
    fig_dir = out / "figure_data"
    out.mkdir(parents=True, exist_ok=True)
    if not args.no_figure_data:
        fig_dir.mkdir(exist_ok=True)
    ck = torch.load(ck_path, map_location=device, weights_only=False)
    model = VortexGINO(ck["model_config"]).to(device)
    model.load_state_dict(ck["model_state_dict"])          # drops neuralop's '_metadata' itself
    if args.pair_search:
        vo.set_pair_search(args.pair_search)
    if args.operator == "exact":
        from gino.model.exact_operator import ExactVortexOperator
        model = ExactVortexOperator.from_model(model)
    if args.no_residual:
        model.residual_enabled = False
    if args.no_relaxation:
        model.relaxation["enabled"] = False
    if args.net_circulation_projection:
        model.conservation["net_circulation"] = True
    if args.impulse_projection:
        model.conservation["impulse"] = True
    model.eval()
    train_cfg = ck.get("train_config") or {}
    integrator = args.integrator or train_cfg.get("integrator", "rk4")
    substeps = int(args.substeps or model.substeps)
    print(f"[model] {ck_path}  epoch={ck.get('epoch')}  score={ck.get('score')}  integrator={integrator} "
          f"x{substeps} substeps  gamma_dynamics={model.gamma_dynamics}  box_half={model.box_half}")

    root = Path(args.data_root)
    manifest = json.loads((root / "manifest.json").read_text())
    entries = [e for e in manifest["cases"] if e["split"] in args.splits and (not args.cases or e["name"] in args.cases)]
    entries.sort(key=lambda e: (args.splits.index(e["split"]), e["name"]))
    if args.quick:
        entries = entries[:1]
    if not entries:
        raise SystemExit(f"no cases match splits={args.splits} cases={args.cases}")
    print(f"[data] {len(entries)} case(s): {[e['name'] for e in entries]}")

    results, rows = [], []
    for e in entries:
        t0 = time.time()
        # Particles on the device, grid fields on CPU (moved per frame) so many cases fit in little memory.
        case = CaseData(root / e["file"], device, True, "cpu")
        case.meta = e
        F = case.n_frames
        start = min(max(0, args.start_frame), F - 2)
        steps = (F - 1 - start) if args.rollout_steps is None else min(args.rollout_steps, F - 1 - start)
        if args.quick:
            steps = min(steps, 20)
            frames = sorted({0, F // 2, F - 1})
        else:
            frames = sorted(set(range(0, F, args.field_every)) | {F - 1})
        labels, n_rings = ring_labels_for(case)
        group = case_group(case.name, e["split"])
        res = {"case": case.name, "split": e["split"], "group": group, "particles": case.n_particles,
               "grid_shape_zyx": list(case.grid_shape_zyx), "categories": e.get("evaluation_categories", []),
               "n_rings": n_rings, "dt_mean": float(case.dt.mean())}
        if group == "seen_ic_field_sr_check":
            res["note"] = vp.SEEN_IC_NOTE
        if args.no_teacher_forced:
            res["teacher_forced"] = {k: [float("nan")] * len(frames) for k in TF_KEYS}
            res["teacher_forced"].update(frames=list(frames), time=[float(case.time[t]) for t in frames])
        else:
            res["teacher_forced"] = teacher_forced(model, case, frames, device)
        ro, x_hist, g_hist = rollout(model, case, start, steps, args.field_every, integrator, device,
                                     labels, n_rings, crit, substeps)
        ro["ring_desc"] = ring_descriptions(case, labels, n_rings)
        if args.save_trajectories:
            (out / "trajectories").mkdir(exist_ok=True)
            np.savez_compressed(out / "trajectories" / f"{case.name}.npz", x_pred=x_hist.astype(np.float32),
                                x_true=case.x[start:start + steps + 1].cpu().numpy().astype(np.float32),
                                labels=np.asarray(labels.cpu() if torch.is_tensor(labels) else labels),
                                time=np.asarray(ro["time"]), start=start)
        res["rollout"] = ro
        row = summarize(res)
        rows.append(row)
        print(f"[case] {vp.pretty_case(case.name)}: TF u={row['tf_u_rel_l2']:.3f} w={row['tf_w_rel_l2']:.3f} "
              f"u_p={row['tf_particle_u_rel_l2']:.3f} Γrate={row['tf_particle_gamma_rate_rel_l2']:.3f} | rollout "
              f"{steps} steps{'' if ro['diverged_at_step'] is None else ' (DIVERGED at step %d: %s)' % (ro['diverged_at_step'], ro['diverged_reason'])}: "
              + "  ".join(f"@{h}: SD/R0={row[f'h{h}_set_dist_over_R']:.3f} core×={row[f'h{h}_core_ratio']:.2f} "
                          f"u={row[f'h{h}_field_u_rel_l2']:.3f}" for h in (30, 90, 180))
              + f"  (identity err/R0 @180 {row['h180_identity_err_over_R']:.3f}, persistence SD/R0 @180 "
              f"{row['h180_persist_set_dist_over_R']:.3f}, impulse drift centred/origin "
              f"{row['ro_final_impulse_drift_centred']:.3f}/{row['ro_final_impulse_drift_origin']:.3f}, outBox="
              f"{row['ro_max_outside_box_fraction']:.2f}) ({time.time() - t0:.0f}s)", flush=True)
        if not (args.no_plots and args.no_figure_data):
            slices = compute_slices(model, case, res, x_hist, g_hist, device)
            fd = figure_data(case, res, slices, x_hist, labels, n_rings)
            if not args.no_figure_data:
                np.savez_compressed(fig_dir / f"{case.name}.npz", **fd)
            if not args.no_plots:
                case_plots(res, fd, plot_dir)
                parity_plot(model, case, plot_dir, device)
        results.append(res)
        del case, x_hist, g_hist
        if device.type == "cuda":
            torch.cuda.empty_cache()

    meta = {"checkpoint": str(ck_path.resolve()), "epoch": ck.get("epoch"), "score": ck.get("score"),
            "history_file": str((ck_path.parent / "history.json").resolve())
            if (ck_path.parent / "history.json").is_file() else None,
            "horizons": list(HORIZONS),
            "integrator": integrator, "substeps": substeps, "gamma_dynamics": model.gamma_dynamics,
            "operator": args.operator, "residual": bool(getattr(model, "residual_enabled", True)),
            "relaxation": dict(model.relaxation), "conservation": dict(model.conservation),
            "frame": getattr(model, "frame", "comoving"),
            "start_frame": args.start_frame, "field_every": args.field_every,
            "quick": args.quick, "box_half_extent": model.box_half, "divergence_criteria": crit,
            "groups": {g: lab for g, lab in GROUPS},
            "train_config": {k: train_cfg.get(k) for k in ("operator_epochs", "epochs", "val_rollout_steps",
                                                           "val_rollout_start")}}
    (out / "metrics.json").write_text(json.dumps(nan_to_none({"meta": meta, "cases": results}), indent=1))
    summary_md = write_summaries(out, rows, meta)
    if not args.no_plots:
        summary_plots(results, plot_dir, meta, ck.get("history", []))
    print()
    print_table(rows)
    print("\nTF = teacher-forced from true particles (mean over frames); SD@k = rollout set distance / R0 at step "
          "k (identity-free); pers180 = the same for particles frozen at the start; co@k = core-thickness ratio "
          "pred/true; u@k = grid velocity relL2 decoded from the rolled-out particles (DIV@k: diverged at step k, "
          "later values NaN).\ngroup: val = validation, in-reg = "
          "in-regime test, OOR = out-of-regime test, seenIC = " + vp.SEEN_IC_NOTE + " (excluded from the summary).")
    print("\n" + summary_md)
    if device.type == "cuda":
        print(f"[gpu] peak allocated memory: {torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB")
    print(f"[done] metrics: {out / 'metrics.json'}\n       summary: {out / 'summary.csv'}\n"
          f"       overall: {out / 'summary.md'}" + ("" if args.no_plots else f"\n       plots:   {plot_dir}")
          + ("" if args.no_figure_data else f"\n       figure data: {fig_dir}"))


if __name__ == "__main__":
    main()
