"""Item 6: learned near-field radial profile against the regularised Biot-Savart profile (paper Sec. 4.3).

The explicit near-field term of the decoder is  u_near(q) = sum_c m_c sum_p a_c(rho) env(r) sigma_p^-3 (r x Gamma_p),
r = q - x_p, rho = |r| / sigma_p, env = cosine cut-off to zero at r_c.  The Winckelmans kernel in the same form is
u = sum_p a*(rho) sigma_p^-3 (r x Gamma_p) with a*(rho) = -(rho^2 + 5/2) / (4 pi (rho^2 + 1)^(5/2)).
Plotted on rho in [0, 4]: the learned mix sum_c m_c a_c(rho), the same times the envelope (sigma = 0.1, the
value of every case), and a*.

Unit check: one isolated particle (Gamma = e_z, sigma = 0.1) at the origin, queries along x; u_near from the model's
own NearFieldKernel + near_mix (the code path used in decode) against the formula above evaluated by hand from
theta, and against the exact winckelmans_velocity.  The near-field term alone is not the model's velocity: the
decoder MLP also receives V and T as features; the model's full response to one particle is item 4 (fig_greens).

    python scripts/paper_ft/nearfield_profile.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, HERE):
    sys.path.insert(0, str(p))
import common as C  # noqa: E402
from gino.data.vortex_raw import winckelmans_velocity  # noqa: E402


def a_star(rho):
    return -(rho ** 2 + 2.5) / (4.0 * math.pi * (rho ** 2 + 1.0) ** 2.5)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=".experiments/checkpoints/vortex_gino_finetune/best_model.pt")
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--out", default=".experiments/paper_ft/analysis/nearfield_profile.json")
    ap.add_argument("--fig-dir", default=".experiments/paper_ft/figures")
    args = ap.parse_args()
    dev = torch.device("cuda")
    model, _ = C.load_operator(args.checkpoint, dev, "model")
    near, mix = model.near, model.near_mix.detach().double()
    rc, s = near.cutoff, args.sigma
    rho = torch.linspace(0.0, 4.0, 401, dtype=torch.float64, device=dev)
    th = near.theta.detach().double()
    z = (rho[:, None] - near.centers.double()) / near.width
    a_c = torch.exp(-z * z) @ th.t()                                    # [R, C]
    learned = a_c @ mix
    dist = rho * s
    env = 0.5 * (torch.cos(math.pi * dist / rc) + 1.0) * (dist < rc)
    learned_env = learned * env
    exact = a_star(rho)

    # unit check with one isolated particle
    x = torch.zeros(1, 3, device=dev)
    g = torch.tensor([[0.0, 0.0, 1.0]], device=dev)
    sg = torch.full((1,), s, device=dev)
    rq = torch.linspace(0.05, 0.4, 36, device=dev)
    q = torch.stack((rq, torch.zeros_like(rq), torch.zeros_like(rq)), -1)
    V, _ = near(q, x, g, sg, need_grad=False)
    u_code = torch.einsum("c,qci->qi", model.near_mix, V).double()
    rho_q = (rq / s).double()
    zq = (rho_q[:, None] - near.centers.double()) / near.width
    envq = 0.5 * (torch.cos(math.pi * rq.double() / rc) + 1.0) * (rq.double() < rc)
    coef = (torch.exp(-zq * zq) @ th.t() @ mix) * envq / s ** 3
    u_hand = coef[:, None] * torch.linalg.cross(q.double() - x.double(), g.double().expand_as(q), dim=-1)
    u_exact = winckelmans_velocity(q.double(), x.double(), g.double(), sg.double())
    inside = rq < rc
    k = torch.linspace(0, 4, 401)
    i1 = int(torch.argmin((k - 1.0).abs()))
    res = {
        "mix_m_c": mix.tolist(), "theta": th.tolist(), "cutoff_rc": rc, "sigma": s, "rc_over_sigma": rc / s,
        "unit_check": {
            "u_code_vs_hand_formula_rel": float((u_code - u_hand).norm() / u_hand.norm()),
            "u_near_over_u_exact_y_component_inside_rc": [float(v) for v in (u_code[inside, 1] / u_exact[inside, 1]).tolist()],
            "rho_of_queries": rho_q[inside].tolist(),
        },
        "profile_rel_L2_on_0_4": {"mix_vs_a_star": float((learned - exact).norm() / exact.norm()),
                                   "mix_times_env_vs_a_star": float((learned_env - exact).norm() / exact.norm())},
        "profile_rel_L2_on_0_rc_over_sigma": {
            "mix_vs_a_star": float((learned - exact)[rho <= rc / s].norm() / exact[rho <= rc / s].norm()),
            "mix_times_env_vs_a_star": float((learned_env - exact)[rho <= rc / s].norm() / exact[rho <= rc / s].norm())},
        "value_at_rho0": {"mix": float(learned[0]), "a_star": float(exact[0])},
        "value_at_rho1": {"mix": float(learned[i1]), "a_star": float(exact[i1])},
        "curve": {"rho": rho.tolist(), "mix": learned.tolist(), "mix_env": learned_env.tolist(), "a_star": exact.tolist()},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("curve", "theta")}, indent=1))

    import matplotlib.pyplot as plt
    C.style()
    fig = C.figure(C.HALF, 0.75)
    ax = fig.add_subplot(111)
    r = rho.cpu().numpy()
    ax.axhline(0.0, color="#BBBBBB", lw=0.5, zorder=0)
    ax.plot(r, exact.cpu().numpy(), color=C.REF_COLOR, lw=C.LW_REF, label=r"$a^*(\rho)$ (exact)")
    ax.plot(r, learned.cpu().numpy(), color=C.MODEL_COLOR, lw=C.LW_DATA, label=r"$\Sigma_c\, m_c a_c(\rho)$")
    ax.plot(r, learned_env.cpu().numpy(), color=C.MODEL_COLOR, lw=C.LW_DATA, ls="--",
            label=r"$\times$ cut-off envelope")
    ax.axvline(rc / s, color="k", ls=":", lw=0.6)
    ax.set_xlim(0, 4)
    ax.set_xlabel(r"$\rho = r/\sigma_p$")
    ax.set_ylabel("radial profile")
    ax.legend(frameon=False, loc="lower right")
    C.save(fig, args.fig_dir, "fig_profile")
    plt.close(fig)


if __name__ == "__main__":
    main()
