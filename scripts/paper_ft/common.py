"""Shared definitions for the JCP paper (one model: the fine-tuned checkpoint), scripts/paper_ft/*.

Copy of scripts/paper/common.py with the figure style of PAPER_FIGURES_BRIEF.md section 1: figures drawn at
their printed size (cas-sc text width), Latin Modern Sans text with Computer Modern mathematics, 8/7 pt,
fixed colours for the whole paper, no grid, vector PDF + 200 dpi PNG.

Case IDs (Table tab:split), split colours, the figure style of the revision instructions, the paper's
time unit t* = t Gamma_1 / R0^2 (Gamma_1 = 10, R0 = 1) and the ring-level rollout metrics
(e_ring, pass-through events, valid prediction time) computed from evaluate_vortex.py's metrics.json.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GAMMA1, R0_NOMINAL = 10.0, 1.0
TSTAR = GAMMA1 / R0_NOMINAL ** 2          # t* = TSTAR * t

# (ID, case-name suffix, group, d/R0, Gamma2/Gamma1, N, grid, short description)
CASES = [
    ("T1", "leapfrog_N160_d0p750_g0p500", "train", 0.75, 0.50, 1440, 32, "leapfrog"),
    ("T2", "leapfrog_N160_d1p000_g0p750", "train", 1.00, 0.75, 1440, 32, "leapfrog"),
    ("T3", "leapfrog_N160_d2p000_g1p000", "train", 2.00, 1.00, 1440, 32, "leapfrog"),
    ("T4", "leapfrog_N320_d0p750_g0p750", "train", 0.75, 0.75, 2880, 32, "leapfrog"),
    ("T5", "leapfrog_N320_d1p000_g0p500", "train", 1.00, 0.50, 2880, 32, "leapfrog"),
    ("T6", "leapfrog_N320_d1p000_g1p000", "train", 1.00, 1.00, 2880, 32, "leapfrog"),
    ("T7", "leapfrog_N320_d1p250_g0p750", "train", 1.25, 0.75, 2880, 32, "leapfrog"),
    ("T8", "isolated_N320_g20p000_sigma0p080", "train", None, None, 2880, 32, "isolated ring"),
    ("V1", "leapfrog_N160_d0p750_g0p750", "val", 0.75, 0.75, 1440, 32, "leapfrog"),
    ("V2", "leapfrog_N160_d2p000_g0p500", "val", 2.00, 0.50, 1440, 32, "leapfrog"),
    ("V3", "leapfrog_N320_d0p750_g1p000", "val", 0.75, 1.00, 2880, 32, "leapfrog"),
    ("V4", "leapfrog_N640_d0p750_g1p000", "val", 0.75, 1.00, 5760, 32, "leapfrog"),
    ("S1", "leapfrog_N160_d1p500_g1p000", "test_in", 1.50, 1.00, 1440, 32, "leapfrog"),
    ("S2", "leapfrog_N320_d1p250_g1p000", "test_in", 1.25, 1.00, 2880, 32, "leapfrog"),
    ("O1", "test_outside_regime__leapfrog_N320_d2p500_g0p250", "test_oor", 2.50, 0.25, 2880, 32, "wide weak pair"),
    ("O2", "test_outside_regime__free_pair_N320_sep5p000_gm1p000", "test_oor", None, -1.0, 2880, 32,
     "counter-rotating side-by-side pair"),
    ("O3", "test_outside_regime__toroidal_R1p500_g20p000_dx0p500", "test_oor", None, None, 5140, 32, "toroidal ring"),
    ("O4", "test_temporal_sr__perturbed_N320_amp0p100_mode3", "test_oor", None, None, 2880, 32,
     "perturbed ring, dt/4"),
    ("G1", "test_spatial_sr__leapfrog_spatial_N320_d1p000_g1p000", "grid64", 1.00, 1.00, 2880, 64, "T6 IC, 64^3 grid"),
]
ORDER = [c[0] for c in CASES]
BY_ID = {c[0]: c for c in CASES}
NAME_TO_ID = {c[1]: c[0] for c in CASES}
LEAPFROG = [c[0] for c in CASES if c[3] is not None and c[0] != "O2"]      # coaxial pairs with pass-throughs

GROUP_COLORS = {"train": "#52514e", "val": "#2a78d6", "test_in": "#eb6834", "test_oor": "#1baf7a",
                "grid64": "#8a8984"}
GROUP_LABELS = {"train": "training", "val": "validation", "test_in": "test (in regime)",
                "test_oor": "test (out of regime)", "grid64": r"test ($64^3$ grid)"}
GROUP_TABLE = {"train": "Train", "val": "Validation", "test_in": "Test, in regime",
               "test_oor": "Test, out of regime", "grid64": r"Test, $64^3$ grid"}
# Fixed colours for the whole paper (brief section 1).  Splits are NOT colour-coded.
REF_COLOR = "#000000"          # reference solution (FLOWVPM)
MODEL_COLOR = "#0072B2"        # MT-GINO
EXACT_COLOR = "#6A3D9A"        # exact operator inside the same integrator (dashed)
PERSIST_COLOR = "#9A9A9A"      # persistence baseline (dotted)
RING_COLORS = ("#0072B2", "#D55E00")
STAGE12_COLOR = "#9A9A9A"      # fig_stage3 only: stages 1-2 (S2CK)
PROJ_COLOR = "#56B4E9"         # fig_stage3 only: stages 1-2 + net-circulation projection
SPLIT_ORDER = ["train", "val", "test_in", "test_oor", "grid64"]
SPLIT_NAMES = {"train": "Training", "val": "Validation", "test_in": "Test in regime",
               "test_oor": "Test out of regime", "grid64": "Finer grid"}

# The six cases of the ablation means (validation + in-regime test).
ABLATION_CASES = ("V1", "V2", "V3", "V4", "S1", "S2")

# Replot round 2: the paper no longer shows the counter-rotating side-by-side pair (O2).  It is dropped from every
# evaluation loaded here (tables, means, figures) and from the windowed rollouts.  PAPER_INCLUDE_O2=1 restores it.
import os as _os0
EXCLUDED = () if _os0.environ.get("PAPER_INCLUDE_O2") == "1" else ("O2",)

# Configuration names and parameters as in Table 1 of the paper (tables without case IDs).
CONFIG_NAME = {"T8": r"isolated ring, $\Gamma = 20$", "O3": r"ring, $R = 1.5R_0$, $\Gamma = 20$",
               "O4": "ring, mode-3 perturbation"}


def config_cells(cid):
    """[configuration, d/R0, Gamma2/Gamma1, N] of a case for the tables (pairs: 'pair')."""
    _, _, _, d, r, n, _, _ = BY_ID[cid]
    name = CONFIG_NAME.get(cid, "pair")
    return [name, "--" if d is None else f"{d:g}", "--" if (d is None or r is None) else f"{r:g}", f"{n}"]


def keep_window(w):
    return w.get("case_id") not in EXCLUDED


def case_id(name: str) -> str | None:
    if name in NAME_TO_ID:
        return NAME_TO_ID[name]
    for c in CASES:
        if name.endswith(c[1]):
            return c[0]
    return None


def group_of(cid: str) -> str:
    return BY_ID[cid][2]


def case_title(cid: str) -> str:
    _, _, g, d, r, n, grid, desc = BY_ID[cid]
    if d is not None and cid != "O2":
        return rf"{cid}: $d/R_0$={d:g}, $\Gamma_2/\Gamma_1$={r:g}, $N$={n}"
    return f"{cid}: {desc}, $N$={n}"


# ------------------------------------------------------------------ io
# Replot round 3: the paper reports rollouts over the first 120 saved intervals (t* <= 15.5 for the pairs).  Every
# rollout read through load_eval is cut there (nothing re-run); PAPER_ROLLOUT_STEPS=all restores the full rollouts.
_rs = _os0.environ.get("PAPER_ROLLOUT_STEPS", "120")
ROLLOUT_STEPS = None if _rs in ("", "all", "0") else int(_rs)


def truncate_rollout(ro, n):
    """The rollout record cut after saved interval n (per-step lists, field samples, divergence)."""
    steps = ro["steps"]
    L = len(steps)
    m = sum(1 for s in steps if s <= n)
    if m == L:
        return ro
    out = dict(ro)
    for k, v in ro.items():
        if isinstance(v, list) and len(v) == L:
            out[k] = v[:m]
    fs = ro.get("field_steps")
    if fs:
        idx = [i for i, s in enumerate(fs) if s <= n]
        for k in ("field_steps", "field_u_rel_l2", "field_w_rel_l2"):
            if k in ro and len(ro[k]) == len(fs):
                out[k] = [ro[k][i] for i in idx]
    if ro.get("diverged_at_step") is not None and ro["diverged_at_step"] > n:
        out["diverged_at_step"], out["diverged_reason"] = None, None
    out["steps_completed"] = min(int(ro.get("steps_completed", n)), n)
    out["horizon_steps"] = n
    return out


def load_eval(eval_dir, horizon="default") -> dict:
    """{case ID: case result} from <eval_dir>/metrics.json (plus '_meta'); rollouts cut at ROLLOUT_STEPS
    (horizon=None: the full saved rollouts)."""
    n = ROLLOUT_STEPS if horizon == "default" else horizon
    d = json.loads((Path(eval_dir) / "metrics.json").read_text())
    out = {"_meta": dict(d["meta"], rollout_horizon_steps=n)}
    for c in d["cases"]:
        cid = case_id(c["case"])
        if cid is not None and cid not in EXCLUDED:
            if n is not None and isinstance(c.get("rollout"), dict) and "steps" in c["rollout"]:
                c = dict(c, rollout=truncate_rollout(c["rollout"], n))
            out[cid] = c
    return out


def arr(v) -> np.ndarray:
    """metrics.json list (None = NaN) -> float array."""
    return np.array([[np.nan if y is None else y for y in x] if isinstance(x, list) else
                     (np.nan if x is None else x) for x in v], dtype=float)


def tstar(time) -> np.ndarray:
    t = np.asarray(time, dtype=float)
    return TSTAR * (t - t[0])


# ------------------------------------------------------------------ metrics
def e_x(ro) -> np.ndarray:
    return arr(ro["position_error_over_R"])


def e_persist(ro) -> np.ndarray:
    return arr(ro["persistence_error_over_R"])


def e_ring(ro, persistence: bool = False) -> np.ndarray:
    """Ring-level error <sqrt((z_hat-z)^2 + (R_hat-R)^2)>_k / R0 per step."""
    zt, rt = arr(ro["ring_z_true"]), arr(ro["ring_R_true"])
    if persistence:
        zp, rp = np.broadcast_to(zt[:1], zt.shape), np.broadcast_to(rt[:1], rt.shape)
    else:
        zp, rp = arr(ro["ring_z_pred"]), arr(ro["ring_R_pred"])
    return np.sqrt((zp - zt) ** 2 + (rp - rt) ** 2).mean(-1) / float(ro["R0"])


def value_at(t, y, t_query):
    """Linear interpolation of y(t) at t_query (NaN beyond the trajectory)."""
    t, y = np.asarray(t), np.asarray(y)
    if t_query > t[-1] + 1e-9:
        return float("nan")
    return float(np.interp(t_query, t, y))


def vpt(t, e, eps) -> tuple[float, bool]:
    """Valid prediction time: first t at which e > eps (linear interpolation); (t_end, True) if never."""
    e = np.where(np.isfinite(e), e, np.inf)
    above = np.nonzero(e > eps)[0]
    if len(above) == 0:
        return float(t[-1]), True
    i = above[0]
    if i == 0:
        return 0.0, False
    e0, e1 = e[i - 1], e[i]
    if not np.isfinite(e1):
        return float(t[i - 1]), False
    return float(t[i - 1] + (eps - e0) / (e1 - e0) * (t[i] - t[i - 1])), False


def crossings(t, z):
    """Pass-through times: sign changes of z_1 - z_2 (step 0 ignored), linearly interpolated."""
    z = np.asarray(z)
    if z.ndim != 2 or z.shape[1] < 2:
        return []
    dz = z[:, 0] - z[:, 1]
    out = []
    for i in range(1, len(dz) - 1):
        a, b = dz[i], dz[i + 1]
        if not (np.isfinite(a) and np.isfinite(b)):
            continue
        if a == 0.0 and i > 1:
            out.append(float(t[i]))
        elif a * b < 0:
            out.append(float(t[i] + a / (a - b) * (t[i + 1] - t[i])))
    return out


def match_events(true_ev, pred_ev):
    """Match each true event to the nearest unused predicted event within half the event spacing.

    Returns a list of (k, t_true, t_pred or None)."""
    if not true_ev:
        return []
    spacing = np.diff(true_ev).min() if len(true_ev) > 1 else (true_ev[0] if true_ev[0] > 0 else 1.0)
    used, out = set(), []
    for k, tt in enumerate(true_ev):
        best = None
        for j, tp in enumerate(pred_ev):
            if j in used or abs(tp - tt) > 0.5 * spacing:
                continue
            if best is None or abs(tp - tt) < abs(pred_ev[best] - tt):
                best = j
        if best is not None:
            used.add(best)
        out.append((k, tt, None if best is None else pred_ev[best]))
    return out


def rollout_summary(c) -> dict:
    """Paper rollout metrics of one case result (keys used by the tables and figures)."""
    ro = c["rollout"]
    t = tstar(ro["time"])
    ex, er, ep = e_x(ro), e_ring(ro), e_persist(ro)
    out = {"t": t, "e_x": ex, "e_ring": er, "e_persist": ep,
           "e_x5": value_at(t, ex, 5.0), "e_x10": value_at(t, ex, 10.0), "e_x_end": float(ex[-1]),
           "e_ring10": value_at(t, er, 10.0), "e_ring_persist10": value_at(t, e_ring(ro, True), 10.0),
           "e_persist10": value_at(t, ep, 10.0),
           "pers_end": float(ep[-1]), "t_end": float(t[-1]),
           "sum_gamma_end": float(arr(ro["sum_abs_gamma_drift"])[-1]),
           "impulse10": value_at(t, arr(ro["impulse_drift"]), 10.0),
           "impulse10_origin": value_at(t, arr(ro["impulse_drift_origin"]), 10.0),
           "diverged": ro.get("diverged_at_step") is not None}
    for eps in (0.1, 0.25):
        v, never = vpt(t, er, eps)
        out[f"vpt{eps}"], out[f"vpt{eps}_never"] = v, never
        vp_, nv = vpt(t, e_ring(ro, True), eps)
        out[f"vpt{eps}_persist"], out[f"vpt{eps}_persist_never"] = vp_, nv
    zt, zp = arr(ro["ring_z_true"]), arr(ro["ring_z_pred"])
    ev_t, ev_p = crossings(t, zt), crossings(t, zp)
    m = match_events(ev_t, ev_p)
    out.update(events_true=ev_t, events_pred=ev_p, matches=m,
               n_true=len(ev_t), n_matched=sum(1 for _, _, p in m if p is not None),
               dt1=(abs(m[0][2] - m[0][1]) if m and m[0][2] is not None else float("nan")))
    return out


def fit_growth(n, e, n_lam=4000):
    """Fit e(n) = a (exp(lambda n) - 1) to a positive error curve in log space (least squares on log e).

    For fixed lambda the optimal log a is the mean of log e - log(exp(lambda n) - 1); lambda is found on a grid
    (log-spaced, 1e-4 .. 2 per interval).  Returns a, lambda, the fit range and the rms log10 residual."""
    n, e = np.asarray(n, float), np.asarray(e, float)
    m = np.isfinite(e) & (e > 0) & (n > 0)
    n, e = n[m], e[m]
    best = None
    for lam in np.geomspace(1e-4, 2.0, n_lam):
        base = np.log(np.expm1(lam * n))
        la = float(np.mean(np.log(e) - base))
        r = np.log(e) - (la + base)
        sse = float(np.sum(r ** 2))
        if best is None or sse < best[0]:
            best = (sse, lam, la)
    sse, lam, la = best
    return {"a": float(np.exp(la)), "lambda": float(lam), "n_min": float(n.min()), "n_max": float(n.max()),
            "n_points": int(len(n)), "rms_log10_residual": float(np.sqrt(sse / len(n)) / np.log(10))}


def tf_means(c) -> dict:
    tf = c["teacher_forced"]
    keys = {"u": "u_rel_l2", "w": "w_rel_l2", "up": "particle_u_rel_l2", "Jp": "particle_J_rel_l2",
            "rate": "particle_gamma_rate_rel_l2", "u_core": "u_err_vortex_frac_of_total",
            "u_far": "u_err_far_frac_of_total"}
    return {k: float(np.nanmean(arr(tf[v]))) if np.isfinite(arr(tf[v])).any() else float("nan")
            for k, v in keys.items()}


# ------------------------------------------------------------------ style
# Printed text width of the cas-sc template (\typeout{TW=\the\textwidth} -> 468.3324pt); override with the
# environment variable PAPER_TEXTWIDTH_PT if the paper's geometry differs.
import os as _os
TEXTWIDTH_PT = float(_os.environ.get("PAPER_TEXTWIDTH_PT", "468.3324"))
FULL = TEXTWIDTH_PT / 72.27
HALF = 0.48 * FULL
SINGLE = HALF
LW_DATA, LW_REF, LW_AXES, MS = 1.0, 0.7, 0.5, 3.0


def _register_fonts():
    import logging
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    from matplotlib import font_manager
    for d in ("/usr/share/texmf/fonts/opentype/public/lm", "/usr/share/texlive/texmf-dist/fonts/opentype/public/lm"):
        for f in ("lmsans10-regular.otf", "lmsans10-bold.otf", "lmsans10-oblique.otf"):
            p = Path(d) / f
            if p.is_file():
                font_manager.fontManager.addfont(str(p))


def style():
    import matplotlib as mpl
    mpl.use("Agg")
    _register_fonts()
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Latin Modern Sans", "LM Sans 10", "DejaVu Sans"],
        "mathtext.fontset": "cm", "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "figure.titlesize": 8,
        "lines.linewidth": LW_DATA, "lines.markersize": MS, "axes.linewidth": LW_AXES,
        "xtick.major.width": LW_AXES, "ytick.major.width": LW_AXES, "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4, "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "legend.frameon": False, "legend.handlelength": 1.8, "legend.columnspacing": 1.2,
        "axes.formatter.use_mathtext": True, "axes.unicode_minus": True,
        "savefig.dpi": 600, "savefig.bbox": None, "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.constrained_layout.h_pad": 0.02, "figure.constrained_layout.w_pad": 0.02,
        "image.cmap": "cividis"})


def figure(width, height_ratio, **kw):
    """Figure at its printed size (width in inches, height = ratio * width), constrained layout."""
    import matplotlib.pyplot as plt
    return plt.figure(figsize=(width, height_ratio * width), layout="constrained", **kw)


def panel(ax, letter):
    """Bold 8 pt panel letter outside the top-left corner of the axes."""
    ax.annotate(f"({letter})", xy=(0, 1), xycoords="axes fraction", xytext=(-4, 4), textcoords="offset points",
                ha="right", va="bottom", fontsize=8, fontweight="bold", annotation_clip=False)


def log_decades(ax, axis="y"):
    """Ticks at powers of ten only (log axes)."""
    from matplotlib.ticker import LogLocator, NullFormatter
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(LogLocator(base=10, numticks=12))
    a.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=12))
    a.set_minor_formatter(NullFormatter())


def split_axis(ax, ids, label_y=1.0):
    """Cases along x grouped by split (order of tab:split), thin grey separators, group names above
    (alternately on two levels so that names wider than their group do not collide)."""
    xs = np.arange(len(ids))
    groups = [group_of(c) for c in ids]
    ax.set_xticks(xs)
    ax.set_xticklabels(ids, rotation=90)
    ax.tick_params(axis="x", length=0, pad=2)
    start, level = 0, 0
    for i in range(1, len(ids) + 1):
        if i == len(ids) or groups[i] != groups[start]:
            if i < len(ids):
                ax.axvline(i - 0.5, color="#BBBBBB", lw=0.5, zorder=0)
            ax.annotate(SPLIT_NAMES[groups[start]], (0.5 * (start + i - 1), label_y),
                        xycoords=ax.get_xaxis_transform(), xytext=(0, 2 + 9 * level), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7, annotation_clip=False)
            start, level = i, 1 - level
    ax.set_xlim(-0.6, len(ids) - 0.4)
    return xs


def save(fig, out_dir, name):
    """Vector PDF at the printed size (no tight bbox) + 200 dpi PNG for review."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:                       # no grid lines in any paper figure, whatever style is active
        ax.grid(False)
    fig.savefig(out_dir / f"{name}.pdf")
    fig.savefig(out_dir / f"{name}.png", dpi=200)
    import matplotlib.pyplot as plt
    w, h = fig.get_size_inches()
    plt.close(fig)
    print(f"[fig] {out_dir / name}.pdf  ({w:.2f} x {h:.2f} in)")


def fmt(v, nd=3, dash="--"):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return dash
    return f"{v:.{nd}f}"


# ------------------------------------------------------------------ model
def load_operator(checkpoint, device, operator: str = "model"):
    """Trained VortexGINO (EMA weights as saved) or the exact operator with its stepper settings."""
    import torch
    from gino.model.vortex_operator import VortexGINO
    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    model = VortexGINO(ck["model_config"]).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    if operator == "exact":
        from gino.model.exact_operator import ExactVortexOperator
        model = ExactVortexOperator.from_model(model).eval()
    return model, ck


def manifest_entries(data_root, ids=None):
    """[(case ID, manifest entry)] in Table tab:split order."""
    m = json.loads((Path(data_root) / "manifest.json").read_text())
    out = []
    for e in m["cases"]:
        cid = case_id(e["name"])
        if cid is not None and (ids is None or cid in ids):
            out.append((cid, e))
    out.sort(key=lambda p: ORDER.index(p[0]))
    return out
