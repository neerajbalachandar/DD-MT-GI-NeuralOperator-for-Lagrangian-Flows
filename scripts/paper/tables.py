"""LaTeX tables tab:tf_all, tab:rollout_all, tab:ablation and the numbers for every [X] in the text.

    python scripts/paper/tables.py --eval-all $EV/all --exact $EV/exact_sub2 \
        --exact-substeps 4=$EV/exact_sub4 8=$EV/exact_sub8 \
        --row "No learned residual=$EV/no_residual" ... --seeds $EV/seed1 $EV/seed2 \
        --windows $PAPER/measurements/windows.json --timing $PAPER/measurements/timing.json \
        --superres $PAPER/measurements/latents/superres.json --history $RUN/history.json --out $PAPER/tables

Writes <out>/tab_tf_all.tex, tab_rollout_all.tex, tab_ablation.tex (drop-in table bodies with the labels
of the revision instructions) and <out>/numbers.md (every quantity quoted in the text, with its source).

Conventions: t* = t Gamma_1/R0^2 (Gamma_1 = 10, R0 = 1); e_x = mean particle error / R0; e_ring = ring
(z, R) error / R0; VPT_eps = first t* with e_ring > eps ("$\\geq$" = never exceeded); impulse drift =
|I_pred - I_true| / sum_k |I_k(0)| with I = 1/2 sum_p x_p x Gamma_p about the origin (the paper's definition;
numbers.md also lists the value about the circulation centroid, which does not depend on the origin).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import numpy as np  # noqa: E402

LEGACY_ROW = r"Legacy multi-task GINO & 0.6--0.9 & all & -- & -- & --\\"


def f2(v, nd=2):
    return C.fmt(v, nd)


def vpt_str(s, eps=0.1):
    v = s[f"vpt{eps}"]
    return (r"$\geq$" if s[f"vpt{eps}_never"] else "") + f"{v:.1f}"


def summaries(ev):
    return {cid: C.rollout_summary(c) for cid, c in ev.items() if cid != "_meta"}


def tf_table(ev):
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Teacher-forced relative $L^2$ errors for every case (mean over frames). Case labels as in "
             r"Table~\ref{tab:split}.}", r"\label{tab:tf_all}", r"\small", r"\begin{tabular}{llccccc}", r"\toprule",
             r"Split & Case & grid $\mathbf{u}$ & grid $\boldsymbol{\omega}$ & particle $\mathbf{u}$ & particle "
             r"$\nabla\mathbf{u}$ & $\dot{\boldsymbol\Gamma}/\|\boldsymbol\Gamma\|$\\", r"\midrule"]
    groups = ["train", "val", "test_in", "test_oor", "grid64"]
    means = {}
    for gi, g in enumerate(groups):
        ids = [c for c in C.ORDER if C.group_of(c) == g and c in ev]
        if not ids:
            continue
        rows = []
        for k, cid in enumerate(ids):
            m = C.tf_means(ev[cid])
            lab = cid + (r" ($N=5760$)" if cid == "V4" else "")
            head = (rf"\multirow{{{len(ids)}}}{{*}}{{{C.GROUP_TABLE[g]}}}" if len(ids) > 1 else C.GROUP_TABLE[g]) if k == 0 else ""
            rows.append(f"{head} & {lab} & " + " & ".join(f2(m[q], 3) for q in ("u", "w", "up", "Jp", "rate")) + r"\\")
        lines += rows + [r"\midrule"]
        means[g] = {q: float(np.nanmean([C.tf_means(ev[c])[q] for c in ids])) for q in ("u", "w", "up", "Jp", "rate")}
    if "val" in means and "test_in" in means:
        lines.append(r"\multicolumn{2}{l}{Mean validation / in-regime test} & " + " & ".join(
            f"{f2(means['val'][q], 3)} / {f2(means['test_in'][q], 3)}" for q in ("u", "w", "up", "Jp", "rate")) + r"\\")
    if lines[-1] == r"\midrule":
        lines.pop()
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n", means


def rollout_table(ev, S):
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Rollout metrics for every case (180 intervals from $t=0$). $e_x$: particle error$/R_0$ at "
             r"$t^\ast=5$, $10$ and the end; $e_{\text{ring}}$: ring-level error$/R_0$; pass: predicted/true "
             r"pass-through events; $|\Delta t_1|$: error of the first pass-through time ($t^\ast$ units); "
             r"$\Sigma|\Gamma|$: total-circulation drift at the end; $\mathbf{I}$: impulse drift at $t^\ast=10$; "
             r"pers.: persistence error at the end. --: not applicable or beyond the trajectory.}",
             r"\label{tab:rollout_all}", r"\scriptsize", r"\begin{tabular}{llcccccccccc}", r"\toprule",
             r"Split & Case & $e_x(5)$ & $e_x(10)$ & $e_x(\text{end})$ & $e_{\text{ring}}(10)$ & VPT$_{0.1}$ & pass & "
             r"$|\Delta t_1|$ & $\Sigma|\Gamma|$ & $\mathbf{I}$ & pers.\\", r"\midrule"]
    short = {"train": "Train", "val": "Val.", "test_in": "Test", "test_oor": "OOR", "grid64": "$64^3$"}
    for g in ["train", "val", "test_in", "test_oor", "grid64"]:
        ids = [c for c in C.ORDER if C.group_of(c) == g and c in S]
        for k, cid in enumerate(ids):
            s = S[cid]
            head = (rf"\multirow{{{len(ids)}}}{{*}}{{{short[g]}}}" if len(ids) > 1 else short[g]) if k == 0 else ""
            leap = cid in C.LEAPFROG
            pas = f"{s['n_matched']}/{s['n_true']}" if leap and s["n_true"] else "--"
            dt1 = f2(s["dt1"]) if leap else "--"
            lab = cid + (r"$^\dagger$" if s["diverged"] else "")
            lines.append(f"{head} & {lab} & {f2(s['e_x5'])} & {f2(s['e_x10'])} & {f2(s['e_x_end'])} & "
                         f"{f2(s['e_ring10'], 3)} & {vpt_str(s)} & {pas} & {dt1} & {f2(s['sum_gamma_end'], 3)} & "
                         f"{f2(s['impulse10_origin'], 3)} & {f2(s['pers_end'])}" + r"\\")
        if ids:
            lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}",
              r"% $^\dagger$: rollout met a divergence criterion (later values NaN)."]
    return "\n".join(lines) + "\n"


def ablation_stats(ev, ids=C.ABLATION_CASES):
    S = {c: C.rollout_summary(ev[c]) for c in ids if c in ev}
    if not S:
        return None
    tfu = [C.tf_means(ev[c])["u"] for c in S]
    never = any(s["vpt0.1_never"] for s in S.values())
    return {"n": len(S), "grid_u": float(np.nanmean(tfu)) if np.isfinite(tfu).any() else float("nan"),
            "div": sum(s["diverged"] for s in S.values()),
            "e_x10": float(np.nanmean([s["e_x10"] for s in S.values()])),
            "e_ring10": float(np.nanmean([s["e_ring10"] for s in S.values()])),
            "vpt": float(np.mean([s["vpt0.1"] for s in S.values()])), "vpt_ge": never,
            "impulse10": [s["impulse10_origin"] for s in S.values()],
            "e_x_end": [s["e_x_end"] for s in S.values()]}


def ablation_row(name, a, exact=False):
    if a is None:
        return f"{name} & [X] & [X] & [X] & [X] & [X]" + r"\\"
    gu = "0" if exact else f2(a["grid_u"], 3)
    vpt = (r"$\geq$" if a["vpt_ge"] else "") + f"{a['vpt']:.1f}"
    return f"{name} & {gu} & {a['div']}/{a['n']} & {f2(a['e_x10'])} & {f2(a['e_ring10'], 3)} & {vpt}" + r"\\"


def ablation_table(ev_all, exact, rows, seeds):
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Baselines and ablations, mean over the validation and in-regime test cases (V1--V4, S1, S2; "
             r"teacher-forced grid velocity error; rollout metrics as in Table~\ref{tab:rollout_all}; VPT averaged "
             r"with the end time for rollouts that never exceed the threshold, marked $\geq$).}",
             r"\label{tab:ablation}", r"\small", r"\begin{tabular}{lccccc}", r"\toprule",
             r"Variant & grid $\mathbf{u}$ & diverged & $e_x(10)$ & $e_{\text{ring}}(10)$ & VPT$_{0.1}$\\", r"\midrule"]
    full = ablation_stats(ev_all)
    lines.append(ablation_row(r"\texttt{MT-GINO} (full)", full))
    if seeds:
        st = [full] + [ablation_stats(e) for e in seeds]       # seed 0 (the reported model) + extra seeds
        st = [s for s in st if s]
        if st:
            def ms(k, nd):
                v = np.array([s[k] for s in st], dtype=float)
                return f"{np.nanmean(v):.{nd}f} $\\pm$ {np.nanstd(v):.{nd}f}"
            lines.append(rf"\texttt{{MT-GINO}}, {len(st)} seeds (mean $\pm$ s.d.) & {ms('grid_u', 3)} & "
                         f"{sum(s['div'] for s in st)}/{sum(s['n'] for s in st)} & {ms('e_x10', 2)} & "
                         f"{ms('e_ring10', 3)} & {ms('vpt', 1)}" + r"\\")
    lines.append(r"\midrule")
    # persistence from the full evaluation (particles frozen)
    S = {c: C.rollout_summary(ev_all[c]) for c in C.ABLATION_CASES if c in ev_all}
    if S:
        pv = np.mean([s["vpt0.1_persist"] for s in S.values()])
        lines.append(rf"Persistence & -- & -- & {f2(np.nanmean([s['e_persist10'] for s in S.values()]))} & "
                     rf"{f2(np.nanmean([s['e_ring_persist10'] for s in S.values()]), 3)} & {pv:.1f}" + r"\\")
    lines.append(ablation_row("Exact operator, same integrator", ablation_stats(exact) if exact else None, exact=True))
    lines.append(LEGACY_ROW)
    for name, ev in rows:
        if name == "---":
            lines.append(r"\midrule")
            continue
        lines.append(ablation_row(name, ablation_stats(ev) if ev else None))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n", full


def rng(vals, nd=2):
    v = [x for x in vals if x is not None and math.isfinite(x)]
    return f"{min(v):.{nd}f}--{max(v):.{nd}f}" if v else "n/a"


def numbers(ev, S, tf_means_by_group, args, full, rows_ev, exact_sub):
    L = ["# Numbers for the [X] placeholders and the quoted values", "",
         f"Source evaluation: `{args.eval_all}` (checkpoint `{ev['_meta'].get('checkpoint')}`, epoch "
         f"{ev['_meta'].get('epoch')}).", ""]
    tm = tf_means_by_group
    L += ["## E39 Results (teacher-forced)", ""]
    for g in ("train", "val", "test_in", "test_oor", "grid64"):
        if g in tm:
            L.append(f"- {C.GROUP_LABELS[g]}: grid u {tm[g]['u']:.3f}, grid w {tm[g]['w']:.3f}, particle u "
                     f"{tm[g]['up']:.3f}, particle grad u {tm[g]['Jp']:.3f}, rate {tm[g]['rate']:.3f}")
    core = [C.tf_means(ev[c]) for c in C.ABLATION_CASES if c in ev]
    if core:
        L.append(f"- velocity error share, val + in-regime test: 5% strongest-vorticity nodes "
                 f"{np.nanmean([m['u_core'] for m in core]):.3f}, far field {np.nanmean([m['u_far'] for m in core]):.3f}")
    amp = [(c, float(np.nanmean(C.arr(ev[c]['teacher_forced']['u_amp']))), float(np.nanmin(C.arr(ev[c]['teacher_forced']['u_corr']))))
           for c in ("S1", "S2") if c in ev]
    for c, a, r in amp:
        L.append(f"- {c}: projection ratio (u_amp) {a:.3f}, min correlation {r:.4f}")
    L += ["", "## E39 Results (rollouts; validation + in-regime test = V1-V4, S1, S2)", ""]
    vt = [c for c in C.ABLATION_CASES if c in S]
    if vt:
        L.append(f"- e_x at t*=5: {rng([S[c]['e_x5'] for c in vt])}; at the end: {rng([S[c]['e_x_end'] for c in vt])}; "
                 f"persistence at the end: {rng([S[c]['pers_end'] for c in vt])}")
        L.append(f"- e_ring at t*=10: {rng([S[c]['e_ring10'] for c in vt], 3)}; VPT_0.1: "
                 f"{rng([S[c]['vpt0.1'] for c in vt], 1)}; VPT_0.25: {rng([S[c]['vpt0.25'] for c in vt], 1)}")
        L.append(f"- sum|Gamma| drift at t*=10: "
                 f"{rng([C.value_at(S[c]['t'], C.arr(ev[c]['rollout']['sum_abs_gamma_drift']), 10.0) for c in vt], 3)}; "
                 f"at the end: {rng([S[c]['sum_gamma_end'] for c in vt], 3)}")
        L.append(f"- impulse drift at t*=10 (centred): {rng([S[c]['impulse10'] for c in vt], 3)}; origin-based: "
                 f"{rng([S[c]['impulse10_origin'] for c in vt], 3)}; truth changes by "
                 f"{rng([C.value_at(S[c]['t'], C.arr(ev[c]['rollout']['true_impulse_drift']), 10.0) for c in vt], 4)}")
        nt = sum(S[c]["n_true"] for c in vt)
        nm = sum(S[c]["n_matched"] for c in vt)
        first = [abs(S[c]["matches"][0][2] - S[c]["matches"][0][1]) / S[c]["matches"][0][1]
                 for c in vt if S[c]["matches"] and S[c]["matches"][0][2] is not None]
        L.append(f"- pass-through events predicted: {nm} of {nt}; first event relative time error mean "
                 f"{100 * np.mean(first):.1f}%, max {100 * np.max(first):.1f}%" if first else
                 f"- pass-through events predicted: {nm} of {nt}")
        L.append(f"- diverged: {sum(S[c]['diverged'] for c in vt)}/{len(vt)}")
    if "V3" in ev and "V4" in ev:
        z3, z4 = C.arr(ev["V3"]["rollout"]["ring_z_pred"]), C.arr(ev["V4"]["rollout"]["ring_z_pred"])
        r3, r4 = C.arr(ev["V3"]["rollout"]["ring_R_pred"]), C.arr(ev["V4"]["rollout"]["ring_R_pred"])
        t = S["V3"]["t"]
        i10 = int(np.searchsorted(t, 10.0))
        L += ["", "## E42 Super-resolution", "",
              f"- V3 vs V4 predicted ring states: max |dz| {np.nanmax(np.abs(z3 - z4)[:i10 + 1]):.3f} R0 and max |dR| "
              f"{np.nanmax(np.abs(r3 - r4)[:i10 + 1]):.3f} R0 up to t*=10; over the whole rollout "
              f"{np.nanmax(np.abs(z3 - z4)):.3f} / {np.nanmax(np.abs(r3 - r4)):.3f} R0"]
    if args.superres and Path(args.superres).is_file():
        rows = json.loads(Path(args.superres).read_text())["rows"]
        for k in ("exact_field", "decoded_field", "latent", "encoder_grid"):
            v = [r[k] for r in rows]
            L.append(f"- V3 vs V4 relative difference, {k}: median {100 * np.median(v):.2f}%, max {100 * np.max(v):.2f}%")
    if "T6" in ev and "G1" in ev:
        L.append(f"- T6 (32^3) vs G1 (64^3) grid u: {C.tf_means(ev['T6'])['u']:.3f} vs {C.tf_means(ev['G1'])['u']:.3f}; "
                 f"grid w {C.tf_means(ev['T6'])['w']:.3f} vs {C.tf_means(ev['G1'])['w']:.3f}")
    L += ["", "## E44a Error amplification", ""]
    if exact_sub:
        for n, e in sorted(exact_sub.items()):
            ids = [c for c in C.ABLATION_CASES if c in e]
            Se = {c: C.rollout_summary(e[c]) for c in ids}
            L.append(f"- exact operator, {n} RK4 substeps: e_x at the end {rng([Se[c]['e_x_end'] for c in ids], 3)} "
                     f"(mean {np.mean([Se[c]['e_x_end'] for c in ids]):.3f}); e_ring(10) "
                     f"{rng([Se[c]['e_ring10'] for c in ids], 3)}; max e_ring over the trajectory "
                     f"{max(float(np.nanmax(Se[c]['e_ring'])) for c in ids):.3f}")
    for name, e in rows_ev:
        if e is not None and "impulse" in name.lower():
            a = ablation_stats(e)
            L.append(f"- {name.lstrip('+ ')} (origin-based impulse; diverged {a['div']}/{a['n']}): VPT_0.1 {full['vpt']:.1f} -> {a['vpt']:.1f}; impulse drift at t*=10 "
                     f"{rng(full['impulse10'], 3)} -> {rng(a['impulse10'], 3)}; e_x(10) {full['e_x10']:.2f} -> {a['e_x10']:.2f}")
    if args.windows and Path(args.windows).is_file():
        W = json.loads(Path(args.windows).read_text())["windows"]
        for op in ("model", "exact"):
            ws = [w for w in W if w["operator"] == op]
            if ws:
                L.append(f"- windows ({op}, n={len(ws)}): median e_x after 60 intervals "
                         f"{np.nanmedian([w['e_x'][-1] for w in ws]):.3f}, median e_ring {np.nanmedian([w['e_ring'][-1] for w in ws]):.3f}")
    if args.timing and Path(args.timing).is_file():
        T = json.loads(Path(args.timing).read_text())
        F = json.loads(Path(args.fmm).read_text()) if args.fmm and Path(args.fmm).is_file() else None
        rows_p = T["particles"] + (F["particles"] if F else [])
        rows_f = T["field"] + (F["field"] if F else [])
        def at(rows, series, key, val):
            for r in rows:
                if r["series"] == series and r[key] == val and r.get("median_s") is not None:
                    return r["median_s"]
            return None
        def ms(v):
            return "--" if v is None else (f"{1e3 * v:.1f} ms" if v < 1 else f"{v:.2f} s")
        L += ["", "## E41 Time complexity / E38 hyper-parameters", "",
              f"- GPU (MT-GINO, direct summation): {T['meta']['gpu']}; parameters: {T['meta']['n_parameters']:,}"]
        if F:
            L.append(f"- CPU (FLOWVPM FMM): {F['meta']['cpu']}, {F['meta']['threads']} Julia threads; {F['meta']['fmm']}")
        rows_fr = T.get("frame", []) + ((F.get("frame") or []) if F else [])
        rows_fg = T.get("frame_grid", []) + ((F.get("frame_grid") or []) if F else [])
        if rows_fr:
            fm = T["meta"]["frame"]
            L += ["", f"### Per saved frame (headline): evolve the particles over dt = {fm['dt']:g} AND reconstruct "
                  f"(u, grad u) on a {fm['frame_grid']}^3 grid",
                  f"- MT-GINO: model.step ({fm['model_substeps']} RK4 substeps, relaxation, residual) + grid decode; "
                  f"direct and FMM: FLOWVPM scheme, {fm['direct_solver_steps']} RK3 steps with relaxation = "
                  f"{fm['direct_evaluations_per_frame'] - 1} evaluations at the particles + 1 at the grid"]
            fser = [("model_overlap_preserving", "MT-GINO, overlap"), ("model_fixed_sigma", "MT-GINO, fixed"),
                    ("direct", "direct (GPU)")]
            if F and F.get("frame"):
                fser += [("fmm_overlap_preserving", "FMM, overlap"), ("fmm_fixed_sigma", "FMM, fixed")]
            L += ["", "| N | " + " | ".join(n for _, n in fser) + " |", "|---" * (len(fser) + 1) + "|"]
            for N in sorted({r["N"] for r in rows_fr}):
                L.append(f"| {N} | " + " | ".join(ms(at(rows_fr, k, "N", N)) for k, _ in fser) + " |")
            gser = [("model", "MT-GINO"), ("direct", "direct (GPU)")] + \
                ([("fmm", "FMM")] if F and F.get("frame_grid") else [])
            L += ["", "| frame, grid (N=5760) | " + " | ".join(n for _, n in gser) + " |",
                  "|---" * (len(gser) + 1) + "|"]
            for n in sorted({r["n"] for r in rows_fg}):
                L.append(f"| {n}^3 | " + " | ".join(ms(at(rows_fg, k, "n", n)) for k, _ in gser) + " |")
            L += ["", "### Breakdown: one (u, grad u) evaluation at the particles, and field reconstruction alone"]
        series = [("model_overlap_preserving", "MT-GINO, overlap"), ("model_fixed_sigma", "MT-GINO, fixed"),
                  ("direct", "direct (GPU)")]
        if F:
            series += [("fmm_overlap_preserving", "FMM, overlap"), ("fmm_fixed_sigma", "FMM, fixed")]
        Ns = sorted({r["N"] for r in rows_p})
        L += ["", "| N | " + " | ".join(n for _, n in series) + " |", "|---" * (len(series) + 1) + "|"]
        for N in Ns:
            L.append(f"| {N} | " + " | ".join(ms(at(rows_p, k, "N", N)) for k, _ in series) + " |")
        fs = [("model", "MT-GINO"), ("direct", "direct (GPU)")] + ([("fmm", "FMM")] if F else [])
        L += ["", "| field grid (N=5760) | " + " | ".join(n for _, n in fs) + " |", "|---" * (len(fs) + 1) + "|"]
        for n in sorted({r["n"] for r in rows_f}):
            L.append(f"| {n}^3 | " + " | ".join(ms(at(rows_f, k, "n", n)) for k, _ in fs) + " |")
        if F and F.get("accuracy"):
            L += ["", "- FMM accuracy vs FLOWVPM direct summation (relative L2, u / grad u): " + "; ".join(
                f"{a['series'].replace('fmm_', '')} N={a['N']}: {a['rel_l2_u']:.1e} / {a['rel_l2_J']:.1e}"
                for a in F["accuracy"])]
    if args.core_rotation and Path(args.core_rotation).is_file():
        R = json.loads(Path(args.core_rotation).read_text())
        S = R["summary"]
        L += ["", "## Core rotation per saved interval (R8; justifies 2 RK4 substeps)", "",
              f"- definition: {R['meta']['definition']}; {R['meta']['pooled_cases']}, every {R['meta']['stride']}th frame, "
              f"rho < {R['meta']['core_radius_cut']}",
              f"- |Gamma|-weighted core mean theta: median {S['core_mean_theta']['p50']:.2f} rad, "
              f"p10-p90 {S['core_mean_theta']['p10']:.2f}-{S['core_mean_theta']['p90']:.2f}",
              f"- all core particles: p10/p50/p90/p99 = " + "/".join(f"{v:.2f}" for v in S["theta_all_core"].values()),
              "", "| rho | n | theta p10 | p50 | p90 |", "|---|---|---|---|---|"]
        for b in S["by_rho"]:
            L.append(f"| [{b['rho_min']:.3f}, {b['rho_max']:.3f}) | {b['n']} | {b['p10']:.2f} | {b['p50']:.2f} | {b['p90']:.2f} |")
        L += ["", "| case | dt | theta p50 | p90 | swept p50 |", "|---|---|---|---|---|"]
        for c in R["cases"]:
            L.append(f"| {c['case']} | {c['dt_saved']:.4f} | {c['theta']['p50']:.2f} | {c['theta']['p90']:.2f} | "
                     f"{c['theta_swept']['p50']:.2f} |")
        L += ["", "| theta | Euler | RK4, 1 step | RK4, 2 substeps |", "|---|---|---|---|"]
        for a in R["amplitude_factor"]:
            L.append(f"| {a['theta']:.2f} | {a['euler']:.3f} | {a['rk4_1step']:.3f} | {a['rk4_2substeps']:.4f} |")
    if args.history and Path(args.history).is_file():
        H = json.loads(Path(args.history).read_text())
        L.append(f"- training wall time: {sum(h.get('time_s', 0) for h in H) / 3600:.1f} h over {len(H)} epochs "
                 f"(epoch time incl. validation)")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-all", required=True, help="R1 evaluation directory (all 19 cases)")
    ap.add_argument("--exact", default=None, help="R2 exact-operator evaluation (model's substeps)")
    ap.add_argument("--exact-substeps", nargs="*", default=[], metavar="N=DIR",
                    help="exact-operator evaluations with other substep counts (for numbers.md)")
    ap.add_argument("--row", action="append", default=[], metavar="NAME=DIR",
                    help="ablation row (in order); the word midrule inserts a rule; a missing DIR prints [X]")
    ap.add_argument("--seeds", nargs="*", default=[], help="evaluation dirs of the extra seeds of the full model")
    ap.add_argument("--windows", default=None)
    ap.add_argument("--timing", default=None)
    ap.add_argument("--fmm", default=None, help="FLOWVPM FMM timing (scripts/paper/timing_fmm.jl)")
    ap.add_argument("--superres", default=None)
    ap.add_argument("--core-rotation", default=None, help="R8 core rotation per saved interval (core_rotation.py)")
    ap.add_argument("--history", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    load = lambda d: C.load_eval(d) if d and (Path(d) / "metrics.json").is_file() else None  # noqa: E731
    ev = load(args.eval_all)
    S = summaries(ev)
    tf_tex, tf_group_means = tf_table(ev)
    (out / "tab_tf_all.tex").write_text(tf_tex)
    (out / "tab_rollout_all.tex").write_text(rollout_table(ev, S))
    rows = []
    for r in args.row:
        name, _, d = r.partition("=")
        if r.strip() == "midrule":
            rows.append(("---", None))
        else:
            if not load(d):
                print(f"[tables] WARNING: no metrics.json in {d!r} for row {name!r} -> [X]")
            rows.append((name, load(d)))
    exact = load(args.exact)
    ab_tex, full = ablation_table(ev, exact, rows, [load(d) for d in args.seeds if load(d)])
    (out / "tab_ablation.tex").write_text(ab_tex)
    exact_sub = {}
    if exact:
        exact_sub[int(exact["_meta"].get("substeps") or 2)] = exact
    for item in args.exact_substeps:
        n, _, d = item.partition("=")
        if load(d):
            exact_sub[int(n)] = load(d)
    (out / "numbers.md").write_text(numbers(ev, S, tf_group_means, args, full, rows, exact_sub))
    print(f"[tables] wrote {out}/tab_tf_all.tex, tab_rollout_all.tex, tab_ablation.tex, numbers.md")


if __name__ == "__main__":
    main()
