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

def sig(v, n=2):
    """n significant figures, positional notation (no exponent); '--' for missing values."""
    if v is None or not np.isfinite(v):
        return "--"
    v = float(v)
    if v == 0:
        return "0"
    d = int(math.floor(math.log10(abs(v))))
    r = round(v, n - 1 - d)
    if r != 0 and int(math.floor(math.log10(abs(r)))) > d:        # rounding moved to the next decade (9.96 -> 10)
        d += 1
    return f"{r:.{max(n - 1 - d, 0)}f}"


def column(values):
    """Format one table column with two significant figures, three if two would print equal values for
    different rows."""
    two = [sig(v, 2) for v in values]
    fin = [(t, v) for t, v in zip(two, values) if v is not None and np.isfinite(v)]
    clash = any(t1 == t2 and v1 != v2 for i, (t1, v1) in enumerate(fin) for (t2, v2) in fin[i + 1:])
    return [sig(v, 3) for v in values] if clash else two


def f2(v, nd=2):
    return sig(v, 2)


def vpt_str(s, eps=0.1):
    v = s[f"vpt{eps}"]
    return (r"$\geq$" if s[f"vpt{eps}_never"] else "") + sig(v, 2)


def summaries(ev):
    return {cid: C.rollout_summary(c) for cid, c in ev.items() if cid != "_meta"}


TF_Q = ("u", "w", "up", "Jp", "rate")
WORST_GROUPS = ("test_in", "test_oor")     # 'worst test case' rows: max over S1, S2 and over O1-O4 (min for VPT)


def _table_head(caption, label, colspec, header_lines, size=(r"\small",)):
    return [r"\begin{table}[pos=t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}", *size,
            rf"\begin{{tabular}}{{{colspec}}}", r"\toprule"] + header_lines + [r"\midrule"]


def _grouped_body(ids_by_group, cols, ncol):
    """Descriptive table body: split heading row, case rows, italic group-mean row.  cols: list of
    (values_by_case dict, is_mean_able).  Column formatting is per column over all rows."""
    out = []
    for g, ids in ids_by_group:
        out.append(rf"\multicolumn{{{ncol}}}{{l}}{{\textbf{{{C.SPLIT_NAMES[g]}}}}}\\")
        for cid in ids:
            out.append((g, cid))
        out.append((g, "_mean"))
    return out


def tf_table(ev):
    groups = [(g, [c for c in C.ORDER if C.group_of(c) == g and c in ev]) for g in C.SPLIT_ORDER]
    groups = [(g, ids) for g, ids in groups if ids]
    vals = {c: C.tf_means(ev[c]) for _, ids in groups for c in ids}
    means = {g: {q: float(np.nanmean([vals[c][q] for c in ids])) for q in TF_Q} for g, ids in groups}
    worst = {g: {q: float(np.nanmax([vals[c][q] for c in ids])) for q in TF_Q} for g, ids in groups}
    tail = lambda g: ["_mean", "_worst"] if g in WORST_GROUPS else ["_mean"]  # noqa: E731
    rows = [(g, c) for g, ids in groups for c in ids + tail(g)]
    cols = []
    for q in TF_Q:
        cols.append(column([means[g][q] if c == "_mean" else worst[g][q] if c == "_worst" else vals[c][q]
                            for g, c in rows]))
    lines = _table_head(r"Teacher-forced relative $L^2$ errors per case (mean over the evaluated frames); group means "
                        r"in italics; \textit{worst}: maximum over the cases of the group (test groups). Configurations as "
                        r"in Table~\ref{tab:split}.", "tab:tf_all", "lcccccccc",
                        [r" & & & & \multicolumn{2}{c}{Grid} & \multicolumn{3}{c}{Particles}\\",
                         r"\cmidrule(lr){5-6}\cmidrule(lr){7-9}",
                         r"Configuration & $d/R_0$ & $\Gamma_2/\Gamma_1$ & $N$ & $\mathcal{E}(\mathbf{u})$ & $\mathcal{E}(\boldsymbol{\omega})$ & $\mathcal{E}(\mathbf{u})$ & "
                         r"$\mathcal{E}(\nabla\mathbf{u})$ & $\mathcal{E}(\mathbf{s})$\\"])
    i = 0
    for gi, (g, ids) in enumerate(groups):
        if gi:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{9}}{{l}}{{{C.SPLIT_NAMES[g]}}}\\")
        for c in ids + tail(g):
            cells = [col[i] for col in cols]
            if c in ("_mean", "_worst"):
                lines.append(rf"\multicolumn{{4}}{{l}}{{\textit{{{c[1:]}}}}} & " + " & ".join(rf"\textit{{{x}}}" for x in cells) + r"\\")
            else:
                lines.append(" & ".join(C.config_cells(c)) + " & " + " & ".join(cells) + r"\\")
            i += 1
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n", means


def _at_step(ro, key, step):
    steps = ro["steps"]
    if step > steps[-1]:
        return float("nan")
    return float(C.arr(ro[key])[steps.index(step)])


def rollout_values(ev, cid):
    s = C.rollout_summary(ev[cid])
    ro = ev[cid]["rollout"]
    leap = cid in C.LEAPFROG
    return s, {"D30": _at_step(ro, "set_distance_over_R", 30), "D90": _at_step(ro, "set_distance_over_R", 90),
               "D120": _at_step(ro, "set_distance_over_R", 120), "er10": s["e_ring10"], "vpt1": s["vpt0.1"],
               "vpt25": s["vpt0.25"], "dt1": s["dt1"] if leap else float("nan"), "imp10": s["impulse10"],
               "pass": (s["n_matched"], s["n_true"]) if leap and s["n_true"] else None}


ROLL_Q = ("D30", "D90", "D120", "er10", "vpt1", "vpt25", "dt1", "imp10")
VPT_Q = {"vpt1": "vpt0.1_never", "vpt25": "vpt0.25_never"}      # censored at the window end -> written with >=


def rollout_table(ev, S):
    groups = [(g, [c for c in C.ORDER if C.group_of(c) == g and c in S]) for g in C.SPLIT_ORDER]
    groups = [(g, ids) for g, ids in groups if ids]
    V = {c: rollout_values(ev, c) for _, ids in groups for c in ids}
    means = {g: {q: float(np.nanmean([V[c][1][q] for c in ids])) for q in ROLL_Q} for g, ids in groups}

    def worst_of(ids, q):
        v = [V[c][1][q] for c in ids if np.isfinite(V[c][1][q])]
        return float("nan") if not v else (min(v) if q in ("vpt1", "vpt25") else max(v))
    worst = {g: {q: worst_of(ids, q) for q in ROLL_Q} for g, ids in groups}
    # VPT not reached within the window: counted at the window end; the group mean carries >= if any case is
    # censored, the worst (smallest) value if that case is censored
    ge_mean = {g: {q: any(V[c][0][k] for c in ids) for q, k in VPT_Q.items()} for g, ids in groups}
    ge_worst = {g: {q: any(V[c][0][k] and V[c][1][q] == worst[g][q] for c in ids) for q, k in VPT_Q.items()}
                for g, ids in groups}
    tail = lambda g: ["_mean", "_worst"] if g in WORST_GROUPS else ["_mean"]  # noqa: E731
    rows = [(g, c) for g, ids in groups for c in ids + tail(g)]
    cols = {q: column([means[g][q] if c == "_mean" else worst[g][q] if c == "_worst" else V[c][1][q]
                       for g, c in rows]) for q in ROLL_Q}
    lines = _table_head(
        r"Rollout metrics per case over the first 120 saved intervals ($t^*\le15.5$; the isolated ring, the ring with "
        r"$R=1.5R_0$ and the perturbed ring are saved more often, so their 120 intervals end at $t^*=7.8$, 11.7 and "
        r"3.9). $D$: set distance$/R_0$ after 30, 90 and 120 "
        r"saved intervals; $e_{\mathrm{ring}}$: ring-level error$/R_0$ at $t^*=10$; VPT$_\epsilon$: first $t^*$ with "
        r"$e_{\mathrm{ring}}>\epsilon$ ($\geq$: not exceeded within the window, counted at its end in the group "
        r"means); pass: predicted/true pass-through events within the window; "
        r"$|\Delta t_1|$: timing error of the first event ($t^*$); $\mathbf{I}$: centred-impulse drift at $t^*=10$; "
        r"div.: the rollout met a divergence criterion before that point; --: not applicable. Group means in italics "
        r"(over the cases with a value); \textit{worst}: worst case of the group per column (largest error, smallest "
        r"VPT; div. if any case of the group diverged by then).", "tab:rollout_all", "lcccccccccccc",
        [r"Configuration & $d/R_0$ & $\Gamma_2/\Gamma_1$ & $N$ & $D_{30}$ & $D_{90}$ & $D_{120}$ & $e_{\mathrm{ring}}(10)$ & VPT$_{0.1}$ & VPT$_{0.25}$ & pass & "
         r"$|\Delta t_1|$ & $\mathbf{I}(10)$\\"],
        # 13 columns with the configuration: footnotesize and narrower gaps to fit the 6.48 in text width
        size=(r"\footnotesize", r"\setlength{\tabcolsep}{2.6pt}"))
    i = 0
    for gi, (g, ids) in enumerate(groups):
        if gi:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{13}}{{l}}{{{C.SPLIT_NAMES[g]}}}\\")
        for c in ids + tail(g):
            cell = {q: cols[q][i] for q in ROLL_Q}
            if c in ("_mean", "_worst"):
                for q in VPT_Q:
                    if (ge_mean if c == "_mean" else ge_worst)[g][q] and cell[q] != "--":
                        cell[q] = r"$\geq$" + cell[q]
            if c == "_worst":
                for q, st in (("D30", 30), ("D90", 90), ("D120", 120)):
                    if any(ev[k]["rollout"].get("diverged_at_step") is not None
                           and st >= ev[k]["rollout"]["diverged_at_step"] for k in ids):
                        cell[q] = "div."
                lines.append(r"\multicolumn{4}{l}{\textit{worst}} & " + " & ".join(rf"\textit{{{cell[q]}}}" for q in ROLL_Q[:6])
                             + " & & " + " & ".join(rf"\textit{{{cell[q]}}}" for q in ROLL_Q[6:]) + r"\\")
            elif c != "_mean":
                s, v = V[c]
                dstep = ro_div = ev[c]["rollout"].get("diverged_at_step")
                for q, st in (("D30", 30), ("D90", 90), ("D120", 120)):
                    if ro_div is not None and st >= ro_div:
                        cell[q] = "div."
                for eps, q in ((0.1, "vpt1"), (0.25, "vpt25")):
                    if s[f"vpt{eps}_never"]:
                        cell[q] = r"$\geq$" + cell[q]
                pas = f"{v['pass'][0]}/{v['pass'][1]}" if v["pass"] else "--"
                lines.append(" & ".join(C.config_cells(c)) + " & " + " & ".join(cell[q] for q in ROLL_Q[:6]) + f" & {pas} & "
                             + " & ".join(cell[q] for q in ROLL_Q[6:]) + r"\\")
            else:
                lines.append(r"\multicolumn{4}{l}{\textit{mean}} & " + " & ".join(rf"\textit{{{cell[q]}}}" for q in ROLL_Q[:6])
                             + " & & " + " & ".join(rf"\textit{{{cell[q]}}}" for q in ROLL_Q[6:]) + r"\\")
            i += 1
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def ablation_stats(ev, ids=C.ABLATION_CASES):
    """Means over V1-V4, S1, S2 (rollout means over the non-diverged rollouts; VPT censored at the window end)."""
    present = [c for c in ids if c in ev]
    if not present:
        return None
    T = {c: C.tf_means(ev[c]) for c in present}
    R = {c: rollout_values(ev, c) for c in present}
    ok = [c for c in present if not R[c][0]["diverged"]]
    mean = lambda vals: float(np.nanmean(vals)) if len(vals) and np.isfinite(vals).any() else float("nan")  # noqa: E731
    return {"n": len(present), "div": len(present) - len(ok),
            "u": mean([T[c]["u"] for c in present]), "w": mean([T[c]["w"] for c in present]),
            "Jp": mean([T[c]["Jp"] for c in present]),
            "D90": mean([R[c][1]["D90"] for c in ok]), "er10": mean([R[c][1]["er10"] for c in ok]),
            "vpt": mean([R[c][1]["vpt1"] for c in ok]), "vpt_ge": any(R[c][0]["vpt0.1_never"] for c in ok),
            "impulse10": [R[c][0]["impulse10_origin"] for c in present],
            "e_x10": mean([R[c][0]["e_x10"] for c in ok]), "e_x_end": [R[c][0]["e_x_end"] for c in present]}


ABL_Q = (("u", "low"), ("w", "low"), ("Jp", "low"), ("div", "low"), ("D90", "low"), ("er10", "low"), ("vpt", "high"))


def ablation_table(ev_all, exact, rows, seeds):
    """rows: list of (name, eval or None, bold_group) or ('---', None, None) for a rule.  bold_group=True marks
    rows trained with the same pipeline as MT-GINO (the best value per column among them is bold)."""
    full = ablation_stats(ev_all)
    R = [(r"\texttt{MT-GINO}", full, True, "model")]
    if seeds:
        st = [full] + [ablation_stats(e) for e in seeds]
        st = [x for x in st if x]
        R.append((rf"\texttt{{MT-GINO}}, {len(st)} seeds (mean $\pm$ s.d.)", st, False, "seeds"))
    R.append(("---", None, None, None))
    S = {c: C.rollout_summary(ev_all[c]) for c in C.ABLATION_CASES if c in ev_all}
    pers = {"n": len(S), "div": 0, "u": float("nan"), "w": float("nan"), "Jp": float("nan"),
            "D90": float(np.nanmean([_at_step(ev_all[c]["rollout"], "persistence_set_distance_over_R", 90) for c in S])),
            "er10": float(np.nanmean([s["e_ring_persist10"] for s in S.values()])),
            "vpt": float(np.mean([s["vpt0.1_persist"] for s in S.values()])),
            "vpt_ge": any(s["vpt0.1_persist_never"] for s in S.values())}
    R.append(("Persistence", pers, False, "pers"))
    R.append(("Exact operator, same integrator", ablation_stats(exact) if exact else None, False, "exact"))
    for name, ev, grp in rows:
        if name == "---":
            R.append(("---", None, None, None))
        elif name.startswith("~"):          # inference-time variant: same trained operator as MT-GINO
            R.append((name[1:], ablation_stats(ev) if ev else None, grp, "infer"))
        elif name.startswith("^"):          # grid-only model: teacher-forced grid errors only (no particle outputs)
            a = ablation_stats(ev) if ev else None
            if a:
                a = dict(a, Jp=float("nan"), D90=float("nan"), er10=float("nan"), vpt=float("nan"), vpt_ge=False)
            R.append((name[1:], a, grp, "grid"))
        elif name.startswith("*"):          # particle-only model: its grid head is untrained (grid columns --)
            R.append((name[1:], ablation_stats(ev) if ev else None, grp, "particle"))
        else:
            R.append((name, ablation_stats(ev) if ev else None, grp, None))
    # per-column formatting over the plain rows, bold among same-pipeline rows
    plain = [(i, r) for i, r in enumerate(R) if r[0] != "---" and r[3] != "seeds" and r[1] is not None]
    cells = {i: {} for i, _ in plain}
    for q, sense in ABL_Q:
        if q == "div":
            for i, r in plain:
                cells[i][q] = "--" if r[3] in ("pers", "grid") else f"{r[1]['div']}/{r[1]['n']}"
            continue
        vals = [r[1][q] for _, r in plain]
        txt = column(vals)
        if q == "vpt":                      # t* with one decimal (a censored 15.5 must not print as 16)
            txt = ["--" if v is None or not np.isfinite(v) else f"{v:.1f}" for v in vals]
        operator_q = q in ("u", "w", "Jp")
        grp = [(i, r[1][q]) for (i, r) in plain
               if r[2] and np.isfinite(r[1][q]) and not (operator_q and r[3] == "infer")
               and not (r[3] == "particle" and q in ("u", "w"))]
        best = (min if sense == "low" else max)(v for _, v in grp) if grp else None
        for (i, r), t in zip(plain, txt):
            if r[3] == "exact" and operator_q:
                t = "0"
            if r[3] == "infer" and operator_q:
                cells[i][q] = "--"
                continue
            if q == "vpt" and r[1].get("vpt_ge") and t != "--":
                t = r"$\geq$" + t
            if (r[3] == "grid" and q not in ("u", "w")) or (r[3] == "particle" and q in ("u", "w")):
                cells[i][q] = "--"
                continue
            if r[1]["div"] == r[1]["n"] and q in ("D90", "er10", "vpt") and r[3] != "pers":
                t = "div."
            if best is not None and r[2] and np.isfinite(r[1][q]) and abs(r[1][q] - best) <= 1e-9 * max(1.0, abs(best)):
                t = rf"\textbf{{{t}}}"
            cells[i][q] = t
    lines = _table_head(
        r"Ablations and baselines, means over the four validation pairs and the two in-regime test pairs. Operator "
        r"block: teacher-forced errors. Dynamics block (rollouts over the first 120 saved intervals, $t^*\le15.5$): "
        r"divergences out of six, then means over the rollouts that did not diverge ($D_{90}$: set distance$/R_0$ "
        r"after 90 intervals; $e_{\mathrm{ring}}(10)$; VPT$_{0.1}$, counted as 15.5 and marked $\geq$ if a rollout "
        r"does not exceed the threshold within the window). "
        r"Bold: best value per column among the rows trained with the same pipeline as \texttt{MT-GINO}. Inference-time "
        r"variants use the \texttt{MT-GINO} operator unchanged (operator block --). The grid-only operator (stages 1--2 "
        r"with the particle and dynamics losses off) has no particle outputs or dynamics (its grid columns only); the "
        r"particle-only model (stages 1--3 with the grid losses off) has an untrained grid head (grid columns --). "
        r"Both single-task models were trained against the exact grid vorticity, the other rows against the FLOWVPM one.",
        "tab:ablation", "lccccccc",
        [r" & \multicolumn{3}{c}{Operator (teacher-forced)} & \multicolumn{4}{c}{Dynamics (rollout)}\\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-8}",
         r"Variant & $\mathcal{E}(\mathbf{u})$ & $\mathcal{E}(\boldsymbol{\omega})$ & $\mathcal{E}(\nabla\mathbf{u})$ & "
         r"div. & $D_{90}$ & $e_{\mathrm{ring}}(10)$ & VPT$_{0.1}$\\"])
    for i, r in enumerate(R):
        name, a, grp, kind = r
        if name == "---":
            lines.append(r"\midrule")
        elif kind == "seeds":
            st = a
            def ms(k):
                v = np.array([x[k] for x in st], dtype=float)
                return f"{sig(np.nanmean(v))} $\\pm$ {sig(np.nanstd(v), 1)}"
            ge = r"$\geq$" if any(x.get("vpt_ge") for x in st) else ""
            lines.append(f"{name} & {ms('u')} & {ms('w')} & {ms('Jp')} & {sum(x['div'] for x in st)}/"
                         f"{sum(x['n'] for x in st)} & {ms('D90')} & {ms('er10')} & {ge}{ms('vpt')}" + r"\\")
        elif a is None:
            lines.append(f"{name} & " + " & ".join(["[X]"] * 7) + r"\\")
        else:
            lines.append(f"{name} & " + " & ".join(cells[i][q] for q, _ in ABL_Q) + r"\\")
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
    for name, e, _ in rows_ev:
        if e is not None and "impulse" in name.lower():
            a = ablation_stats(e)
            L.append(f"- {name.lstrip('+ ')} (origin-based impulse; diverged {a['div']}/{a['n']}): VPT_0.1 {full['vpt']:.1f} -> {a['vpt']:.1f}; impulse drift at t*=10 "
                     f"{rng(full['impulse10'], 3)} -> {rng(a['impulse10'], 3)}; e_x(10) {full['e_x10']:.2f} -> {a['e_x10']:.2f}")
    if args.windows and Path(args.windows).is_file():
        W = [w for w in json.loads(Path(args.windows).read_text())["windows"] if C.keep_window(w)]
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
    mc = getattr(args, "model_choice", None)
    if mc and all((Path(mc) / k / "metrics.json").is_file() for k in ("s2ck", "ft", "seed1", "seed2")):
        E = {k: C.load_eval(Path(mc) / k) for k in ("s2ck", "ft", "seed1", "seed2")}
        L += ["", "## Stage 3 trade-off: teacher-forced grid error, S2CK (stages 1-2) vs FT (the paper model)", "",
              "Same code, settings and GPU for all four evaluations (scripts/paper_ft/run_paper_ft.sh, stage M0); "
              "seed spread = max - min over S2CK and the two extra seeds of stages 1-2.", ""]
        for lab, ids in (("in-regime cases V1-V4, S1, S2", list(C.ABLATION_CASES)),
                         ("training cases T1-T8", [c[0] for c in C.CASES if c[2] == "train"])):
            for q, qn in (("u", "E(u)"), ("w", "E(omega)")):
                v = {k: float(np.nanmean([C.tf_means(E[k][c])[q] for c in ids if c in E[k]])) for k in E}
                sd = [v[k] for k in ("s2ck", "seed1", "seed2")]
                L.append(f"- {qn}, {lab}: S2CK {v['s2ck']:.4f}, FT {v['ft']:.4f} (FT - S2CK = {v['ft'] - v['s2ck']:+.4f}, "
                         f"{100 * (v['ft'] / v['s2ck'] - 1):+.1f}%); seed spread {max(sd) - min(sd):.4f} "
                         f"(seeds {min(sd):.4f}-{max(sd):.4f})")
    if getattr(args, "figure_numbers", None) and Path(args.figure_numbers).is_file():
        FN = json.loads(Path(args.figure_numbers).read_text())
        L += ["", "## Figure-derived numbers (figures.py)", ""]
        w = FN.get("fig_windows", {}).get("fit")
        if w:
            L.append(f"- fig_windows: fit e(n) = a (exp(lambda n) - 1) to the MT-GINO median e_ring: lambda = "
                     f"{w['lambda']:.4f} per saved interval (a = {w['a']:.3g}), fit range n = {w['n_min']:.0f}-"
                     f"{w['n_max']:.0f} ({w['n_points']} points), rms log10 residual {w['rms_log10_residual']:.3f}")
        cst = FN.get("fig_cost")
        if cst:
            L.append(f"- fig_cost: crossover with direct summation at N = {cst.get('crossover_with_direct_N')}; "
                     f"GPU {cst.get('gpu')}; CPU {cst.get('cpu')}, {cst.get('threads')} threads; frame = {cst.get('frame_definition')}")
        rg = FN.get("fig_rings")
        if rg:
            L.append(f"- fig_rings: exact operator max deviation from the reference {rg['exact_operator_max_deviation_R0']:.3f} R0 "
                     f"-> {'shown' if rg['exact_operator_shown'] else 'not shown (indistinguishable at line width)'}")
        for k in ("fig_fields", "fig_parity", "fig_out_of_regime", "figA_training"):
            if k in FN:
                L.append(f"- {k}: {json.dumps(FN[k])}")
    if getattr(args, "wall_times", None) and Path(args.wall_times).is_file():
        L += ["", "## Wall times (run_paper_ft.sh)", ""] + [f"- {l.strip()}" for l in
                                                           Path(args.wall_times).read_text().splitlines() if l.strip()]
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
                    help="ablation row (in order); the word midrule inserts a rule; a missing DIR prints [X]; a leading "
                         "'!' marks a row trained with a different pipeline (never bold), a leading '~' an inference-time "
                         "variant of MT-GINO (same operator; operator block --)")
    ap.add_argument("--model-choice", default=None,
                    help="model_choice dir with s2ck/ft/seed1/seed2 evaluations (grid trade-off for numbers.md)")
    ap.add_argument("--figure-numbers", default=None, help="<figures>/figure_numbers.json written by figures.py")
    ap.add_argument("--wall-times", default=None, help="wall_times.log of run_paper_ft.sh (stage-3 training times)")
    ap.add_argument("--seeds", nargs="*", default=[], help="evaluation dirs of the extra seeds of the full model")
    ap.add_argument("--windows", default=None)
    ap.add_argument("--timing", default=None)
    ap.add_argument("--fmm", default=None, help="FLOWVPM FMM timing (scripts/paper/timing_fmm.jl)")
    ap.add_argument("--superres", default=None)
    ap.add_argument("--core-rotation", default=None, help="R8 core rotation per saved interval (core_rotation.py)")
    ap.add_argument("--history", default=None)
    ap.add_argument("--history-s12", default=None, help="stages 1-2 history.json (wall time, item 8d)")
    ap.add_argument("--analysis", default=None, help="analysis dir (items 1-8): tab_defects.tex + numbers.md section")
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
            rows.append(("---", None, None))
        else:
            grp = not name.startswith("!")
            name = name.lstrip("!")          # '~' is kept for ablation_table
            if not load(d):
                print(f"[tables] WARNING: no metrics.json in {d!r} for row {name!r} -> [X]")
            rows.append((name, load(d), grp))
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
    text = numbers(ev, S, tf_group_means, args, full, rows, exact_sub)
    if args.analysis and Path(args.analysis).is_dir():
        import analysis_numbers as AN
        tex = AN.defects_table(args.analysis)
        if tex:
            (out / "tab_defects.tex").write_text(tex)
        text += "\n".join(AN.analysis_lines(args.analysis, args.wall_times,
                                             {"stages 1-2 training (vortex_gino_full)": args.history_s12,
                                              "stage 3 training (FT, vortex_gino_finetune)": args.history})) + "\n"
    if args.analysis:
        import analysis_numbers as AN
        text += "\n".join(AN.text_lines(Path(args.analysis).parent, args.eval_all)) + "\n"
    (out / "numbers.md").write_text(text)
    print(f"[tables] wrote {out}/tab_tf_all.tex, tab_rollout_all.tex, tab_ablation.tex, tab_defects.tex, numbers.md")


if __name__ == "__main__":
    main()
