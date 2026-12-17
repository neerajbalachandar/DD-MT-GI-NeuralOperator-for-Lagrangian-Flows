"""Brief 0.1: S2CK vs FT, with the spread of the three S2CK seeds as the noise level -> model_choice.md.

    python scripts/paper_ft/model_choice.py --dir .experiments/paper_ft/model_choice --out .experiments/paper_ft/model_choice.md

Expects <dir>/{s2ck,ft,seed1,seed2}/metrics.json (evaluate_vortex.py, --splits train val test, identical
settings) and <dir>/step_timing.json.  Metrics are means over the six in-regime cases V1-V4, S1, S2 unless
stated.  Decision rule: adopt FT unless a metric is worse than S2CK by more than the seed spread (max - min over
S2CK, seed1, seed2).  "Worse" is taken in the metric's own direction (lower is better for errors and drifts,
higher for VPT and matched events, closer to 1 for the core ratio, i.e. |log core ratio| lower is better).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import common as C

IN = C.ABLATION_CASES                              # V1-V4, S1, S2
TRAIN = [c[0] for c in C.CASES if c[2] == "train"]


def at_step(ro, key, step):
    steps = ro["steps"]
    if step > steps[-1]:
        return float("nan")
    v = C.arr(ro[key])[steps.index(step)]
    return float(np.nanmean(v)) if np.ndim(v) else float(v)


def metrics(ev, timing):
    S = {c: C.rollout_summary(ev[c]) for c in IN}
    T = {c: C.tf_means(ev[c]) for c in IN}
    m = {}
    names = {"u": "TF grid u", "w": "TF grid omega", "up": "TF particle u", "Jp": "TF particle grad u",
             "rate": "TF rate s"}
    for k, lab in names.items():
        m[lab] = (float(np.nanmean([T[c][k] for c in IN])), "low")
        m[lab + " (training-case mean)"] = (float(np.nanmean([C.tf_means(ev[c])[k] for c in TRAIN if c in ev])), "low")
    m["divergences (of 6)"] = (float(sum(S[c]["diverged"] for c in IN)), "low")
    for st in (30, 90, 180):
        m[f"D at step {st}"] = (float(np.nanmean([at_step(ev[c]["rollout"], "set_distance_over_R", st) for c in IN])), "low")
    m["e_ring at t*=10"] = (float(np.nanmean([S[c]["e_ring10"] for c in IN])), "low")
    m["VPT_0.1"] = (float(np.mean([S[c]["vpt0.1"] for c in IN])), "high")
    m["VPT_0.25"] = (float(np.mean([S[c]["vpt0.25"] for c in IN])), "high")
    m["pass-throughs matched"] = (float(sum(S[c]["n_matched"] for c in IN)), "high")
    m["pass-throughs true"] = (float(sum(S[c]["n_true"] for c in IN)), "info")
    dt1 = [S[c]["dt1"] for c in IN]
    m["first-event timing error, mean (t*)"] = (float(np.nanmean(dt1)), "low")
    m["first-event timing error, max (t*)"] = (float(np.nanmax(dt1)), "low")
    for st in (90, 180):
        cr = [at_step(ev[c]["rollout"], "core_ratio", st) for c in IN]
        m[f"core ratio at step {st}"] = (float(np.nanmean(cr)), "info")
        m[f"|log core ratio| at step {st}"] = (float(np.nanmean(np.abs(np.log(cr)))), "low")
    nc = []
    for c in IN:
        ro = ev[c]["rollout"]
        t = C.tstar(ro["time"])
        nc.append(C.value_at(t, np.abs(C.arr(ro["net_circulation_pred"]) - C.arr(ro["net_circulation_true"])), 10.0))
    m["net circulation drift at t*=10"] = (float(np.nanmean(nc)), "low")
    m["centred impulse drift at t*=10"] = (float(np.nanmean([S[c]["impulse10"] for c in IN])), "low")
    if timing is not None:
        m["wall time per saved interval, N=2880 (ms)"] = (1e3 * timing, "low")
    return m, S


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    d = Path(args.dir)
    tim = {}
    if (d / "step_timing.json").is_file():
        TJ = json.loads((d / "step_timing.json").read_text())
        tim = {r["model"]: r["median_s"] for r in TJ["rows"]}
        gpu = TJ["meta"]["gpu"]
    else:
        gpu = "n/a"
    ev = {k: C.load_eval(d / k) for k in ("s2ck", "ft", "seed1", "seed2")}
    M = {k: metrics(ev[k], tim.get(k))[0] for k in ev}
    S_ft = metrics(ev["ft"], None)[1]
    S_s2 = metrics(ev["s2ck"], None)[1]
    L = ["# Model choice: stage-2 checkpoint (S2CK) vs fine-tuned checkpoint (FT)", "",
         f"- S2CK: `{ev['s2ck']['_meta']['checkpoint']}` (conservation {ev['s2ck']['_meta']['conservation']})",
         f"- FT: `{ev['ft']['_meta']['checkpoint']}` (conservation {ev['ft']['_meta']['conservation']})",
         "- both evaluated with `scripts/evaluate_vortex.py --splits train val test` (R1 settings), same code, same GPU",
         "- means over the six in-regime cases V1-V4, S1, S2 unless stated; noise level = seed spread "
         "(max - min over S2CK, seed1, seed2; same architecture and stages 1-2, different seeds)",
         f"- wall time: `scripts/paper_ft/step_timing.py`, one `model.step` at S2 frame 0 (N = 2880), {gpu}", "",
         "| metric | S2CK | FT | FT - S2CK | seed spread | FT worse than S2CK by more than the spread? |",
         "|---|---|---|---|---|---|"]
    flags = []
    for key, (v_s2, sense) in M["s2ck"].items():
        v_ft = M["ft"][key][0]
        seeds = [M[k][key][0] for k in ("s2ck", "seed1", "seed2") if M[k].get(key) is not None and np.isfinite(M[k][key][0])]
        spread = (max(seeds) - min(seeds)) if len(seeds) >= 2 and key in M["seed1"] and "wall time" not in key else float("nan")
        diff = v_ft - v_s2
        worse = {"low": diff, "high": -diff}.get(sense)
        if worse is None:
            verdict = "(info)"
        elif not np.isfinite(spread):
            verdict = "n/a (no seed spread)"
            if worse > 0:
                verdict += f"; worse by {worse:.3g}"
        elif worse > spread:
            verdict = "**YES**"
            flags.append((key, v_s2, v_ft, worse, spread))
        else:
            verdict = "no"
        fmtv = lambda x: "--" if x is None or not np.isfinite(x) else f"{x:.4g}"
        L.append(f"| {key} | {fmtv(v_s2)} | {fmtv(v_ft)} | {fmtv(diff)} | {fmtv(spread)} | {verdict} |")
    L += ["", "## Per-case values behind the flagged metrics (and the rollout headline numbers)", "",
          "| case | S2CK diverged | FT diverged | S2CK e_ring(10) | FT e_ring(10) | S2CK VPT_0.1 | FT VPT_0.1 | "
          "S2CK matched/true | FT matched/true |", "|---|---|---|---|---|---|---|---|---|"]
    for c in IN:
        a, b = S_s2[c], S_ft[c]
        L.append(f"| {c} | {a['diverged']} | {b['diverged']} | {a['e_ring10']:.4f} | {b['e_ring10']:.4f} | "
                 f"{a['vpt0.1']:.2f} | {b['vpt0.1']:.2f} | {a['n_matched']}/{a['n_true']} | {b['n_matched']}/{b['n_true']} |")
    gate = ["TF particle u", "TF particle grad u", "TF rate s", "divergences (of 6)", "VPT_0.1", "VPT_0.25",
            "e_ring at t*=10", "pass-throughs matched", "first-event timing error, mean (t*)",
            "first-event timing error, max (t*)", "D at step 30", "D at step 90"]
    L += ["", "## Switching gate (author's rule, 2026-12-14): particle errors and rollout metrics", "",
          "FT is adopted unless it is worse than S2CK by more than the seed spread on one of these rows.", "",
          "| metric | S2CK | FT | FT - S2CK | seed spread | worse beyond spread? |", "|---|---|---|---|---|---|"]
    gate_fail = []
    for key in gate:
        v_s2, sense = M["s2ck"][key]
        v_ft = M["ft"][key][0]
        seeds = [M[k][key][0] for k in ("s2ck", "seed1", "seed2")]
        spread = max(seeds) - min(seeds)
        worse = (v_ft - v_s2) if sense == "low" else (v_s2 - v_ft)
        bad = worse > spread
        if bad:
            gate_fail.append(key)
        L.append(f"| {key} | {v_s2:.4g} | {v_ft:.4g} | {v_ft - v_s2:.4g} | {spread:.4g} | {'**YES**' if bad else 'no'} |")
    L += ["", f"Gate: {'FAILED on ' + ', '.join(gate_fail) if gate_fail else 'passed (no row worse beyond the seed spread)'}."]
    L += ["", "## Per-case teacher-forced grid errors (all 19 cases; seed range = min-max over S2CK, seed1, seed2)", "",
          "| case | E(u) S2CK | E(u) FT | FT - S2CK | seed range | E(w) S2CK | E(w) FT | FT - S2CK | seed range |",
          "|---|---|---|---|---|---|---|---|---|"]
    for c in C.ORDER:
        if not all(c in ev[k] for k in ev):
            continue
        r = {k: C.tf_means(ev[k][c]) for k in ev}
        cells = []
        for q in ("u", "w"):
            sd = [r[k][q] for k in ("s2ck", "seed1", "seed2")]
            cells += [f"{r['s2ck'][q]:.4f}", f"{r['ft'][q]:.4f}", f"{r['ft'][q] - r['s2ck'][q]:+.4f}",
                      f"{min(sd):.4f}-{max(sd):.4f}"]
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    L += ["", "## Decision", ""]
    if flags:
        L.append("**Do not switch silently: FT is worse than S2CK by more than the seed spread on:**")
        for key, a, b, w, s in flags:
            L.append(f"- {key}: S2CK {a:.4g}, FT {b:.4g} (worse by {w:.3g}; seed spread {s:.3g})")
    else:
        L.append("Adopt FT: no metric is worse than S2CK by more than the seed spread.")
    Path(args.out).write_text("\n".join(L) + "\n")
    print("\n".join(L[-(len(flags) + 2):]))
    print(f"[model-choice] wrote {args.out}")


if __name__ == "__main__":
    main()
