"""tab:defects and the 'Analysis' section of numbers.md, from the JSON files in .experiments/paper_ft/analysis.

Called by tables.py (--analysis DIR).  Every number is printed with the script that made it and the file it is
read from.  Missing files are reported as missing (the section never invents a value).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SRC = {  # file -> script that writes it
    "targets.json": "scripts/paper_ft/check_targets.py",
    "vorticity_target_effect.json": "scripts/paper_ft/vorticity_target_effect.py",
    "stretching_conditioning.json": "scripts/paper_ft/stretching_conditioning.py",
    "greens_function.json": "scripts/paper_ft/greens_function.py",
    "defects.json": "scripts/paper_ft/defects.py",
    "nearfield_profile.json": "scripts/paper_ft/nearfield_profile.py",
    "latent_probes.json": "scripts/paper_ft/latent_probes.py",
    "spectral_response.json": "scripts/paper_ft/spectral_response.py",
    "fixed_box_memory.json": "scripts/paper_ft/fixed_box_memory.py",
}


def _load(adir, name):
    p = Path(adir) / name
    return json.loads(p.read_text()) if p.is_file() else None


def _src(adir, name):
    return f"[{SRC[name]} -> {Path(adir) / name}]"


def _f(v, nd=3):
    return "--" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


def _greens_split(G):
    rc = G["summary"]["rc_over_sigma"]
    near = [b for b in G["bins"] if b["rho"] < rc]
    far = [b for b in G["bins"] if b["rho"] >= rc]
    spread = lambda bs: float(np.median([b["state_spread_std_over_mean"] for b in bs  # noqa: E731
                                         if b["state_spread_std_over_mean"] is not None]))
    return rc, spread(near), spread(far)


def defects_table(adir):
    D, G, S = _load(adir, "defects.json"), _load(adir, "greens_function.json"), _load(adir, "spectral_response.json")
    if not (D or G or S):
        return None
    L = [r"\begin{table}[pos=t]", r"\centering",
         r"\caption{Structural defects of the learned operator (the exact regularised Biot--Savart operator has zero defect "
         r"in every row). Superposition, homogeneity and rotation: relative $L^2$ defects over the $32^3$ grid nodes, "
         r"median and maximum over V1--V4, S1, S2 at frames 20, 90, 160; rotations about the ring axis through the "
         r"circulation centroid, and $90^\circ$ about $x$ (ring axis across the box); the teacher-forced error on the same "
         r"nodes is given for scale. Green's function $\partial\mathbf{u}_\theta/\partial\boldsymbol{\Gamma}_p$: S1 and S2 at "
         r"frames 20, 60, 100, 140, 64 particles each, queries at $\rho=r/\sigma_p\in[0.25,30]$ along 26 directions; medians "
         r"inside and outside the near-field cut-off $\rho<r_c/\sigma=3$. Spectral response: S2 frame 60, "
         r"$\boldsymbol{\Gamma}_p(1+\epsilon\cos ky_p)$, $k\in[0.5,40]$.}",
         r"\label{tab:defects}", r"\small", r"\begin{tabular}{llcccc}", r"\toprule"]
    if D:
        s = D["summary"]
        L += [r" & & \multicolumn{2}{c}{$\mathbf{u}$} & \multicolumn{2}{c}{$\nabla\mathbf{u}$}\\",
              r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
              r"Property & Test & median & max & median & max\\", r"\midrule"]
        rows = [("Accuracy (for scale)", "teacher-forced error", "accuracy"),
                ("Superposition", "own frames", "superposition_own"),
                ("", "common frame", "superposition_common"),
                ("Homogeneity", r"$\alpha=-1$", "homogeneity_-1"),
                ("", r"$\alpha=1/2$", "homogeneity_0.5"),
                ("", r"$\alpha=2$", "homogeneity_2"),
                ("Rotation", r"$17^\circ$, ring axis", "rotation_17"),
                ("", r"$45^\circ$, ring axis", "rotation_45"),
                ("", r"$90^\circ$, ring axis", "rotation_90"),
                ("", r"$90^\circ$ about $x$", "rotation_90x")]
        for a, b, k in rows:
            u, g = s[f"{k}_u"], s[f"{k}_grad"]
            L.append(f"{a} & {b} & {_f(u['median'])} & {_f(u['max'])} & {_f(g['median'])} & {_f(g['max'])}" + r"\\")
    if G:
        rc, sp_near, sp_far = _greens_split(G)
        g = G["summary"]
        L += [r"\midrule", r" & & \multicolumn{2}{c}{$\rho<r_c/\sigma$} & \multicolumn{2}{c}{$\rho\geq r_c/\sigma$}\\",
              r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}"]
        L.append(r"Green's function & skew defect $\|\mathrm{sym}\,G\|/\|G\|$ & \multicolumn{2}{c}{"
                 + _f(g["skew_defect_median"]["rho<rc/sigma"]) + r"} & \multicolumn{2}{c}{"
                 + _f(g["skew_defect_median"]["rho>=rc/sigma"]) + r"}\\")
        L.append(r" & radial profile, learned/exact & \multicolumn{2}{c}{"
                 + _f(g["profile_ratio_median"]["rho<rc/sigma"]) + r"} & \multicolumn{2}{c}{"
                 + _f(g["profile_ratio_median"]["rho>=rc/sigma"]) + r"}\\")
        L.append(r" & transverse part $\|\mathbf{a}_\perp\|/\|\mathbf{a}\|$ & \multicolumn{2}{c}{"
                 + _f(g["transverse_median"]["rho<rc/sigma"]) + r"} & \multicolumn{2}{c}{"
                 + _f(g["transverse_median"]["rho>=rc/sigma"]) + r"}\\")
        L.append(r" & state dependence (s.d./mean over 8 states) & \multicolumn{2}{c}{" + _f(sp_near)
                 + r"} & \multicolumn{2}{c}{" + _f(sp_far) + r"}\\")
    if S and "latent" in S:
        ls = S["latent"]["summary"]
        st = ls["stages"]
        L += [r"\midrule", r" & & \multicolumn{2}{c}{layer $h_4$} & \multicolumn{2}{c}{latent (projected)}\\",
              r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}"]
        L.append(rf"Processor spectral response & log--log slope of the gain, $m={ls['fit_m'][0]}$--${ls['fit_m'][1]}$ "
                 r"(Biot--Savart $-1$) & \multicolumn{2}{c}{" + f"{st['h_4']['slope']:.3f}" + r"} & \multicolumn{2}{c}{"
                 + f"{st['out']['slope']:.3f}" + r"}\\")
        L.append(r" & share of the response at the forced mode & \multicolumn{2}{c}{" + _f(st["h_4"]["purity_median"], 2)
                 + r"} & \multicolumn{2}{c}{" + _f(st["out"]["purity_median"], 2) + r"}\\")
        L.append(r" & linearity defect (max over $m$) & \multicolumn{2}{c}{" + f"{st['h_4']['linearity_defect_max']:.1e}"
                 + r"} & \multicolumn{2}{c}{" + f"{st['out']['linearity_defect_max']:.1e}" + r"}\\")
    if S:
        s = S["summary"]
        L += [r"\midrule", r" & & \multicolumn{2}{c}{particles} & \multicolumn{2}{c}{grid}\\",
              r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}"]
        p, g = s["particles"], s["grid"]
        L.append(r"End-to-end response, $\boldsymbol{\Gamma}_p(1+\epsilon\cos ky_p)$ & linearity defect (median / max) & \multicolumn{2}{c}{"
                 + f"{p['linearity_defect_median']:.1e} / {p['linearity_defect_max']:.1e}" + r"} & \multicolumn{2}{c}{"
                 + f"{g['linearity_defect_median']:.1e} / {g['linearity_defect_max']:.1e}" + r"}\\")
        L.append(rf" & transfer ratio $\|\delta\mathbf{{u}}_\theta\|/\|\delta\mathbf{{u}}\|$, $k\leq {s['fit_range_k'][1]:g}$ "
                 r"& \multicolumn{2}{c}{" + _f(p["transfer_ratio_median_in_fit"]) + r"} & \multicolumn{2}{c}{"
                 + _f(g["transfer_ratio_median_in_fit"]) + r"}\\")
        L.append(r" & log--log slope, model (exact) & \multicolumn{2}{c}{"
                 + f"{p['slope_model']:.2f} ({p['slope_exact']:.2f})" + r"} & \multicolumn{2}{c}{"
                 + f"{g['slope_model']:.2f} ({g['slope_exact']:.2f})" + r"}\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L) + "\n"


def _single_task_lines(ev_dir):
    """Item 3: single-task vs multi-task, means over V1-V4, S1, S2 (as tab:ablation), plus per case grid errors."""
    import common as C
    from tables import ablation_stats            # lazy: tables.py imports this module
    runs = {"FT (MT-GINO)": "all", "S2CK (stages 1-2)": "stages12", "grid-only (stages 1-2)": "retrain_grid_only",
            "particle-only (stages 1-3)": "retrain_particle_only_ft", "seed 1 (FT pipeline)": "retrain_seed1_ft",
            "seed 2 (FT pipeline)": "retrain_seed2_ft"}
    ev = {k: C.load_eval(ev_dir / d) for k, d in runs.items() if (ev_dir / d / "metrics.json").is_file()}
    if "grid-only (stages 1-2)" not in ev and "particle-only (stages 1-3)" not in ev:
        return []
    L = ["", "### Item 3: single-task ablations (means over V1-V4, S1, S2; teacher-forced and rollout as tab:ablation)", ""]
    for k, e in ev.items():
        a = ablation_stats(e)
        src = f"[scripts/evaluate_vortex.py -> {ev_dir / runs[k] / 'metrics.json'}]"
        if k.startswith("grid-only"):
            L.append(f"- {k}: E(u) grid {a['u']:.4f}, E(omega) grid {a['w']:.4f} (no particle outputs, no dynamics) {src}")
        elif k.startswith("particle-only"):
            L.append(f"- {k}: E(grad u) particles {a['Jp']:.4f}; div {a['div']}/{a['n']}; D90 {a['D90']:.3f}; "
                     f"e_ring(10) {a['er10']:.3f}; VPT0.1 {a['vpt']:.1f} (grid head untrained) {src}")
        else:
            L.append(f"- {k}: E(u) grid {a['u']:.4f}, E(omega) grid {a['w']:.4f}, E(grad u) particles {a['Jp']:.4f}; "
                     f"div {a['div']}/{a['n']}; D90 {a['D90']:.3f}; e_ring(10) {a['er10']:.3f}; VPT0.1 {a['vpt']:.1f} {src}")
    g, f = ev.get("grid-only (stages 1-2)"), ev.get("FT (MT-GINO)")
    if g and f:
        rel = [C.tf_means(g[c])["u"] / C.tf_means(f[c])["u"] - 1 for c in C.ABLATION_CASES if c in g and c in f]
        L.append(f"- grid-only vs FT, grid E(u) per case: {', '.join(f'{100 * r:+.0f}%' for r in rel)} "
                 f"(mean {100 * float(np.mean(rel)):+.0f}%) [same metrics.json files]")
    L.append("- the single-task models were trained against the exact grid vorticity (after fix_grid_vorticity.py), "
             "the other rows against the FLOWVPM one; one seed each")
    return L


def analysis_lines(adir, wall_times=None, histories=None):
    A = adir
    L = ["", "## Analysis (revision items 1-8)", "",
         "Each line: value(s), then [script -> file].  Paper model: FT "
         "(.experiments/checkpoints/vortex_gino_finetune/best_model.pt).", ""]
    T = _load(A, "targets.json")
    if T:
        s = T["summary"]
        L += ["### Item 1: target integrity (frames 10, 90, 170 of every case)", ""]
        g = s["grid_vorticity_rel_l2"]
        L.append(f"- stored grid vorticity (as generated, FLOWVPM probe particles) vs exact: min {100 * g['min']:.2f}%, "
                 f"median {100 * g['median']:.2f}%, max {100 * g['max']:.1f}% ({g.get('worst_case')}); above 1% on "
                 f"{', '.join(s['stop_grid_vorticity_over_1pct'])} -> STOP; fixed: archives now hold the exact vorticity "
                 f"(scripts/paper_ft/fix_grid_vorticity.py; original kept as grid_vorticity_flowvpm) {_src(A, 'targets.json')}")
        for k, lab in (("flowvpm_grid_velocity_rel_l2_32", "32^3 cases"), ("flowvpm_grid_velocity_rel_l2_64", "G1 (64^3)")):
            v = s[k]
            L.append(f"- FLOWVPM grid velocity vs exact ({lab}): min {100 * v['min']:.2f}%, median {100 * v['median']:.2f}%, "
                     f"max {100 * v['max']:.2f}% {_src(A, 'targets.json')}")
        v = s["particle_J_rel_l2"]
        L.append(f"- stored particle gradient (FLOWVPM FMM + self term) vs direct exact: min {100 * v['min']:.4f}%, "
                 f"median {100 * v['median']:.3f}%, max {100 * v['max']:.3f}% {_src(A, 'targets.json')}")
        iv = s["saved_interval_tstar"]
        L.append("- saved interval (t* units, 10 dt_mean): " + ", ".join(f"{c} {v:.4f}" for c, v in iv.items())
                 + f" {_src(A, 'targets.json')}")
    V = _load(A, "vorticity_target_effect.json")
    if V:
        for k, lab in (("training", "training T1-T8"), ("in_regime", "in-regime V1-V4, S1, S2")):
            v = V["summary"][k]
            L.append(f"- FT E(omega), {lab}, every 10th frame: vs stored (FLOWVPM) W {v['E_w_vs_stored']:.4f}, vs exact W "
                     f"{v['E_w_vs_exact']:.4f}; target error {v['target_error']:.4f} {_src(A, 'vorticity_target_effect.json')}")
    K = _load(A, "stretching_conditioning.json")
    if K:
        k, t = K["summary"]["kappa"], K["summary"]["teacher_forced_in_regime_mean"]
        L += ["", "### Item 2: stretching conditioning (V1-V4, S1, S2, every 10th frame from 10)", "",
              f"- kappa_s: median {k['median']:.1f}, p10 {k['p10']:.1f}, p90 {k['p90']:.1f} (mean {k['mean']:.1f}, "
              f"n = {k['n']}) {_src(A, 'stretching_conditioning.json')}",
              f"- teacher-forced, in-regime mean: E((grad u_theta)^T Gamma/|Gamma|) {t['E_rate_from_gradient']:.3f}, "
              f"E(grad u_theta) {t['E_grad_u']:.4f}, E(s_theta) {t['E_rate_head']:.4f} {_src(A, 'stretching_conditioning.json')}"]
        for c, v in K["per_case"].items():
            tf = v["teacher_forced"]
            L.append(f"  - {c}: kappa median {v['kappa']['median']:.1f}; {tf['E_rate_from_gradient']:.3f} / "
                     f"{tf['E_grad_u']:.4f} / {tf['E_rate_head']:.4f}")
    L += _single_task_lines(Path(A).parent / "eval")
    G = _load(A, "greens_function.json")
    if G:
        g = G["summary"]
        rc, sp_n, sp_f = _greens_split(G)
        L += ["", "### Item 4: learned Green's function (S1, S2 at frames 20, 60, 100, 140; 64 particles each)", "",
              f"- derivative: {g['derivative']} (torch.func.jvp unavailable: no forward-mode AD for grid_sampler_3d); "
              f"step h vs h/10: {g['checks']['learned_fd_step_h_vs_h_over_10_rel']:.1e}; exact formula vs FD "
              f"{g['checks']['exact_formula_vs_fd_of_winckelmans_velocity_rel']:.1e} {_src(A, 'greens_function.json')}",
              f"- {g['queries']} queries; skew defect median rho<{rc:.0f}: {g['skew_defect_median']['rho<rc/sigma']:.3f}, "
              f"rho>={rc:.0f}: {g['skew_defect_median']['rho>=rc/sigma']:.3f}; radial profile learned/exact "
              f"{g['profile_ratio_median']['rho<rc/sigma']:.3f} / {g['profile_ratio_median']['rho>=rc/sigma']:.3f}; "
              f"transverse {g['transverse_median']['rho<rc/sigma']:.3f} / {g['transverse_median']['rho>=rc/sigma']:.3f}; "
              f"state spread {sp_n:.3f} / {sp_f:.3f} {_src(A, 'greens_function.json')}",
              "", "| rho | skew defect | learned/exact (p10-p90) | transverse | state spread | sign flips |",
              "|---|---|---|---|---|---|"]
        for b in G["bins"]:
            r = b["ratio_learned_over_exact"]
            L.append(f"| {b['rho']:.2f} | {b['skew_defect'][0]:.3f} | {r[0]:.3f} ({r[1]:.3f}-{r[2]:.3f}) | "
                     f"{b['transverse'][0]:.3f} | {_f(b['state_spread_std_over_mean'])} | {b['sign_flips']:.3f} |")
    D = _load(A, "defects.json")
    if D:
        L += ["", "### Item 5: defects (V1-V4, S1, S2 at frames 20, 90, 160; 32^3 nodes)", ""]
        for k, v in D["summary"].items():
            L.append(f"- {k}: median {v['median']:.4f}, max {v['max']:.4f} ({v['argmax']}) {_src(A, 'defects.json')}")
    N = _load(A, "nearfield_profile.json")
    if N:
        uc = N["unit_check"]
        L += ["", "### Item 6: near-field radial profile", "",
              f"- sum_c m_c a_c vs a*: relative L2 on rho in [0, 4] {N['profile_rel_L2_on_0_4']['mix_vs_a_star']:.3f} "
              f"(with the cut-off envelope {N['profile_rel_L2_on_0_4']['mix_times_env_vs_a_star']:.3f}); at rho = 0 "
              f"{N['value_at_rho0']['mix']:.4f} vs {N['value_at_rho0']['a_star']:.4f}; at rho = 1 "
              f"{N['value_at_rho1']['mix']:.4f} vs {N['value_at_rho1']['a_star']:.4f} {_src(A, 'nearfield_profile.json')}",
              f"- unit check, one isolated particle: model code vs hand formula {uc['u_code_vs_hand_formula_rel']:.1e}; "
              f"explicit near term / exact velocity at rho = 0.5, 1, 2: "
              + ", ".join(f"{v:.3f}" for r, v in zip(uc["rho_of_queries"], uc["u_near_over_u_exact_y_component_inside_rc"])
                          if abs(r - 0.5) < 1e-3 or abs(r - 1) < 1e-3 or abs(r - 2) < 1e-3)
              + f" (the decoder MLP supplies the rest: item 4 ratio near 1 for rho < 3) {_src(A, 'nearfield_profile.json')}",
              f"- mixing weights m_c = {', '.join(f'{m:.4f}' for m in N['mix_m_c'])}"]
    P = _load(A, "latent_probes.json")
    if P:
        L += ["", "### Item 7a: linear probes of the latent (fit T1-T8, lambda on V1-V4, error on S1, S2)", "",
              f"- curl psi vs u (finite differences): {P['curl_psi_vs_u_rel']:.1e} {_src(A, 'latent_probes.json')}", "",
              "| stage | " + " | ".join(P["targets"]) + " |", "|---" * (len(P["targets"]) + 1) + "|"]
        for ln in P["layers"]:
            L.append(f"| h_{ln} | " + " | ".join(f"{P['probe'][ln][t]['test']:.3f}" for t in P["targets"]) + " |")
    S = _load(A, "spectral_response.json")
    if S:
        s = S["summary"]
        if "latent" in S:
            ls = S["latent"]["summary"]
            L += ["", f"### Item 7b: processor spectral response (Sec. 11.3; {ls['state']}, {ls['perturbation']}, "
                  f"eps = {ls['eps']}, modes m along y, n_y = {ls['n_y']}, dy = {ls['dy']:.4f})", "",
                  f"- gain slope over m = {ls['fit_m'][0]}-{ls['fit_m'][1]} (Biot-Savart multiplier: -1) "
                  f"{_src(A, 'spectral_response.json')}", "", "| stage | slope | purity (median) | linearity defect (max) |",
                  "|---|---|---|---|"]
            for n, v in ls["stages"].items():
                L.append(f"| {n} | {v['slope']:.3f} | {v['purity_median']:.2f} | {v['linearity_defect_max']:.1e} |")
            L += ["", "| m | k | " + " | ".join(f"gain {n}" for n in ls["stages"]) + " |",
                  "|---" * (len(ls["stages"]) + 2) + "|"]
            for r in S["latent"]["rows"]:
                L.append(f"| {r['m']} | {r['k']:.2f} | " + " | ".join(f"{r[n]['gain']:.3f}" for n in ls["stages"]) + " |")
        L += ["", f"### Item 7b (supplementary): end-to-end response ({s['state']}, {s['perturbation']}, eps = {s['eps']})", ""]
        for n in ("particles", "grid"):
            v = s[n]
            L.append(f"- {n}: slope model {v['slope_model']:.2f} vs exact {v['slope_exact']:.2f} (k in {s['fit_range_k']}); "
                     f"transfer ratio median {v['transfer_ratio_median_in_fit']:.3f}; rel. error median "
                     f"{v['rel_error_median_in_fit']:.3f}; linearity defect median {v['linearity_defect_median']:.1e}, max "
                     f"{v['linearity_defect_max']:.1e} {_src(A, 'spectral_response.json')}")
    M = _load(A, "fixed_box_memory.json")
    L += ["", "### Item 8a: one training step with a fixed box (24 x 24 x 70)", ""]
    if M:
        L.append(f"- GPU {M['gpu']} ({M['gpu_total_GiB']:.1f} GiB) {_src(A, 'fixed_box_memory.json')}")
        for r in M["runs"]:
            L.append(f"  - {r['config']}, H = {r['horizon']}: {r['status']}"
                     + (f", peak {r['peak_allocated_GiB']:.2f} GiB allocated ({r['peak_reserved_GiB']:.2f} reserved), "
                        f"{r['particles']} particles" if r["status"] == "fits" else ""))
    else:
        L.append("- not run yet (fixed_box_memory.json missing)")
    L += ["", "### Item 8d: hardware and wall times", "",
          "- dysco-navier: NVIDIA RTX 2000 Ada Generation 16 GB, Intel Core i5-12400 (12 threads)",
          "- dysco-euler: NVIDIA GeForce RTX 5070 Ti 16 GB, AMD Ryzen 9 9900X"]
    for lab, h in (histories or {}).items():
        if h and Path(h).is_file():
            H = json.loads(Path(h).read_text())
            L.append(f"- {lab}: {sum(x.get('time_s', 0) for x in H) / 3600:.2f} h over {len(H)} epochs (history.json, "
                     f"GPU not recorded) [{h}]")
    if wall_times and Path(wall_times).is_file():
        L.append(f"- per-run wall times with GPU: see 'Wall times' above [{wall_times}]")
    return L
