Replot round 3 (2026-12-18): every rollout ends at saved interval 120 (t* <= 15.5 for the pairs); nothing re-run,
the saved rollouts are cut (common.ROLLOUT_STEPS = 120) and every rollout metric recomputed from them.

plots/   -> Overleaf plots/ (replace): fig_rings_{d150,d125,d075,legend}, fig_error_growth_{setdistance,ring,core,legend},
            fig_particles_{reference,model}.png (4 frames, 6.48 in at 600 dpi), fig_rollout_fields_{reference,model}
            (4 frames), fig_interp_probes + fig_interp_legend (probe colours no longer use the MT-GINO blue).
tables/  -> Overleaf tables/ (replace): tab_rollout_all.tex, tab_ablation.tex, tab_defects.tex.
preview/ all nine figures as LaTeX places them (the unchanged ones included).
numbers.md: section "Numbers the text needs" -> "Rollouts (in regime ...)".

Note: the isolated ring, the R = 1.5 R0 ring and the mode-3 ring are saved more often than the pairs, so their first
120 intervals end at t* = 7.8, 11.7 and 3.9 (stated in the tab_rollout_all caption).
