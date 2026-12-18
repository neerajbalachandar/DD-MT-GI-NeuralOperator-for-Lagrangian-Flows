## Decision taken (2026-12-14, by the author; re-checked 2026-12-17 against the exact grid vorticity)

FT is the paper model. The brief's all-metrics rule fails on the teacher-forced grid velocity only (E(u): in-regime
0.0535 -> 0.0550, training 0.0435 -> 0.0453; table above). With the exact grid vorticity targets (2026-12-17, see
analysis/REPORT.md item 1) FT is better than S2CK on E(omega) (0.0744 -> 0.0714 in regime); with the old FLOWVPM
targets the training-case E(omega) had also been flagged (0.0528 -> 0.0558). The author's switching gate (particle errors and rollout metrics, section
"Switching gate") passes, so the runs proceed with FT. The trade-off (E(u), E(omega), S2CK vs FT, with seed spread) is
recorded in numbers.md (section "Stage 3 trade-off"). All paper runs: scripts/paper_ft/run_paper_ft.sh ->
.experiments/paper_ft.
