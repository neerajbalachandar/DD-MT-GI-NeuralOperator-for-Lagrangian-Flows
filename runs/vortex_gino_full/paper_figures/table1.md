# Table 1: VortexGINO accuracy per case group

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/runs/vortex_gino_full/best_model.pt` (epoch 80); mean ± standard deviation over the cases of each group. TF = teacher-forced (decoded from the true particles, mean over frames); @k = autoregressive rollout after k steps. D/R0 = identity-free set distance between predicted and true particles / initial ring radius; core ratio = predicted / true vortex-core thickness (1 = exact); ring errors in units of length; rollout field u = relative L2 error of the grid velocity decoded from the rolled-out particles. The 64³ seen-IC resolution check is excluded.

## Teacher-forced relative L2 errors

| group | n | TF grid u | TF grid ω | TF particle u | TF particle J | TF Γ-rate |
|---|---|---|---|---|---|---|
| validation | 4 | 0.057 ± 0.021 | 0.077 ± 0.038 | 0.027 ± 0.003 | 0.039 ± 0.004 | 0.059 ± 0.009 |
| in-regime test | 2 | 0.047 ± 0.003 | 0.044 ± 0.014 | 0.023 ± 0.002 | 0.027 ± 0.000 | 0.063 ± 0.013 |
| out-of-regime test | 4 | 0.343 ± 0.313 | 0.606 ± 0.568 | 0.208 ± 0.138 | 0.201 ± 0.163 | 0.577 ± 0.381 |

## Rollout metrics

| group | step | D/R0 | persistence D/R0 | ring \|Δz\| | ring \|ΔR\| | core ratio | rollout field u |
|---|---|---|---|---|---|---|---|
| validation | 30 | 0.031 ± 0.010 | 1.119 ± 0.234 | 0.027 ± 0.019 | 0.009 ± 0.006 | 1.074 ± 0.040 | 0.189 ± 0.140 |
| validation | 90 | 0.161 ± 0.039 | 4.095 ± 1.040 | 0.149 ± 0.011 | 0.089 ± 0.040 | 3.260 ± 1.025 | 0.582 ± 0.090 |
| validation | 180 | 0.795 ± 0.319 | 8.509 ± 2.213 | 0.303 ± 0.209 | 0.547 ± 0.339 | 23.020 ± 14.411 | 0.999 ± 0.044 |
| in-regime test | 30 | 0.028 ± 0.001 | 0.820 ± 0.111 | 0.016 ± 0.004 | 0.009 ± 0.001 | 1.116 ± 0.010 | 0.095 ± 0.004 |
| in-regime test | 90 | 0.100 ± 0.018 | 3.955 ± 0.047 | 0.057 ± 0.012 | 0.015 ± 0.005 | 2.074 ± 0.090 | 0.544 ± 0.020 |
| in-regime test | 180 | 0.637 ± 0.132 | 8.732 ± 0.047 | 0.439 ± 0.122 | 0.216 ± 0.093 | 13.605 ± 1.396 | 1.058 ± 0.031 |
| out-of-regime test | 30 | 0.244 ± 0.264 | 0.640 ± 0.312 | 0.307 ± 0.306 | 0.037 ± 0.023 | 1.945 ± 0.987 | 0.708 ± 0.260 |
| out-of-regime test | 90 | 0.856 ± 0.926 | 1.921 ± 0.942 | 0.822 ± 1.151 | 0.069 ± 0.063 | 5.711 ± 4.034 | 0.898 ± 0.223 |
| out-of-regime test | 180 | 1.729 ± 1.899 | 3.951 ± 1.891 | 1.955 ± 2.380 | 0.272 ± 0.360 | 11.325 ± 8.150 | 1.015 ± 0.089 |
