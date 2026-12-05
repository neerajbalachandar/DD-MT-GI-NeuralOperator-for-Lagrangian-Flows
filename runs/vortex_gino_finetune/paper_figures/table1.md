# Table 1: VortexGINO accuracy per case group

checkpoint `/hpc/home/neerajc/FLOWUnsteady/Flow-reconstruction-in-VPM-using-FNO/runs/vortex_gino_finetune/best_model.pt` (epoch 13); mean ± standard deviation over the cases of each group. TF = teacher-forced (decoded from the true particles, mean over frames); @k = autoregressive rollout after k steps. D/R0 = identity-free set distance between predicted and true particles / initial ring radius; core ratio = predicted / true vortex-core thickness (1 = exact); ring errors in units of length; rollout field u = relative L2 error of the grid velocity decoded from the rolled-out particles. The 64³ seen-IC resolution check is excluded.

## Teacher-forced relative L2 errors

| group | n | TF grid u | TF grid ω | TF particle u | TF particle J | TF Γ-rate |
|---|---|---|---|---|---|---|
| validation | 4 | 0.059 ± 0.020 | 0.079 ± 0.040 | 0.027 ± 0.003 | 0.038 ± 0.005 | 0.054 ± 0.011 |
| in-regime test | 2 | 0.048 ± 0.003 | 0.048 ± 0.014 | 0.023 ± 0.002 | 0.026 ± 0.001 | 0.059 ± 0.013 |
| out-of-regime test | 4 | 0.338 ± 0.308 | 0.637 ± 0.592 | 0.197 ± 0.131 | 0.215 ± 0.190 | 0.504 ± 0.397 |

## Rollout metrics

| group | step | D/R0 | persistence D/R0 | ring \|Δz\| | ring \|ΔR\| | core ratio | rollout field u |
|---|---|---|---|---|---|---|---|
| validation | 30 | 0.030 ± 0.013 | 1.119 ± 0.234 | 0.026 ± 0.028 | 0.011 ± 0.009 | 0.985 ± 0.012 | 0.195 ± 0.186 |
| validation | 90 | 0.164 ± 0.028 | 4.095 ± 1.040 | 0.189 ± 0.064 | 0.086 ± 0.063 | 2.279 ± 0.645 | 0.588 ± 0.098 |
| validation | 180 | 0.304 ± 0.045 | 8.509 ± 2.213 | 0.246 ± 0.110 | 0.182 ± 0.097 | 5.966 ± 2.900 | 0.871 ± 0.117 |
| in-regime test | 30 | 0.026 ± 0.004 | 0.820 ± 0.111 | 0.018 ± 0.005 | 0.012 ± 0.010 | 0.968 ± 0.009 | 0.109 ± 0.022 |
| in-regime test | 90 | 0.047 ± 0.006 | 3.955 ± 0.047 | 0.023 ± 0.010 | 0.027 ± 0.007 | 1.150 ± 0.057 | 0.296 ± 0.016 |
| in-regime test | 180 | 0.367 ± 0.004 | 8.732 ± 0.047 | 0.383 ± 0.029 | 0.194 ± 0.101 | 6.442 ± 1.291 | 0.834 ± 0.103 |
| out-of-regime test | 30 | 0.255 ± 0.264 | 0.640 ± 0.312 | 0.331 ± 0.304 | 0.052 ± 0.042 | 1.963 ± 1.279 | 0.742 ± 0.217 |
| out-of-regime test | 90 | 0.807 ± 0.831 | 1.921 ± 0.942 | 0.910 ± 0.895 | 0.138 ± 0.113 | 4.193 ± 4.327 | 0.911 ± 0.221 |
| out-of-regime test | 180 | 1.468 ± 1.824 | 3.951 ± 1.891 | 1.754 ± 2.062 | 0.265 ± 0.238 | 7.610 ± 7.591 | 1.057 ± 0.049 |
