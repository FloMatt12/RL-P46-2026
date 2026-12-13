# TD3 without clipped double Q-learning on Swimmer-v5 (Part 3 follow-up)

Same setup as `swimmer_overestimation` (paper hyperparameters: 400-300, lr 1e-3, batch 100, 1k start steps; 1M steps; seeds 0-9; bias measured every 10k steps), but TD3 runs with `--no_cdq`: the target uses the first target critic Q1' instead of min(Q1', Q2'). Target policy smoothing and delayed policy updates are unchanged.

    python run_envs.py --overestimation --envs Swimmer-v5 --policies TD3 --tag swimmer_td3_nocdq -- --no_cdq

Last 10 measurements, 10 seeds (TD3 and OurDDPG from `swimmer_overestimation`):

| Policy | Median bias | Mean bias | Median return | Mean return | Seeds with return > 60 |
|---|---|---|---|---|---|
| TD3 | -0.52 | -0.5 ± 0.4 | 48 | 44.7 ± 8.1 | 0 |
| TD3 without CDQ | +0.05 | +2.6 ± 5.6 | 100 | 84.7 ± 39.0 | 6 |
| OurDDPG | +0.85 | +1.2 ± 0.6 | 103 | 94.8 ± 32.7 | 7 |

- Bias, no-CDQ vs TD3: Mann-Whitney p = 0.001 (the mean is dominated by seed 7, whose estimate diverges near the end).
- Return, no-CDQ vs TD3: Welch p = 0.047, Mann-Whitney p = 0.31; vs OurDDPG: Welch p = 0.66.
- Seed 2 drops to a return of about -19 early in training and does not recover.
- Run time 3.8-4.0 h per run, 39 CPU-hours in total.
