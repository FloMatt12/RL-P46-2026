# Value-estimation bias on Swimmer-v5 (Part 3 follow-up)

`overestimation.py` with the paper hyperparameters (400-300, lr 1e-3, batch 100, 1k start steps), 1M steps, seeds 0-9. Every 10k steps it compares the critic estimate Q(s, pi(s)) (TD3: mean of the two critics) with the discounted Monte Carlo return of the current policy over 5 episodes. Rollouts run 1000 steps past the time limit (`--rollout_extra_steps 1000`), so late states are not truncated.

    python run_envs.py --overestimation --envs Swimmer-v5 --tag swimmer_overestimation

Each `.npz` has `steps`, `estimate`, `true`, `episode_return`. Mean of the last 10 measurements, mean ± 95% t-interval over 10 seeds:

| Policy | Estimate | True | Bias | Episode return |
|---|---|---|---|---|
| TD3 | 1.3 | 1.8 | -0.5 ± 0.4 | 44.7 ± 8.1 |
| OurDDPG | 8.4 | 7.3 | +1.2 ± 0.6 | 94.8 ± 32.7 |

Bias TD3 vs OurDDPG: Welch p = 0.0001, Mann-Whitney p = 0.0002.
