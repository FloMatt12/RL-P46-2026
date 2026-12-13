# Humanoid-v5 with learning rate 3e-4 (Part 3 follow-up)

Same setup as `paper_1M` (400-300 networks, batch 100, 1k start steps, 1M steps, eval every 5k steps, seeds 0-9), except actor and critic learning rate 3e-4 instead of 1e-3.

    python run_envs.py --envs Humanoid-v5 --tag humanoid_lr3e-4 -- --actor_lr 3e-4 --critic_lr 3e-4

Average return over the last 10 evaluations, mean ± 95% t-interval over 10 seeds:

| Policy | lr 3e-4 | lr 1e-3 (`paper_1M`) |
|---|---|---|
| TD3 | 444.2 ± 181.9 | 55.3 ± 4.3 |
| OurDDPG | 804.9 ± 942.6 | 68.2 ± 26.3 |

TD3 vs OurDDPG at lr 3e-4: Welch p = 0.42, Mann-Whitney p = 0.21. The untrained policy scores 119.
