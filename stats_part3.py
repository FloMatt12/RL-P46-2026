# Part 3 (Claim 4) statistics: Table 2 of the report.
#   python stats_part3.py [--results results] [--tag paper_1M]
# For each environment: average return over the last 10 evaluations of each run,
# mean over the 10 seeds with a 95% t-interval, Welch's t-test between TD3 and
# OurDDPG, Holm correction over the eight environments, and a Mann-Whitney U test
# as a check that does not assume normality.
import argparse
from pathlib import Path

import numpy as np
from scipy import stats

ENVS = ["LunarLanderContinuous-v3", "BipedalWalker-v3", "Swimmer-v5", "Pusher-v5",
	"Pendulum-v1", "HumanoidStandup-v5", "Humanoid-v5", "MountainCarContinuous-v0"]


def last10(results, tag, policy, env, seeds):
	return np.array([np.load(results / tag / f"{policy}_{env}_{s}.npy")[-10:].mean() for s in seeds])


def ci95(x):
	return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def holm(p):
	"""Holm-Bonferroni adjusted p-values, in the input order."""
	p = np.asarray(p); order = np.argsort(p); adj = np.empty_like(p); run = 0.0
	for rank, i in enumerate(order):
		run = max(run, (len(p) - rank) * p[i])
		adj[i] = min(1.0, run)
	return adj


if __name__ == "__main__":
	ap = argparse.ArgumentParser()
	ap.add_argument("--results", default="results")
	ap.add_argument("--tag", default="paper_1M")
	ap.add_argument("--seeds", type=int, default=10)
	a = ap.parse_args()
	res, seeds = Path(a.results), range(a.seeds)
	rows = []
	for env in ENVS:
		t = last10(res, a.tag, "TD3", env, seeds); d = last10(res, a.tag, "OurDDPG", env, seeds)
		rows.append((env, t, d, stats.ttest_ind(t, d, equal_var=False).pvalue,
			stats.mannwhitneyu(t, d, alternative="two-sided").pvalue))
	ph = holm([r[3] for r in rows])
	print(f"Last-10 average return, mean over {a.seeds} seeds +- 95% t-interval ({a.tag})\n")
	print("| Environment | TD3 | OurDDPG | Welch p | Holm p | Mann-Whitney p |")
	print("|---|---|---|---|---|---|")
	for (env, t, d, p, pu), h in zip(rows, ph):
		print(f"| {env} | {t.mean():.2f} +- {ci95(t):.2f} | {d.mean():.2f} +- {ci95(d):.2f} | {p:.4f} | {h:.3f} | {pu:.3f} |")
