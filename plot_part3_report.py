# Figures of the Part 3 (Claim 4) section of the report.
#   python plot_part3_report.py [results dir, default results]
# Writes results/report_figures/part3_curves.pdf, part3_seeds.pdf, part3_mcar.pdf, part3_followup.pdf
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
OUT = RES / "report_figures"
EVAL_FREQ = 5_000
ENVS = [  # ordered by outcome: TD3 better, DDPG better, tie, both fail
	("LunarLanderContinuous-v3", "LunarLanderContinuous"),
	("BipedalWalker-v3", "BipedalWalker"),
	("Swimmer-v5", "Swimmer"),
	("Pusher-v5", "Pusher"),
	("Pendulum-v1", "Pendulum"),
	("HumanoidStandup-v5", "HumanoidStandup"),
	("Humanoid-v5", "Humanoid"),
	("MountainCarContinuous-v0", "MountainCarContinuous"),
]
STYLE = {  # colour only: all method lines are solid
	"TD3": dict(color="#257de0", ls="-", label="TD3"),
	"OurDDPG": dict(color="#f47230", ls="-", label="DDPG (OurDDPG)"),
}
NOCDQ = dict(color="#2a9d55", ls="-", label="TD3 without clipped double Q")  # Swimmer follow-up only
plt.rcParams.update({
	"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 7,
	"xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.spines.top": False, "axes.spines.right": False,
	"axes.edgecolor": "#888888", "xtick.color": "#555555", "ytick.color": "#555555",
	"pdf.fonttype": 42,
})


def load(tag, env, policy):
	return np.stack([np.load(RES / tag / f"{policy}_{env}_{s}.npy") for s in range(10)])


def curves():
	fig, axes = plt.subplots(2, 4, figsize=(6.9, 3.3))
	for ax, (env, title) in zip(axes.flat, ENVS):
		for policy, st in STYLE.items():
			data = load("paper_1M", env, policy)
			x = np.arange(data.shape[1]) * EVAL_FREQ
			m, s = data.mean(0), data.std(0)
			ax.plot(x, m, color=st["color"], ls=st["ls"], lw=1.2, label=st["label"])
			ax.fill_between(x, m - 0.5 * s, m + 0.5 * s, color=st["color"], alpha=0.18, lw=0)
		ax.set_title(title)
		ax.grid(True, color="#e6e6e6", lw=0.5)
		ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
		ax.xaxis.get_offset_text().set_fontsize(6)
		ax.yaxis.get_offset_text().set_fontsize(6)
	for ax in axes[1]:
		ax.set_xlabel("Time steps")
	for ax in axes[:, 0]:
		ax.set_ylabel("Average return")
	h, l = axes[0, 0].get_legend_handles_labels()
	fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.03))
	fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=0.6, h_pad=0.6)
	fig.savefig(OUT / "part3_curves.pdf", bbox_inches="tight")


def seeds():
	fig, axes = plt.subplots(2, 4, figsize=(6.9, 3.0))
	rng = np.random.default_rng(0)
	for ax, (env, title) in zip(axes.flat, ENVS):
		for i, (policy, st) in enumerate(STYLE.items()):
			v = load("paper_1M", env, policy)[:, -10:].mean(1)
			ax.scatter(i + rng.uniform(-0.12, 0.12, v.size), v, s=12, color=st["color"],
				marker="o" if i == 0 else "s", edgecolors="white", linewidths=0.5, zorder=3)
			ax.hlines(v.mean(), i - 0.25, i + 0.25, color="#333333", lw=1, zorder=4)
		ax.set_xticks([0, 1], ["TD3", "DDPG"])
		ax.set_xlim(-0.6, 1.6)
		ax.set_title(title)
		ax.grid(True, axis="y", color="#e6e6e6", lw=0.5)
		ax.yaxis.get_offset_text().set_fontsize(6)
	for ax in axes[:, 0]:
		ax.set_ylabel("Last-10 avg return")
	fig.tight_layout(w_pad=0.6, h_pad=0.6)
	fig.savefig(OUT / "part3_seeds.pdf", bbox_inches="tight")


def mcar():
	fig, axes = plt.subplots(1, 2, figsize=(4.6, 1.8), sharey=True)
	for ax, (tag, title) in zip(axes, [("paper_1M", r"Exploration noise $\sigma=0.1$"), ("mcar_noise05", r"Exploration noise $\sigma=0.5$")]):
		for policy, st in STYLE.items():
			data = load(tag, "MountainCarContinuous-v0", policy)
			x = np.arange(data.shape[1]) * EVAL_FREQ
			for c in data:
				ax.plot(x, c, color=st["color"], ls=st["ls"], lw=0.7, alpha=0.6)
			ax.plot([], [], color=st["color"], ls=st["ls"], lw=1.2, label=st["label"])
		ax.set_title(title)
		ax.set_xlabel("Time steps")
		ax.grid(True, color="#e6e6e6", lw=0.5)
		ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
		ax.xaxis.get_offset_text().set_fontsize(6)
	axes[0].set_ylabel("Average return")
	h, l = axes[0].get_legend_handles_labels()
	fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.08))
	fig.tight_layout(w_pad=0.6)
	fig.savefig(OUT / "part3_mcar.pdf", bbox_inches="tight")


def followup():
	# (a) Humanoid with lr 3e-4 (thin lines: paper lr 1e-3); (b) Swimmer value bias over
	# training; (c) Swimmer estimated vs true value after 200k steps; (d) Swimmer return
	# of the measurement episodes. (b)-(d) include TD3 without clipped double Q-learning.
	fig, axes = plt.subplots(1, 4, figsize=(6.9, 1.9))
	ax = axes[0]
	for policy, st in STYLE.items():
		for tag, lw, a in [("paper_1M", 0.8, 0.45), ("humanoid_lr3e-4", 1.2, 1.0)]:
			data = load(tag, "Humanoid-v5", policy)
			x = np.arange(data.shape[1]) * EVAL_FREQ
			m, s = data.mean(0), data.std(0)
			ax.plot(x, m, color=st["color"], ls=st["ls"], lw=lw, alpha=a)
			if tag != "paper_1M":
				ax.fill_between(x, m - 0.5 * s, m + 0.5 * s, color=st["color"], alpha=0.15, lw=0)
	ax.text(0.98, 0.04, r"thin: lr $10^{-3}$", transform=ax.transAxes, ha="right", fontsize=6, color="#555555")
	ax.set_title(r"Humanoid, lr $3\cdot10^{-4}$")
	ax.set_ylabel("Average return")
	runs = {"TD3": ("swimmer_overestimation", "TD3"), "OurDDPG": ("swimmer_overestimation", "OurDDPG"),
		"noCDQ": ("swimmer_td3_nocdq", "TD3")}
	oe = {k: [np.load(RES / t / f"{p}_Swimmer-v5_{s}.npz") for s in range(10)] for k, (t, p) in runs.items()}
	for policy, st in {**STYLE, "noCDQ": NOCDQ}.items():
		x = oe[policy][0]["steps"]
		est = np.stack([z["estimate"] for z in oe[policy]])
		tru = np.stack([z["true"] for z in oe[policy]])
		ret = np.stack([z["episode_return"] for z in oe[policy]])
		axes[3].plot(x, ret.mean(0), color=st["color"], ls=st["ls"], lw=1.2)
		axes[3].fill_between(x, ret.mean(0) - 0.5 * ret.std(0), ret.mean(0) + 0.5 * ret.std(0), color=st["color"], alpha=0.15, lw=0)
		b = est - tru
		m, s = b.mean(0), b.std(0)
		axes[1].plot(x, m, color=st["color"], ls=st["ls"], lw=1.2, label=st["label"])
		axes[1].fill_between(x, m - 0.5 * s, m + 0.5 * s, color=st["color"], alpha=0.18, lw=0)
		k = x > 200_000
		axes[2].plot(x[k], est[:, k].mean(0), color=st["color"], ls=st["ls"], lw=1.2)
		axes[2].plot(x[k], tru[:, k].mean(0), color=st["color"], ls=":", lw=0.9, alpha=0.7)
	axes[1].axhline(0, color="#888888", lw=0.6)
	axes[1].set_title("Swimmer, estimate $-$ true value")
	axes[1].set_ylabel("Value bias")
	axes[2].plot([], [], color="#555555", ls="-", lw=1, label="estimate")
	axes[2].plot([], [], color="#555555", ls=":", lw=1, label="true (MC)")
	axes[2].legend(loc="upper left", frameon=False, fontsize=6)
	axes[2].set_title("Swimmer, after 200k steps")
	axes[2].set_ylabel("Value")
	axes[3].set_title("Swimmer, episode return")
	axes[3].set_ylabel("Return")
	for ax in axes:
		ax.set_xlabel("Time steps")
		ax.grid(True, color="#e6e6e6", lw=0.5)
		ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
		ax.xaxis.get_offset_text().set_fontsize(6)
	h, l = axes[1].get_legend_handles_labels()
	fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.09))
	fig.tight_layout(w_pad=0.5)
	fig.savefig(OUT / "part3_followup.pdf", bbox_inches="tight")


if __name__ == "__main__":
	OUT.mkdir(exist_ok=True)
	curves(); seeds(); mcar(); followup()
	print("saved to", OUT)
