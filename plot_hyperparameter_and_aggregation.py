
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# CONFIGURATION
# ============================================================

RESULTS_DIR = Path("results/hyperparameter_and_aggregation")

OUTPUT_DIR = Path("plots")
OUTPUT_DIR.mkdir(exist_ok=True)

# Replace the folder names below with your actual experiment tags.
# Each folder should contain the .npy files for its 10 seeds.
#
# Expected structure:
# results/
#   part3_halfcheetah_td3_baseline/
#       ...
#   your_policy_noise_005_tag/
#       ...
#
EXPERIMENTS = {
    "Baseline": {
        "folder": "part3_halfcheetah_td3_baseline",
        "group": "baseline",
    },

    # Policy noise sweep
    "Policy noise = 0.05": {
        "folder": "part3_halfcheetah_policy_noise_0.05",
        "group": "policy_noise",
    },
    "Policy noise = 0.10": {
        "folder": "part3_halfcheetah_policy_noise_0.10",
        "group": "policy_noise",
    },
    "Policy noise = 0.30": {
        "folder": "part3_halfcheetah_policy_noise_0.30",
        "group": "policy_noise",
    },
    "Policy noise = 0.50": {
        "folder": "part3_halfcheetah_policy_noise_0.50",
        "group": "policy_noise",
    },

    # Policy frequency sweep
    "Policy frequency = 1": {
        "folder": "part3_halfcheetah_policy_freq_1",
        "group": "policy_freq",
    },
    "Policy frequency = 4": {
        "folder": "part3_halfcheetah_policy_freq_4",
        "group": "policy_freq",
    },

    # Noise clipping sweep
    "Noise clip = 0.25": {
        "folder": "part3_halfcheetah_noise_clip_0.25",
        "group": "noise_clip",
    },
    "Noise clip = 0.75": {
        "folder": "part3_halfcheetah_noise_clip_0.75",
        "group": "noise_clip",
    },
    "Noise clip = 1.00": {
        "folder": "part3_halfcheetah_noise_clip_1.0",
        "group": "noise_clip",
    },

    # Joint actor and critic learning rate sweep
    "Joint LR = 0.0001": {
        "folder": "part3_halfcheetah_lr_0.0001",
        "group": "joint_lr",
    },
    "Joint LR = 0.0003": {
        "folder": "part3_halfcheetah_lr_0.0003",
        "group": "joint_lr",
    },
    "Joint LR = 0.003": {
        "folder": "part3_halfcheetah_lr_0.003",
        "group": "joint_lr",
    },

    # Actor learning rate sweep (critic LR fixed)
    "Actor LR = 0.0001": {
        "folder": "part3_halfcheetah_actor_lr_0.0001",
        "group": "actor_lr",
    },
    "Actor LR = 0.0003": {
        "folder": "part3_halfcheetah_actor_lr_0.0003",
        "group": "actor_lr",
    },
    "Actor LR = 0.003": {
        "folder": "part3_halfcheetah_actor_lr_0.003",
        "group": "actor_lr",
    },

    # Critic learning rate sweep (actor LR fixed)
    "Critic LR = 0.0001": {
        "folder": "part3_halfcheetah_critic_lr_0.0001",
        "group": "critic_lr",
    },
    "Critic LR = 0.0003": {
        "folder": "part3_halfcheetah_critic_lr_0.0003",
        "group": "critic_lr",
    },
    "Critic LR = 0.003": {
        "folder": "part3_halfcheetah_critic_lr_0.003",
        "group": "critic_lr",
    },

    # Critic aggregation
    "Aggregation: Min": {
        "folder": "part3_halfcheetah_td3_baseline",
        "group": "aggregation",
    },
    "Aggregation: Max": {
        "folder": "part3_halfcheetah_td3_max_aggregation",
        "group": "aggregation",
    },
    "Aggregation: Mean": {
        "folder": "part3_halfcheetah_td3_mean_aggregation",
        "group": "aggregation",
    },
    "Aggregation: Weighted": {
        "folder": "part3_halfcheetah_td3_weighted_aggregation",
        "group": "aggregation",
    },

    # Final combined configuration
    "Combined configuration": {
        "folder": "part3_halfcheetah_td3_mean_combined",
        "group": "combined",
    },
}


# ============================================================
# LOAD RESULTS
# ============================================================

def load_experiment(folder):
    """Load all .npy seed results from one experiment folder."""

    path = RESULTS_DIR / folder

    if not path.exists():
        print(f"Missing folder: {path}")
        return None

    files = sorted(path.rglob("*.npy"))

    if not files:
        print(f"No .npy files found in: {path}")
        return None

    arrays = []

    for file in files:
        try:
            data = np.load(file)

            # Expected shape for one seed: (201,)
            data = np.asarray(data).squeeze()

            if data.ndim != 1:
                print(f"Skipping unexpected shape: {file} {data.shape}")
                continue

            arrays.append(data)

        except Exception as error:
            print(f"Could not load {file}: {error}")

    if not arrays:
        return None

    # All seeds should have the same number of evaluation points.
    lengths = {len(array) for array in arrays}

    if len(lengths) != 1:
        print(f"Inconsistent trajectory lengths in {folder}: {lengths}")
        return None

    return np.stack(arrays)


results = {}

for name, config in EXPERIMENTS.items():
    data = load_experiment(config["folder"])

    if data is not None:
        results[name] = {
            "data": data,
            "group": config["group"],
            "mean_curve": data.mean(axis=0),
            "std_curve": data.std(axis=0),
            "final_mean": data[:, -1].mean(),
            "final_std": data[:, -1].std(),
            "seed_finals": data[:, -1],
        }

        print(
            f"{name}: {data.shape[0]} seeds, "
            f"mean={data[:, -1].mean():.2f}, "
            f"std={data[:, -1].std():.2f}"
        )


# ============================================================
# EXPORT SUMMARY TABLE
# ============================================================

summary = []

for name, result in results.items():
    summary.append({
        "Experiment": name,
        "Seeds": result["data"].shape[0],
        "Mean final reward": result["final_mean"],
        "Std final reward": result["final_std"],
        "Minimum seed reward": result["seed_finals"].min(),
        "Maximum seed reward": result["seed_finals"].max(),
    })

summary_df = pd.DataFrame(summary)
summary_df.to_csv(OUTPUT_DIR / "all_experiment_summary.csv", index=False)

print("\nSummary:")
print(summary_df.to_string(index=False))


# ============================================================
# PLOT 1: AGGREGATION LEARNING CURVES
# ============================================================

def plot_learning_curves(names, filename, title):
    plt.figure(figsize=(10, 6))

    for name in names:
        if name not in results:
            continue

        result = results[name]
        x = np.arange(len(result["mean_curve"])) * 5000

        mean = result["mean_curve"]
        std = result["std_curve"]

        plt.plot(x, mean, label=name)
        plt.fill_between(x, mean - std, mean + std, alpha=0.15)

    plt.xlabel("Environment steps")
    plt.ylabel("Evaluation return")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=300)
    plt.close()


aggregation_names = [
    "Aggregation: Min",
    "Aggregation: Max",
    "Aggregation: Mean",
    "Aggregation: Weighted",
]

plot_learning_curves(
    aggregation_names,
    "aggregation_learning_curves.png",
    "TD3: Critic Aggregation Methods",
)

plot_learning_curves(
    [
        "Aggregation: Min",
        "Aggregation: Mean",
        "Aggregation: Weighted",
        "Aggregation: Max",
        "Combined configuration",
    ],
    "main_comparison_learning_curves.png",
    "TD3: Baseline and Improved Configurations",
)


# ============================================================
# COMBINED HYPERPARAMETER LEARNING CURVES
# ============================================================

def plot_combined_learning_curves(groups, filename, title):

    fig, axes = plt.subplots(
        1, 3,
        figsize=(19, 5.5),
        sharey=True,
    )

    for ax, group in zip(axes, groups):

        group_title, experiment_names = group

        plotted = 0

        for item in experiment_names:

            # Allow custom legend labels:
            # ("Noise = 0.20", "Baseline")
            if isinstance(item, tuple):
                display_name, result_name = item
            else:
                display_name = item
                result_name = item

            if result_name not in results:
                print(f"Missing experiment: {result_name}")
                continue

            data = results[result_name]["data"]

            mean = np.nanmean(data, axis=0)
            std = np.nanstd(data, axis=0)

            x = np.arange(data.shape[1]) * 5000

            valid = np.isfinite(mean) & np.isfinite(std)

            if not valid.any():
                continue

            ax.plot(
                x[valid],
                mean[valid],
                label=display_name,
                linewidth=1.8,
            )

            ax.fill_between(
                x[valid],
                mean[valid] - std[valid],
                mean[valid] + std[valid],
                alpha=0.12,
            )

            plotted += 1

        ax.set_title(group_title)
        ax.set_xlabel("Environment steps")
        ax.grid(alpha=0.3)

        if plotted > 0:
            ax.legend(fontsize=8)

    axes[0].set_ylabel("Evaluation return")

    fig.suptitle(title, fontsize=15)

    fig.tight_layout()

    output_path = OUTPUT_DIR / filename

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {output_path.resolve()}")


# ============================================================
# FIGURE 1: GENERAL HYPERPARAMETERS
# ============================================================

plot_combined_learning_curves(
    [
        (
            "Policy Noise",
            [
                "Policy noise = 0.05",
                "Policy noise = 0.10",
                ("Policy noise = 0.20", "Baseline"),
                "Policy noise = 0.30",
                "Policy noise = 0.50",
            ],
        ),
        (
            "Policy Update Frequency",
            [
                "Policy frequency = 1",
                ("Policy frequency = 2", "Baseline"),
                "Policy frequency = 4",
            ],
        ),
        (
            "Target Noise Clipping",
            [
                "Noise clip = 0.25",
                ("Noise clip = 0.5", "Baseline"),
                "Noise clip = 0.75",
                "Noise clip = 1.00",
            ],
        ),
    ],
    "general_hyperparameter_learning_curves.png",
    "TD3: Hyperparameter Sensitivity",
)


# ============================================================
# FIGURE 2: LEARNING RATE EXPERIMENTS
# ============================================================

plot_combined_learning_curves(
    [
        (
            "Joint Actor and Critic LR",
            [
                "Joint LR = 0.0001",
                "Joint LR = 0.0003",
                ("Joint LR = 0.001", "Baseline"),
                "Joint LR = 0.003",
            ],
        ),
        (
            "Actor Learning Rate",
            [
                "Actor LR = 0.0001",
                "Actor LR = 0.0003",
                ("Actor LR = 0.001", "Baseline"),
                "Actor LR = 0.003",
            ],
        ),
        (
            "Critic Learning Rate",
            [
                "Critic LR = 0.0001",
                "Critic LR = 0.0003",
                ("Critic LR = 0.001", "Baseline"),
                "Critic LR = 0.003",
            ],
        ),
    ],
    "learning_rate_learning_curves.png",
    "TD3: Learning Rate Sensitivity",
)



# ============================================================
# PLOT 2: HYPERPARAMETER SENSITIVITY
# ============================================================

def plot_sensitivity(names, filename, title):
    available = [name for name in names if name in results]

    if not available:
        print(f"No data available for {title}")
        return

    means = [results[name]["final_mean"] for name in available]
    stds = [results[name]["final_std"] for name in available]

    plt.figure(figsize=(9, 5))
    plt.errorbar(
        available,
        means,
        yerr=stds,
        fmt="o",
        capsize=5,
    )

    plt.ylabel("Final evaluation return")
    plt.title(title)
    plt.xticks(rotation=30, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=300)
    plt.close()


sensitivity_groups = {
    "policy_noise": (
        [
            "Policy noise = 0.05",
            "Policy noise = 0.10",
            "Baseline",
            "Policy noise = 0.30",
            "Policy noise = 0.50",
        ],
        "policy_noise_sensitivity.png",
        "Policy Noise Sensitivity",
    ),
    "policy_freq": (
        [
            "Policy frequency = 1",
            "Baseline",
            "Policy frequency = 4",
        ],
        "policy_freq_sensitivity.png",
        "Policy Update Frequency Sensitivity",
    ),
    "noise_clip": (
        [
            "Noise clip = 0.25",
            "Baseline",
            "Noise clip = 0.75",
            "Noise clip = 1.00",
        ],
        "noise_clip_sensitivity.png",
        "Target Noise Clipping Sensitivity",
    ),
    "joint_lr": (
        [
            "Joint LR = 0.0001",
            "Joint LR = 0.0003",
            "Baseline",
            "Joint LR = 0.003",
        ],
        "joint_lr_sensitivity.png",
        "Joint Actor and Critic Learning Rate Sensitivity",
    ),
    "actor_lr": (
        [
            "Actor LR = 0.0001",
            "Actor LR = 0.0003",
            "Baseline",
            "Actor LR = 0.003",
        ],
        "actor_lr_sensitivity.png",
        "Actor Learning Rate Sensitivity",
    ),
    "critic_lr": (
        [
            "Critic LR = 0.0001",
            "Critic LR = 0.0003",
            "Baseline",
            "Critic LR = 0.003",
        ],
        "critic_lr_sensitivity.png",
        "Critic Learning Rate Sensitivity",
    ),
}

for _, (names, filename, title) in sensitivity_groups.items():
    plot_sensitivity(names, filename, title)


# ============================================================
# PLOT 3: AGGREGATION FINAL PERFORMANCE
# ============================================================

available = [name for name in aggregation_names if name in results]

if available:
    means = [results[name]["final_mean"] for name in available]
    stds = [results[name]["final_std"] for name in available]

    plt.figure(figsize=(8, 5))
    plt.bar(available, means)
    plt.errorbar(
        available,
        means,
        yerr=stds,
        fmt="none",
        capsize=5,
    )

    plt.ylabel("Final evaluation return")
    plt.title("Final Performance by Critic Aggregation")
    plt.xticks(rotation=20, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "aggregation_final_performance.png", dpi=300)
    plt.close()


# ============================================================
# PLOT 4: BASELINE VS COMBINED CONFIGURATION
# ============================================================

comparison_names = ["Baseline", "Combined configuration"]
available = [name for name in comparison_names if name in results]

if len(available) == 2:
    plt.figure(figsize=(8, 5))

    means = [results[name]["final_mean"] for name in available]
    stds = [results[name]["final_std"] for name in available]

    plt.bar(available, means)
    plt.errorbar(
        available,
        means,
        yerr=stds,
        fmt="none",
        capsize=5,
    )

    plt.ylabel("Final evaluation return")
    plt.title("Baseline vs Combined Configuration")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "baseline_vs_combined.png", dpi=300)
    plt.close()


# ============================================================
# PLOT 5: PER-SEED RESULTS
# ============================================================

seed_names = [
    "Baseline",
    "Aggregation: Min",
    "Aggregation: Max",
    "Aggregation: Mean",
    "Aggregation: Weighted",
    "Combined configuration",
]

available = [name for name in seed_names if name in results]

if available:
    plt.figure(figsize=(11, 6))

    for name in available:
        values = results[name]["seed_finals"]
        plt.plot(
            np.arange(len(values)),
            values,
            marker="o",
            label=name,
        )

    plt.xlabel("Seed index")
    plt.ylabel("Final evaluation return")
    plt.title("Final Performance Across Random Seeds")
    plt.xticks(range(10))
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "per_seed_comparison.png", dpi=300)
    plt.close()


# ============================================================
# EXPORT PER-SEED RESULTS
# ============================================================

seed_data = {}

for name, result in results.items():
    seed_data[name] = result["seed_finals"]

seed_df = pd.DataFrame(seed_data)
seed_df.index.name = "Seed index"
seed_df.to_csv(OUTPUT_DIR / "per_seed_results.csv")


print(f"\nAll plots and CSV files saved to: {OUTPUT_DIR.resolve()}")
