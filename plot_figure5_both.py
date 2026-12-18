# specifically to recreate figure 5 with current and deprecated TD3 data
from math import ceil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ENV_ORDER = [
    "Ant",
    "HalfCheetah",
    "Hopper",
    "InvertedDoublePendulum",
    "InvertedPendulum",
    "Reacher",
    "Walker",
]


def _load_curve_statistics(env_dir):
    files = sorted(env_dir.glob("TD3_*.npy"))
    if not files:
        raise FileNotFoundError(f"No TD3 .npy files found in: {env_dir}")

    runs = []
    for path in files:
        curve = np.load(path, allow_pickle=False)
        if curve.ndim != 1 or len(curve) < 2:
            raise ValueError(
                f"Expected {path} to contain an initial evaluation and at "
                f"least one periodic evaluation; got {curve.shape}"
            )
        runs.append(curve[1:])

    run_lengths = {len(run) for run in runs}
    if len(run_lengths) != 1:
        raise ValueError(
            f"Learning curves in {env_dir} have different evaluation counts: "
            f"{sorted(run_lengths)}"
        )

    runs = np.stack(runs)
    return runs.mean(axis=0), runs.std(axis=0)


def plot_figure5(
    learning_curves_dir=None,
    deprecated_learning_curves_dir=None,
    output_path=None,
    show=True,
    eval_freq=5_000,
):
    root = (
        Path(learning_curves_dir)
        if learning_curves_dir
        else Path(__file__).resolve().parent / "learning_curves"
    )
    deprecated_root = (
        Path(deprecated_learning_curves_dir)
        if deprecated_learning_curves_dir
        else Path(
            r"C:\Users\Florian\Downloads\TD3-master\TD3-master"
            r"\learning_curves_original"
        )
    )

    if not root.is_dir():
        raise FileNotFoundError(f"Learning-curves directory not found: {root}")
    if not deprecated_root.is_dir():
        raise FileNotFoundError(
            f"Deprecated learning-curves directory not found: {deprecated_root}"
        )

    env_dirs = [root / name for name in ENV_ORDER if (root / name).is_dir()]
    if not env_dirs:
        raise FileNotFoundError(f"No environment folders found in: {root}")

    columns = 3
    rows = ceil(len(env_dirs) / columns)
    fig, axes = plt.subplots(
        rows, columns, figsize=(4.5 * columns, 3.2 * rows), squeeze=False
    )
    if eval_freq < 1:
        raise ValueError("eval_freq must be at least 1")

    for ax, env_dir in zip(axes.flat, env_dirs):
        deprecated_env_dir = deprecated_root / env_dir.name
        if not deprecated_env_dir.is_dir():
            raise FileNotFoundError(
                f"Deprecated environment folder not found: {deprecated_env_dir}"
            )

        mean, std = _load_curve_statistics(env_dir)
        deprecated_mean, deprecated_std = _load_curve_statistics(
            deprecated_env_dir
        )

        title = "Walker2d" if env_dir.name == "Walker" else env_dir.name
        max_mean_index = np.argmax(mean)
        deprecated_max_mean_index = np.argmax(deprecated_mean)
        print(
            f"{title} TD3: maximum average return = {mean[max_mean_index]:.2f}, "
            f"standard deviation = {std[max_mean_index]:.2f}"
        )
        print(
            f"{title} TD3 (deprecated): maximum average return = "
            f"{deprecated_mean[deprecated_max_mean_index]:.2f}, "
            f"standard deviation = "
            f"{deprecated_std[deprecated_max_mean_index]:.2f}"
        )

        timesteps = np.arange(1, len(mean) + 1) * eval_freq
        deprecated_timesteps = (
            np.arange(1, len(deprecated_mean) + 1) * eval_freq
        )
        ax.plot(timesteps, mean, color="orange", label="TD3")
        ax.fill_between(
            timesteps, mean - std, mean + std, color="orange", alpha=0.2
        )
        ax.plot(
            deprecated_timesteps,
            deprecated_mean,
            color="blue",
            label="TD3 (deprecated)",
        )
        ax.fill_between(
            deprecated_timesteps,
            deprecated_mean - deprecated_std,
            deprecated_mean + deprecated_std,
            color="blue",
            alpha=0.2,
        )
        ax.set_title(title)
        ax.set_xlabel("Timesteps")
        ax.set_ylabel("Average return")
        ax.ticklabel_format(axis="x", style="sci", scilimits=(6, 6))
        ax.grid(True, alpha=0.25)
        ax.legend()

    for ax in axes.flat[len(env_dirs):]:
        ax.set_visible(False)

    fig.tight_layout()
    if output_path is None:
        output_path = root.parent / "figure5_both.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    return fig, axes


if __name__ == "__main__":
    plot_figure5()
