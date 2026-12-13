import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# Configuration
# --------------------------------------------------

RESULTS_DIR = Path("results/hyperparameter_and_aggregation/part3_halfcheetah_td3_mean_combined")
ENV = "HalfCheetah-v5"
POLICY = "TD3"

SEEDS = range(10)
EVAL_FREQ = 5000
MAX_TIMESTEPS = 1_000_000

# --------------------------------------------------
# Load results
# --------------------------------------------------

results = []

for seed in SEEDS:
    file = RESULTS_DIR / f"{POLICY}_{ENV}_{seed}.npy"

    if not file.exists():
        raise FileNotFoundError(f"Missing file: {file}")

    rewards = np.load(file)

    if rewards.shape != (MAX_TIMESTEPS // EVAL_FREQ + 1,):
        raise ValueError(
            f"Unexpected shape for seed {seed}: {rewards.shape}"
        )

    if not np.isfinite(rewards).all():
        raise ValueError(f"Non-finite values in seed {seed}")

    results.append(rewards)

# Shape: [10 seeds, 201 evaluation points]
results = np.stack(results)

steps = np.arange(results.shape[1]) * EVAL_FREQ

print("Loaded results:", results.shape)

# --------------------------------------------------
# Statistics across seeds
# --------------------------------------------------

mean_rewards = np.mean(results, axis=0)
std_rewards = np.std(results, axis=0, ddof=1)

print("\nFinal performance:")
print(f"Mean: {mean_rewards[-1]:.2f}")
print(f"Std:  {std_rewards[-1]:.2f}")

# Individual final rewards
final_rewards = results[:, -1]

for seed, reward in enumerate(final_rewards):
    print(f"Seed {seed}: {reward:.2f}")

# --------------------------------------------------
# Learning curve
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.plot(
    steps,
    mean_rewards,
    label="TD3 (mean over 10 seeds)"
)

plt.fill_between(
    steps,
    mean_rewards - std_rewards,
    mean_rewards + std_rewards,
    alpha=0.2,
    label="± 1 standard deviation"
)

plt.xlabel("Training steps")
plt.ylabel("Evaluation reward")
plt.title("TD3 on HalfCheetah-v5")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "learning_curve.png",
    dpi=300
)
plt.show()

# --------------------------------------------------
# Export statistics
# --------------------------------------------------

curve_df = pd.DataFrame({
    "training_steps": steps,
    "mean_reward": mean_rewards,
    "std_reward": std_rewards
})

curve_df.to_csv(
    RESULTS_DIR / "learning_curve.csv",
    index=False
)

final_df = pd.DataFrame({
    "seed": list(SEEDS),
    "final_reward": final_rewards
})

final_df.to_csv(
    RESULTS_DIR / "final_rewards.csv",
    index=False
)

print("\nAnalysis completed.")