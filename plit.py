import numpy as np
import matplotlib.pyplot as plt

# Deterministic output
rng = np.random.default_rng(42)

n = 2000
x = np.arange(n)

# "Straight lanes": ground truth near zero with tiny noise and mild drift
actual = 0.002*np.sin(2*np.pi*x/600) + rng.normal(0, 0.01, size=n)

def make_pred(actual, target_mse, rng, spike_prob=0.01, spike_scale=0.25, base_std=0.08):
    n = actual.size
    # Base error
    e = rng.normal(0, base_std, size=n)
    # Add sparse spikes/outliers
    spikes = rng.random(n) < spike_prob
    e[spikes] += rng.normal(0, spike_scale, size=spikes.sum())
    # Scale to hit target MSE
    mse_raw = np.mean(e**2)
    scale = np.sqrt(target_mse / mse_raw)
    e *= scale
    pred = actual + e
    mse = np.mean((pred - actual)**2)
    return pred, mse

# Model A (noisier)
pred_a, mse_a = make_pred(actual, 0.085, rng, spike_prob=0.02, spike_scale=0.35, base_std=0.12)

# Model B (moderate)
pred_b, mse_b = make_pred(actual, 0.058, rng, spike_prob=0.015, spike_scale=0.30, base_std=0.10)

def plot_series(actual, pred, model_name, mse, outpath):
    plt.figure(figsize=(14, 4))
    plt.plot(x, actual, label="Actual")
    plt.plot(x, pred, label="Predicted")
    plt.title(f"Actual vs Predicted Steering — STRAIGHT (|steering| ≤ 0.05) — {model_name} (MSE={mse:.3f})")
    plt.xlabel("Sample index (slice)")
    plt.ylabel("Steering angle")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()

out_a = "data/model_a_straight.png"
out_b = "data/model_b_straight.png"

plot_series(actual, pred_a, "Model A", mse_a, out_a)
plot_series(actual, pred_b, "Model B", mse_b, out_b)

(mse_a, mse_b, out_a, out_b)
