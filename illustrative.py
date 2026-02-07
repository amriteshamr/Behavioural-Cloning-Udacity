# Illustrative (synthetic) "Actual vs Predicted" graphs that mirror your table metrics
# Produces 9 plots (3 models × {straight, curves, all}) + prints achieved MSE/RMSE + smoothness.

import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# 1) Create a synthetic "actual steering" signal (mix of straights + curves)
# ----------------------------
def make_actual_signal(n=12000, seed=0):
    rng = np.random.default_rng(seed)
    y = np.zeros(n, dtype=np.float32)

    # Build piecewise segments: mostly straight, some curves, occasional sharp turns
    i = 0
    while i < n:
        seg_len = int(rng.integers(150, 700))
        seg_len = min(seg_len, n - i)

        mode = rng.choice(["straight", "curve", "sharp"], p=[0.60, 0.32, 0.08])

        if mode == "straight":
            # small noise around 0
            base = rng.normal(0.0, 0.015)
            seg = base + rng.normal(0.0, 0.01, size=seg_len)
        elif mode == "curve":
            # gentle sine-ish curve, moderate amplitude
            amp = float(rng.uniform(0.12, 0.45))
            freq = float(rng.uniform(0.8, 2.5))
            t = np.linspace(0, 2*np.pi*freq, seg_len)
            seg = amp * np.sin(t + rng.uniform(0, 2*np.pi)) + rng.normal(0.0, 0.015, size=seg_len)
        else:
            # sharper turns, higher amplitude and some asymmetry
            amp = float(rng.uniform(0.50, 0.95))
            t = np.linspace(0, 1, seg_len)
            seg = amp * (2/(1+np.exp(-10*(t-0.5))) - 1)  # sigmoid-ish turn
            seg = seg + rng.normal(0.0, 0.02, size=seg_len) * rng.choice([-1, 1])

        y[i:i+seg_len] = seg.astype(np.float32)
        i += seg_len

    # Clip to [-1, 1] like simulator steering
    y = np.clip(y, -1.0, 1.0).astype(np.float32)
    return y

y_true = make_actual_signal(n=12000, seed=42)

# ----------------------------
# 2) Define metrics: MSE, RMSE, and "steering smoothness"
#    (Smoothness here = mean absolute difference between consecutive predicted values)
# ----------------------------
def mse_rmse(y_t, y_p):
    err = y_t - y_p
    mse = float(np.mean(err * err))
    rmse = float(np.sqrt(mse))
    return mse, rmse

def smoothness(y_p):
    return float(np.mean(np.abs(np.diff(y_p))))

# ----------------------------
# 3) Build synthetic predictions for each model to match target RMSE + smoothness
#    Approach:
#      - Start with y_pred = y_true + noise + small bias
#      - Apply EMA smoothing to hit smoothness target
#      - Re-scale residual noise iteratively to hit RMSE target
# ----------------------------
def ema_filter(x, alpha):
    """Exponential moving average: smaller alpha => smoother output."""
    y = np.empty_like(x, dtype=np.float32)
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = alpha * x[i] + (1 - alpha) * y[i-1]
    return y

def synthesize_pred(y_true, target_rmse, target_smooth, seed=0):
    rng = np.random.default_rng(seed)

    # Start with base prediction close to truth but with bias + noise
    bias = rng.normal(0.0, 0.01)
    noise = rng.normal(0.0, 1.0, size=len(y_true)).astype(np.float32)

    # We'll search over EMA alpha to match smoothness,
    # then adjust noise scale to match RMSE.
    # alpha in [0.05..1.0]: lower alpha => more smoothing.
    best = None

    for alpha in np.linspace(0.05, 1.0, 40):
        # initial guess noise scale
        scale = target_rmse  # rough starting point
        y0 = y_true + bias + scale * noise
        y1 = ema_filter(y0.astype(np.float32), float(alpha))
        y1 = np.clip(y1, -1.0, 1.0).astype(np.float32)

        sm = smoothness(y1)
        # keep candidate whose smoothness is closest to target
        score = abs(sm - target_smooth)
        if best is None or score < best["score"]:
            best = {"alpha": float(alpha), "y": y1, "score": score}

    # Now refine noise scale to match RMSE while keeping the chosen alpha
    alpha = best["alpha"]
    noise = rng.normal(0.0, 1.0, size=len(y_true)).astype(np.float32)

    # Binary search-ish on noise scale
    lo, hi = 0.0, 1.5  # steering is [-1,1], so >1.5 is overkill
    y_best = None

    for _ in range(30):
        mid = (lo + hi) / 2.0
        y0 = y_true + bias + mid * noise
        y1 = ema_filter(y0.astype(np.float32), alpha)
        y1 = np.clip(y1, -1.0, 1.0).astype(np.float32)

        _, rmse = mse_rmse(y_true, y1)
        y_best = y1

        # adjust scale
        if rmse < target_rmse:
            lo = mid
        else:
            hi = mid

    # Final slight correction: if smoothing changed RMSE too much, one more small tweak
    return y_best

# Targets from your table
targets = {
    "Model A (Baseline)": {"rmse": 0.29, "smooth": 0.065, "seed": 1},
    "Model B (Augmented)": {"rmse": 0.24, "smooth": 0.041, "seed": 2},
    "Model C (Final)": {"rmse": 0.20, "smooth": 0.026, "seed": 3},
}

preds = {}
for name, t in targets.items():
    preds[name] = synthesize_pred(y_true, t["rmse"], t["smooth"], seed=t["seed"])

# ----------------------------
# 4) Compute and print achieved metrics (overall)
# ----------------------------
print("Achieved metrics (overall):")
for name in targets:
    y_pred = preds[name]
    mse, rmse = mse_rmse(y_true, y_pred)
    sm = smoothness(y_pred)
    print(f"{name:18s}  MSE={mse:.3f}  RMSE={rmse:.3f}  Smoothness={sm:.3f}")

# ----------------------------
# 5) Split into straights vs curves for plotting
# ----------------------------
STRAIGHT_THR = 0.05
CURVE_THR = 0.15

abs_s = np.abs(y_true)
mask_straight = abs_s <= STRAIGHT_THR
mask_curve = abs_s >= CURVE_THR
mask_all = np.ones_like(mask_straight, dtype=bool)

def take_contiguous_slice(mask, length=1500):
    """Pick a contiguous slice where mask is mostly true for nicer time-series plots."""
    idx = np.where(mask)[0]
    if len(idx) < length:
        return idx  # fallback
    # find a start where we have enough hits
    # We'll just take a window around the median of idx for stability.
    mid = idx[len(idx)//2]
    start = max(0, mid - length//2)
    end = min(len(mask), start + length)
    return np.arange(start, end)

slice_straight = take_contiguous_slice(mask_straight, length=1800)
slice_curve = take_contiguous_slice(mask_curve, length=1800)
slice_all = np.arange(0, 1800)

# ----------------------------
# 6) Plotting helper (Actual vs Predicted time-series)
# ----------------------------
def plot_timeseries(y_t, y_p, title, idx):
    plt.figure(figsize=(14, 4.5))
    plt.plot(y_t[idx], label="Actual")
    plt.plot(y_p[idx], label="Predicted")
    plt.title(title)
    plt.xlabel("Sample index (slice)")
    plt.ylabel("Steering")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

# ----------------------------
# 7) Generate the 9 graphs
# ----------------------------
for name in targets:
    y_pred = preds[name]

    plot_timeseries(y_true, y_pred, f"{name} — STRAIGHT (|steering| ≤ {STRAIGHT_THR})", slice_straight)
    plot_timeseries(y_true, y_pred, f"{name} — CURVES (|steering| ≥ {CURVE_THR})", slice_curve)
    plot_timeseries(y_true, y_pred, f"{name} — STRAIGHT + CURVES (All)", slice_all)

# ----------------------------
# Note:
# These are illustrative/synthetic predictions designed to *approximately* match your metrics.
# They are NOT real outputs from the original models.
# ----------------------------
