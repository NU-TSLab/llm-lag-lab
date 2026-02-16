# hindokasika_gmm.py
from sqlalchemy import create_engine
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture

ENGINE_URI = "postgresql://postgres:uytrewq@localhost:5432/ragdb"

def log_component_pdf(x, mean, var, weight):
    """weighted 1D normal pdf"""
    # avoid zero variance
    var = max(var, 1e-8)
    coef = weight / np.sqrt(2 * np.pi * var)
    return coef * np.exp(-0.5 * (x - mean) ** 2 / var)

def find_boundaries_1d_gmm(means, vars_, weights, x_min, x_max, grid_n=20000):
    """
    Find boundary points where the most likely component changes.
    We approximate by evaluating weighted pdfs on a dense grid.
    """
    xs = np.linspace(x_min, x_max, grid_n)
    pdfs = np.vstack([log_component_pdf(xs, m, v, w) for m, v, w in zip(means, vars_, weights)])
    winners = np.argmax(pdfs, axis=0)

    boundaries = []
    for i in range(1, len(xs)):
        if winners[i] != winners[i - 1]:
            # boundary between xs[i-1] and xs[i]
            boundaries.append((xs[i - 1] + xs[i]) / 2)

    # de-duplicate close boundaries
    boundaries_sorted = []
    for b in boundaries:
        if not boundaries_sorted or abs(b - boundaries_sorted[-1]) > 1e-3:
            boundaries_sorted.append(b)
    return boundaries_sorted

def main():
    engine = create_engine(ENGINE_URI)

    df = pd.read_sql("SELECT term, frequency FROM technical_terms", engine)
    df["logf"] = np.log(df["frequency"] + 1)

    X = df[["logf"]].to_numpy()

    # Fit 3-component GMM
    gmm = GaussianMixture(n_components=3, random_state=0)
    gmm.fit(X)

    means = gmm.means_.flatten()
    vars_ = gmm.covariances_.flatten()  # 1D so shape is (k, )
    weights = gmm.weights_.flatten()

    # Sort components by mean (low -> high) for readability
    order = np.argsort(means)
    means = means[order]
    vars_ = vars_[order]
    weights = weights[order]

    # Boundaries on a dense grid
    x_min = df["logf"].min()
    x_max = df["logf"].max()
    boundaries = find_boundaries_1d_gmm(means, vars_, weights, x_min, x_max)

    # Also compute 33%/66% quantiles for comparison
    q33, q66 = np.quantile(df["logf"], [0.33, 0.66])

    # Current fixed thresholds (freq=3,10) on log-scale
    t3 = np.log(4)   # log(3+1)
    t10 = np.log(11) # log(10+1)

    # Plot
    plt.figure(figsize=(10, 6))
    plt.hist(df["logf"], bins=50)

    # GMM boundaries
    for i, b in enumerate(boundaries, start=1):
        plt.axvline(b, linestyle="-", label=f"GMM boundary {i}: {b:.3f}")

    # Quantiles
    plt.axvline(q33, linestyle=":", label=f"quantile 33%: {q33:.3f}")
    plt.axvline(q66, linestyle=":", label=f"quantile 66%: {q66:.3f}")

    # Fixed thresholds
    plt.axvline(t3, linestyle="--", label=f"fixed freq=3: {t3:.3f}")
    plt.axvline(t10, linestyle="--", label=f"fixed freq=10: {t10:.3f}")

    plt.xlabel("log(frequency + 1)")
    plt.ylabel("count")
    plt.title("GMM boundaries vs quantiles vs fixed thresholds (log-frequency)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("freq_gmm_boundaries.png")
    plt.close()

    # Print summary (and approximate freq at boundaries)
    print("Saved: freq_gmm_boundaries.png")
    print("GMM components (sorted by mean):")
    for m, v, w in zip(means, vars_, weights):
        print(f"  mean={m:.4f}, std={np.sqrt(v):.4f}, weight={w:.4f}")

    print("GMM boundaries (log-scale):", [round(b, 4) for b in boundaries])
    for b in boundaries:
        print(f"  boundary log={b:.4f}  -> approx freq ~= exp(b)-1 = {np.exp(b)-1:.2f}")

    print(f"quantile 33% log={q33:.4f} -> approx freq {np.exp(q33)-1:.2f}")
    print(f"quantile 66% log={q66:.4f} -> approx freq {np.exp(q66)-1:.2f}")
    print(f"fixed freq=3  log={t3:.4f}")
    print(f"fixed freq=10 log={t10:.4f}")

    # --- Bonus: terms near each GMM boundary (for sanity check) ---
    # Define a small window around each boundary in log-space
    window = 0.03  # adjust if too few/many
    for b in boundaries:
        near = df[(df["logf"] >= b - window) & (df["logf"] <= b + window)].copy()
        near["dist"] = (near["logf"] - b).abs()
        near = near.sort_values(["dist", "frequency"], ascending=[True, False]).head(20)
        print(f"\n[Terms near boundary log={b:.4f} (window ±{window})]")
        for _, r in near.iterrows():
            print(f"  freq={int(r['frequency']):4d}  log={r['logf']:.4f}  term={r['term']}")

if __name__ == "__main__":
    main()
