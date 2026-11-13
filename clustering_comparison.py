"""
MATH 6310: Mathematics of Data Science
Comparing K-means, Spectral Clustering, and Hierarchical Clustering

Methods (exactly three):
  1. K-means                      (Lloyd's algorithm, n_init = 10)
  2. Spectral clustering          (k-NN affinity graph, normalized Laplacian
                                   embedding, then k-means; von Luxburg 2007)
  3. Hierarchical clustering      (agglomerative, Ward linkage)

Data:
  Synthetic: Gaussian blobs, two moons, concentric circles,
             overlapping blobs + noise
  Real:      Iris, Wine, Digits (scikit-learn); scaling study on two moons

Evaluation: Adjusted Rand Index (ARI) against the reference labels, plus
runtime. Reference labels are NEVER used by the clustering itself.

Usage:
    python math6310_clustering_comparison.py [output_dir] [--openml]

Requires: numpy pandas matplotlib scipy scikit-learn
"""

import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.datasets import (
    load_digits,
    load_iris,
    load_wine,
    make_blobs,
    make_circles,
    make_moons,
)
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

args = [a for a in sys.argv[1:] if not a.startswith("--")]
OUTPUT_DIR = Path(args[0] if args else "clustering_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_SEEDS = 10  # data-generation seeds for the robustness table
N_NEIGHBORS = 12  # k of the k-NN similarity graph used by spectral clustering
METHODS = ["K-means", "Spectral clustering", "Hierarchical (Ward)"]


def cluster_data(X, n_clusters, random_state=RANDOM_STATE):
    """Fit the three methods on X; return {method: labels} and {method: seconds}."""
    estimators = {
        "K-means": KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state),
        "Spectral clustering": SpectralClustering(
            n_clusters=n_clusters,
            affinity="nearest_neighbors",
            n_neighbors=min(N_NEIGHBORS, len(X) - 1),
            assign_labels="kmeans",
            random_state=random_state,
        ),
        "Hierarchical (Ward)": AgglomerativeClustering(
            n_clusters=n_clusters, linkage="ward"
        ),
    }
    labels, runtimes = {}, {}
    for name, est in estimators.items():
        t0 = time.perf_counter()
        labels[name] = est.fit_predict(X)
        runtimes[name] = time.perf_counter() - t0
    return labels, runtimes


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------
def make_synthetic_datasets(seed=RANDOM_STATE):
    """Four 2-D datasets with known reference labels: name -> (X, y, k)."""
    datasets = {}

    X, y = make_blobs(
        n_samples=500, centers=[(-2, -2), (2, 2)], cluster_std=0.8, random_state=seed
    )
    datasets["Gaussian blobs"] = (X, y, 2)

    X, y = make_moons(n_samples=500, noise=0.08, random_state=seed)
    datasets["Two moons"] = (X, y, 2)

    X, y = make_circles(n_samples=500, factor=0.45, noise=0.06, random_state=seed)
    datasets["Concentric circles"] = (X, y, 2)

    # Overlapping groups plus 60 uniform noise points. The noise points get
    # the label of the nearer group centre (not a random label) so the
    # reference partition is meaningful.
    centers = np.array([(-0.7, 0.0), (0.7, 0.0)])
    Xg, yg = make_blobs(
        n_samples=440, centers=centers, cluster_std=1.25, random_state=seed
    )
    rng = np.random.default_rng(seed)
    Xn = rng.uniform(-4.5, 4.5, size=(60, 2))
    yn = np.argmin(((Xn[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
    datasets["Overlapping blobs + noise"] = (
        np.vstack([Xg, Xn]),
        np.concatenate([yg, yn]),
        2,
    )
    return datasets


def run_synthetic():
    datasets = make_synthetic_datasets()
    rows = []
    fig, axes = plt.subplots(
        len(datasets), 1 + len(METHODS), figsize=(14, 3.3 * len(datasets))
    )
    for r, (name, (X, y, k)) in enumerate(datasets.items()):
        Xs = StandardScaler().fit_transform(X)
        labels, runtimes = cluster_data(Xs, k)

        axes[r, 0].scatter(X[:, 0], X[:, 1], c=y, s=14, cmap="viridis")
        axes[r, 0].set_title(f"{name}\nreference labels", fontsize=10)
        for c, m in enumerate(METHODS, start=1):
            ari = adjusted_rand_score(y, labels[m])
            axes[r, c].scatter(X[:, 0], X[:, 1], c=labels[m], s=14, cmap="viridis")
            axes[r, c].set_title(f"{m}\nARI = {ari:.3f}", fontsize=10)
            rows.append(
                {
                    "Dataset": name,
                    "Method": m,
                    "ARI": ari,
                    "Runtime_seconds": runtimes[m],
                    "n": len(X),
                    "features": X.shape[1],
                }
            )
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig_synthetic_clusterings.png", dpi=170)
    plt.close(fig)
    return pd.DataFrame(rows)


def run_synthetic_seeds():
    """Mean and std of ARI over N_SEEDS independently generated datasets."""
    rows = []
    for seed in range(N_SEEDS):
        for name, (X, y, k) in make_synthetic_datasets(seed).items():
            Xs = StandardScaler().fit_transform(X)
            labels, _ = cluster_data(Xs, k, random_state=seed)
            for m in METHODS:
                rows.append(
                    {
                        "Dataset": name,
                        "Method": m,
                        "Seed": seed,
                        "ARI": adjusted_rand_score(y, labels[m]),
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------
def run_real_dataset(name, loader):
    bunch = loader()
    X, y = bunch.data, bunch.target
    k = len(np.unique(y))
    Xs = StandardScaler().fit_transform(X)
    labels, runtimes = cluster_data(Xs, k)

    rows = [
        {
            "Dataset": name,
            "Method": m,
            "ARI": adjusted_rand_score(y, labels[m]),
            "Runtime_seconds": runtimes[m],
            "n": X.shape[0],
            "features": X.shape[1],
        }
        for m in METHODS
    ]

    # PCA is for display only; clustering used all standardized features.
    Z = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(Xs)
    fig, axes = plt.subplots(1, 1 + len(METHODS), figsize=(14, 3.6))
    axes[0].scatter(Z[:, 0], Z[:, 1], c=y, s=18, cmap="viridis")
    axes[0].set_title(f"{name}\nreference labels", fontsize=10)
    for c, m in enumerate(METHODS, start=1):
        ari = adjusted_rand_score(y, labels[m])
        axes[c].scatter(Z[:, 0], Z[:, 1], c=labels[m], s=18, cmap="viridis")
        axes[c].set_title(f"{m}\nARI = {ari:.3f}", fontsize=10)
    for ax in axes:
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"fig_{name.lower()}_clusterings.png", dpi=170)
    plt.close(fig)
    return pd.DataFrame(rows)


def run_real():
    return pd.concat(
        [
            run_real_dataset("Iris", load_iris),
            run_real_dataset("Wine", load_wine),
            run_real_dataset("Digits", load_digits),  # 1,797 x 64, 10 classes
        ],
        ignore_index=True,
    )


def run_digits_seeds():
    """Digits: ARI over N_SEEDS random_states (affects K-means and spectral only)."""
    X, y = load_digits(return_X_y=True)
    Xs = StandardScaler().fit_transform(X)
    rows = []
    for seed in range(N_SEEDS):
        labels, _ = cluster_data(Xs, 10, random_state=seed)
        for m in METHODS:
            rows.append({"Method": m, "Seed": seed, "ARI": adjusted_rand_score(y, labels[m])})
    return pd.DataFrame(rows)


def run_scaling(sizes=(1000, 2000, 5000, 10000, 20000)):
    """Accuracy and runtime on two moons as n grows (scikit-learn generator)."""
    rows = []
    for n in sizes:
        X, y = make_moons(n_samples=n, noise=0.08, random_state=RANDOM_STATE)
        Xs = StandardScaler().fit_transform(X)
        labels, runtimes = cluster_data(Xs, 2)
        for m in METHODS:
            rows.append(
                {
                    "n": n,
                    "Method": m,
                    "ARI": adjusted_rand_score(y, labels[m]),
                    "Runtime_seconds": runtimes[m],
                }
            )
        print(f"  n = {n} done")
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "scaling_two_moons.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for m in METHODS:
        d = df[df["Method"] == m]
        axes[0].plot(d["n"], d["Runtime_seconds"], marker="o", label=m)
        axes[1].plot(d["n"], d["ARI"], marker="o", label=m)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Number of points n")
    axes[0].set_ylabel("Runtime (seconds)")
    axes[0].set_title("Runtime versus n (two moons)")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Number of points n")
    axes[1].set_ylabel("Adjusted Rand Index")
    axes[1].set_title("ARI versus n (two moons)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig_scaling_two_moons.png", dpi=170)
    plt.close(fig)
    return df


def run_openml_subsample(data_id="mnist_784", n=10000, n_pca=50):
    """OPTIONAL: a large downloaded dataset (default MNIST, 70,000 x 784).

    Needs internet access (fetch_openml), so it is only run with the flag
    --openml. A random subsample of n points is clustered after PCA to
    n_pca dimensions, because Ward and spectral clustering do not scale to
    all 70,000 points.
    """
    from sklearn.datasets import fetch_openml

    bunch = fetch_openml(data_id, version=1, as_frame=False, parser="auto")
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(bunch.data), size=n, replace=False)
    X = bunch.data[idx].astype(float)
    y = bunch.target[idx].astype(int)
    k = len(np.unique(y))
    Xs = StandardScaler().fit_transform(X)
    Xs = PCA(n_components=n_pca, random_state=RANDOM_STATE).fit_transform(Xs)
    labels, runtimes = cluster_data(Xs, k)
    rows = [
        {"Dataset": f"{data_id} (n={n})", "Method": m,
         "ARI": adjusted_rand_score(y, labels[m]),
         "Runtime_seconds": runtimes[m], "n": n, "features": n_pca}
        for m in METHODS
    ]
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / f"{data_id}_results.csv", index=False)
    return df


# ---------------------------------------------------------------------------
def ari_bar_chart(results, title, filename):
    piv = results.pivot(index="Dataset", columns="Method", values="ARI")
    piv = piv.loc[results["Dataset"].unique(), METHODS]
    ax = piv.plot(kind="bar", figsize=(10, 4.8), width=0.8)
    ax.set_ylabel("Adjusted Rand Index")
    ax.set_xlabel("")
    ax.set_ylim(min(-0.05, piv.values.min() - 0.05), 1.05)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_title(title)
    ax.legend(title="Method", loc="lower left", fontsize=8)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=170)
    plt.close()


def plot_ward_dendrograms():
    """Truncated Ward dendrograms for Iris and two moons, cut at k clusters.

    The tree is built from the same AgglomerativeClustering model used in the
    comparison (distance_threshold=0 keeps every merge); scipy only draws it.
    """
    from scipy.cluster.hierarchy import dendrogram

    def linkage_from_model(model):
        n = len(model.labels_)
        counts = np.zeros(model.children_.shape[0])
        for i, (a, b) in enumerate(model.children_):
            counts[i] = sum(1 if c < n else counts[c - n] for c in (a, b))
        return np.column_stack([model.children_, model.distances_, counts]).astype(float)

    iris = load_iris()
    moons_X, _ = make_moons(n_samples=500, noise=0.08, random_state=RANDOM_STATE)
    cases = [("Iris (k = 3)", iris.data, 3), ("Two moons (k = 2)", moons_X, 2)]

    fig, axes = plt.subplots(1, len(cases), figsize=(12, 4.5))
    for ax, (title, X, k) in zip(axes, cases):
        Xs = StandardScaler().fit_transform(X)
        model = AgglomerativeClustering(
            n_clusters=None, distance_threshold=0, linkage="ward", compute_distances=True
        ).fit(Xs)
        Z = linkage_from_model(model)
        # Cut height: between the (n-k)-th and (n-k+1)-th merge distances.
        cut = (Z[-k, 2] + Z[-k + 1, 2]) / 2 if k > 1 else Z[-1, 2]
        dendrogram(Z, truncate_mode="lastp", p=20, ax=ax, color_threshold=cut,
                   no_labels=False, leaf_rotation=90, leaf_font_size=8)
        ax.axhline(cut, color="k", ls="--", lw=0.8)
        ax.set_title(f"Ward dendrogram: {title}")
        ax.set_xlabel("Cluster size (last 20 merged clusters)")
        ax.set_ylabel("Ward merge distance")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig_ward_dendrograms.png", dpi=170)
    plt.close(fig)


def main():
    print("Ward dendrograms...")
    plot_ward_dendrograms()
    print("Synthetic experiments...")
    syn = run_synthetic()
    print("Real-data experiments...")
    real = run_real()
    print(f"Robustness over {N_SEEDS} seeds...")
    seeds = run_synthetic_seeds()
    dseeds = run_digits_seeds()
    dseeds.to_csv(OUTPUT_DIR / "digits_seed_results.csv", index=False)
    print("Scaling study (two moons, n up to 20,000)...")
    scaling = run_scaling()
    if "--openml" in sys.argv:
        try:
            print("OpenML MNIST subsample...")
            print(run_openml_subsample().round(3))
        except Exception as exc:  # no internet / blocked
            print(f"OpenML run skipped: {exc}")

    all_res = pd.concat([syn, real], ignore_index=True)
    all_res.to_csv(OUTPUT_DIR / "all_ari_runtime_results.csv", index=False)
    seeds.to_csv(OUTPUT_DIR / "synthetic_seed_results.csv", index=False)
    seed_summary = (
        seeds.groupby(["Dataset", "Method"])["ARI"].agg(["mean", "std"]).reset_index()
    )
    seed_summary.to_csv(OUTPUT_DIR / "synthetic_seed_summary.csv", index=False)

    ari_bar_chart(all_res, "Adjusted Rand Index by dataset and method", "fig_ari_all.png")

    order = list(syn["Dataset"].unique()) + list(real["Dataset"].unique())
    pd.set_option("display.width", 140)
    print("\nARI (seed 42)")
    print(all_res.pivot(index="Dataset", columns="Method", values="ARI")
          .loc[order, METHODS].round(3))
    print(f"\nARI mean +/- std over {N_SEEDS} seeds (synthetic)")
    t = seed_summary.assign(
        v=lambda d: d["mean"].round(3).astype(str) + " +/- " + d["std"].round(3).astype(str)
    ).pivot(index="Dataset", columns="Method", values="v")
    print(t.loc[list(syn["Dataset"].unique()), METHODS])
    print(f"\nDigits: ARI mean +/- std over {N_SEEDS} random states")
    print(dseeds.groupby("Method")["ARI"].agg(["mean", "std"]).round(3))
    print("\nScaling (two moons)")
    print(scaling.pivot(index="n", columns="Method", values="ARI").round(3))
    print(scaling.pivot(index="n", columns="Method", values="Runtime_seconds").round(2))
    print("\nRuntime (seconds)")
    print(all_res.pivot(index="Dataset", columns="Method", values="Runtime_seconds")
          .loc[order, METHODS].round(4))
    print(f"\nSaved to {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
