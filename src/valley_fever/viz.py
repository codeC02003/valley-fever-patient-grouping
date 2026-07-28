"""Visualization helpers. All figures are written to disk for the submission."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: never require a display in a batch pipeline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_samples, silhouette_score

from .data import NUMERIC_COLS, ORDINAL_COLS, SYMPTOM_COLS
from .profiling import profile_clusters

plt.rcParams.update({"figure.dpi": 120, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.25})


def plot_k_selection(scan: pd.DataFrame, path: Path) -> None:
    """Elbow (inertia) + silhouette vs k on twin axes."""
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(scan.index, scan["inertia"], "o-", color="tab:blue", label="inertia")
    ax1.set_xlabel("k (number of clusters)")
    ax1.set_ylabel("K-Means inertia (elbow)", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    ax2 = ax1.twinx()
    ax2.grid(False)
    ax2.plot(scan.index, scan["silhouette"], "s--", color="tab:red", label="silhouette")
    ax2.set_ylabel("silhouette (higher = better)", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    best_k = scan["silhouette"].idxmax()
    ax1.axvline(best_k, color="gray", ls=":", alpha=0.7)
    ax1.set_title(f"Choosing k — silhouette peaks at k={best_k}")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_projection(Z: np.ndarray, labels: np.ndarray, path: Path,
                    y_true=None, method: str = "pca", seed: int = 42) -> None:
    """2-D projection of the standardized feature space, colored by cluster.

    PCA is linear/interpretable; t-SNE better reveals nonlinear structure. We
    default to PCA and optionally add a t-SNE panel.
    """
    proj = PCA(n_components=2, random_state=seed).fit_transform(Z)

    ncols = 2 if y_true is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.5 * ncols, 5.2), squeeze=False)

    sc = axes[0][0].scatter(proj[:, 0], proj[:, 1], c=labels, cmap="tab10", s=18, alpha=0.8)
    axes[0][0].set_title(f"PCA projection — colored by discovered cluster")
    axes[0][0].set_xlabel("PC1")
    axes[0][0].set_ylabel("PC2")
    legend1 = axes[0][0].legend(*sc.legend_elements(), title="cluster", loc="best", fontsize=8)
    axes[0][0].add_artist(legend1)

    if y_true is not None:
        cat = pd.Categorical(y_true)
        names = cat.categories
        # Plot each archetype separately with an explicit color so the legend
        # swatches match the point colors exactly (a shared c=codes+cmap would
        # rescale differently from a manually-built legend).
        for i, n in enumerate(names):
            m = cat.codes == i
            axes[0][1].scatter(proj[m, 0], proj[m, 1], color=plt.cm.tab10(i % 10),
                               s=18, alpha=0.8, label=n)
        axes[0][1].set_title("Same projection — colored by TRUE archetype")
        axes[0][1].set_xlabel("PC1")
        axes[0][1].set_ylabel("PC2")
        axes[0][1].legend(title="archetype", fontsize=7, loc="best")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_silhouette(Z: np.ndarray, labels: np.ndarray, path: Path) -> None:
    """Per-sample silhouette plot — reveals thin/negative (poorly-fit) clusters."""
    sil_avg = silhouette_score(Z, labels)
    sample_sil = silhouette_samples(Z, labels)
    clusters = sorted(set(labels))

    fig, ax = plt.subplots(figsize=(7, 5))
    y_lower = 10
    for i, c in enumerate(clusters):
        vals = np.sort(sample_sil[labels == c])
        y_upper = y_lower + len(vals)
        ax.fill_betweenx(np.arange(y_lower, y_upper), 0, vals,
                         color=plt.cm.tab10(i / 10), alpha=0.8)
        ax.text(-0.05, y_lower + 0.5 * len(vals), str(c))
        y_lower = y_upper + 10

    ax.axvline(sil_avg, color="red", ls="--", label=f"mean = {sil_avg:.3f}")
    ax.set_title("Silhouette plot")
    ax.set_xlabel("silhouette coefficient")
    ax.set_ylabel("samples grouped by cluster")
    ax.legend(loc="lower right")
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_profile_heatmap(X: pd.DataFrame, labels: np.ndarray, path: Path) -> None:
    """Heatmap of standardized feature means per cluster — the profile at a glance."""
    import seaborn as sns

    feats = SYMPTOM_COLS + list(ORDINAL_COLS.keys()) + NUMERIC_COLS
    df = X[feats].apply(pd.to_numeric, errors="coerce")
    df["cluster"] = labels
    means = df.groupby("cluster").mean()
    # z-score each feature across clusters so colors are comparable.
    z = (means - means.mean()) / (means.std() + 1e-9)

    fig, ax = plt.subplots(figsize=(0.55 * len(feats) + 2, 0.6 * len(z) + 2))
    sns.heatmap(z, cmap="RdBu_r", center=0, annot=means.round(1), fmt="g",
                cbar_kws={"label": "z-score across clusters"}, ax=ax,
                annot_kws={"size": 7})
    ax.set_title("Cluster profiles — standardized feature means (annotated with raw means)")
    ax.set_xlabel("feature")
    ax.set_ylabel("cluster")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_method_comparison(cmp: pd.DataFrame, path: Path) -> None:
    """Bar chart comparing methods on silhouette and (if present) ARI."""
    metrics = [m for m in ["silhouette", "ARI", "AMI"] if m in cmp.columns]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(cmp))
    width = 0.8 / len(metrics)
    for i, m in enumerate(metrics):
        ax.bar(x + i * width, cmp[m].values, width, label=m)
    ax.set_xticks(x + width * (len(metrics) - 1) / 2)
    ax.set_xticklabels(cmp.index, rotation=20, ha="right")
    ax.set_ylabel("score")
    ax.set_title("Method comparison at chosen k")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
