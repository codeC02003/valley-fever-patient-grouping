"""Cluster evaluation: how good and how useful are the groups?

The exercise explicitly asks how we would *evaluate the quality and usefulness*
of the patient groupings. In a real deployment we do NOT have ground-truth
labels, so a defensible evaluation strategy combines three independent lenses:

1. Internal validity (no labels needed)
   - Silhouette      : cohesion vs separation, higher is better  (range -1..1)
   - Davies-Bouldin  : avg similarity to nearest cluster, LOWER is better
   - Calinski-Harabasz: between/within dispersion ratio, higher is better
   These drive model + k selection.

2. Stability (no labels needed)
   - Re-cluster on bootstrap resamples and measure label agreement (ARI) with
     the reference solution. Unstable clusters that reshuffle under resampling
     are not trustworthy subgroups, regardless of a good silhouette.

3. External validity (labels needed — available here ONLY because data is
   synthetic; stands in for "clinical face validity" in the real world)
   - Adjusted Rand Index, Adjusted Mutual Information, V-measure vs the hidden
     archetypes. This tells us whether the unsupervised structure matches known
     clinical/social personas.

`usefulness` is ultimately a domain judgment (see profiling.py): groups are
useful if they are interpretable, actionable, and stable — not merely separable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
    v_measure_score,
)

from .clustering import fit_all
from .preprocessing import build_vector_preprocessor


def internal_metrics(Z: np.ndarray, labels: np.ndarray) -> dict:
    """Compute internal validity metrics; guards against degenerate solutions."""
    n_labels = len(set(labels))
    if n_labels < 2 or n_labels >= len(labels):
        return {"silhouette": np.nan, "davies_bouldin": np.nan,
                "calinski_harabasz": np.nan, "n_clusters": n_labels}
    return {
        "silhouette": float(silhouette_score(Z, labels)),
        "davies_bouldin": float(davies_bouldin_score(Z, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(Z, labels)),
        "n_clusters": n_labels,
    }


def external_metrics(labels: np.ndarray, y_true) -> dict:
    """Agreement between discovered clusters and hidden ground-truth labels."""
    return {
        "ARI": float(adjusted_rand_score(y_true, labels)),
        "AMI": float(adjusted_mutual_info_score(y_true, labels)),
        "V_measure": float(v_measure_score(y_true, labels)),
    }


def select_k(
    X: pd.DataFrame,
    k_range=range(2, 9),
    method: str = "kmeans",
    seed: int = 42,
) -> pd.DataFrame:
    """Scan k and report internal metrics + KMeans inertia (for an elbow).

    We select k where the silhouette peaks and the inertia curve elbows, then
    sanity-check against the clinically expected number of personas.
    """
    pre = build_vector_preprocessor()
    Z = pre.fit_transform(X)

    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = km.fit_predict(Z)
        m = internal_metrics(Z, labels)
        m.update({"k": k, "inertia": float(km.inertia_)})
        rows.append(m)
    return pd.DataFrame(rows).set_index("k")


def compare_methods(
    X: pd.DataFrame,
    k: int,
    y_true=None,
    seed: int = 42,
) -> pd.DataFrame:
    """Fit every method at a fixed k and score them on a common footing.

    All internal metrics are computed in the SAME standardized vector space so
    the comparison is fair across methods that natively used different
    representations (raw / Gower / vector).
    """
    pre = build_vector_preprocessor()
    Z = pre.fit_transform(X)

    results = fit_all(X, k=k, seed=seed)
    rows = []
    for name, r in results.items():
        row = {"method": name, "space": r.space}
        row.update(internal_metrics(Z, r.labels))
        if y_true is not None:
            row.update(external_metrics(r.labels, y_true))
        rows.append(row)
    df = pd.DataFrame(rows).set_index("method")
    return df


def stability_analysis(
    X: pd.DataFrame,
    k: int,
    method: str = "kmeans",
    n_boot: int = 20,
    subsample: float = 0.8,
    seed: int = 42,
) -> dict:
    """Bootstrap stability: how consistent are cluster assignments under
    resampling? We cluster the full data once (reference), then repeatedly
    cluster an 80% subsample and measure ARI between the subsample's labels and
    the reference labels restricted to those same patients.

    Mean ARI near 1.0 => highly stable structure; near 0 => noise.
    """
    from .clustering import (
        fit_agglomerative,
        fit_agglomerative_gower,
        fit_gmm,
        fit_kmeans,
        fit_kprototypes,
    )
    from .preprocessing import gower_matrix

    rng = np.random.default_rng(seed)
    pre = build_vector_preprocessor()
    Z_full = pre.fit_transform(X)

    def cluster(Xi):
        Zi = pre.transform(Xi)
        if method == "kmeans":
            return fit_kmeans(Zi, k, seed).labels
        if method == "agglomerative_ward":
            return fit_agglomerative(Zi, k).labels
        if method == "gmm":
            return fit_gmm(Zi, k, seed).labels
        if method == "agglomerative_gower":
            return fit_agglomerative_gower(gower_matrix(Xi), k).labels
        if method == "kprototypes":
            r = fit_kprototypes(Xi, k, seed)
            return r.labels if r is not None else None
        raise ValueError(method)

    ref_labels = cluster(X)
    n = len(X)
    scores = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=int(subsample * n), replace=False)
        Xi = X.iloc[idx].reset_index(drop=True)
        sub_labels = cluster(Xi)
        if sub_labels is None:
            continue
        scores.append(adjusted_rand_score(ref_labels[idx], sub_labels))

    return {
        "method": method,
        "mean_ARI": float(np.mean(scores)) if scores else np.nan,
        "std_ARI": float(np.std(scores)) if scores else np.nan,
        "n_boot": len(scores),
    }


if __name__ == "__main__":
    from .data import generate_patients

    X, y = generate_patients(n=400)
    print("== select_k ==")
    print(select_k(X).round(3))
    print("\n== compare_methods (k=5) ==")
    print(compare_methods(X, k=5, y_true=y).round(3))
    print("\n== stability (kmeans, k=5) ==")
    print(stability_analysis(X, k=5))
