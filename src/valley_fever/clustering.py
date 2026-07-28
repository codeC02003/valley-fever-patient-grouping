"""The clustering methods, compared side by side.

I fit several algorithms instead of committing to one, because each assumes
something different about cluster shape and data type:

- KMeans: spherical, equal-variance clusters in the one-hot vector space. Fast
  baseline, needs k.
- Agglomerative (Ward): hierarchical, no spherical assumption.
- GaussianMixture: soft, elliptical clusters, and it gives per-patient
  membership probabilities, which can be useful clinically.
- KPrototypes: works on the raw mixed table using Huang's cost (Euclidean on
  numerics, matching on categoricals), so it's the most faithful to the data.
- Agglomerative on Gower: a second mixed-type approach, and a cross-check on
  KPrototypes.

Which one wins is decided in evaluation.py from the metrics, not chosen up front.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.mixture import GaussianMixture

from .data import CATEGORICAL_COLS, FEATURE_TYPES
from .preprocessing import build_vector_preprocessor, gower_matrix


@dataclass
class ClusterResult:
    name: str
    labels: np.ndarray
    k: int
    space: str          # "vector" or "gower" or "raw" — which representation it used
    extra: dict = None  # method-specific artifacts (e.g. membership probabilities)


# ---------------------------------------------------------------------------
# Vector-space methods
# ---------------------------------------------------------------------------

def fit_kmeans(Z: np.ndarray, k: int, seed: int = 42) -> ClusterResult:
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    labels = km.fit_predict(Z)
    return ClusterResult("kmeans", labels, k, "vector",
                         extra={"inertia": km.inertia_, "model": km})


def fit_agglomerative(Z: np.ndarray, k: int) -> ClusterResult:
    agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
    labels = agg.fit_predict(Z)
    return ClusterResult("agglomerative_ward", labels, k, "vector")


def fit_gmm(Z: np.ndarray, k: int, seed: int = 42) -> ClusterResult:
    gmm = GaussianMixture(n_components=k, covariance_type="full",
                          n_init=5, random_state=seed)
    labels = gmm.fit_predict(Z)
    proba = gmm.predict_proba(Z)
    return ClusterResult("gmm", labels, k, "vector",
                         extra={"proba": proba, "bic": gmm.bic(Z), "model": gmm})


# ---------------------------------------------------------------------------
# Mixed-type-native methods
# ---------------------------------------------------------------------------

def fit_kprototypes(X: pd.DataFrame, k: int, seed: int = 42) -> ClusterResult | None:
    """K-Prototypes on the raw mixed table (Huang cost). Returns None if the
    optional `kmodes` dependency is unavailable or errors on this environment."""
    try:
        from kmodes.kprototypes import KPrototypes
    except Exception:
        return None

    Xc = X.copy()
    # KPrototypes needs categorical column indices and no NaNs.
    cat_cols = [c for c, t in FEATURE_TYPES.items() if t == "categorical"]
    for c in Xc.columns:
        if Xc[c].isna().any():
            if FEATURE_TYPES[c] == "categorical":
                Xc[c] = Xc[c].fillna(Xc[c].mode().iloc[0])
            else:
                Xc[c] = Xc[c].fillna(Xc[c].median())
    cat_idx = [Xc.columns.get_loc(c) for c in cat_cols]

    try:
        kp = KPrototypes(n_clusters=k, init="Huang", n_init=5,
                         random_state=seed, verbose=0)
        labels = kp.fit_predict(Xc.to_numpy(dtype=object), categorical=cat_idx)
    except Exception:
        return None
    return ClusterResult("kprototypes", np.asarray(labels), k, "raw")


def fit_agglomerative_gower(G: np.ndarray, k: int) -> ClusterResult:
    """Agglomerative clustering on a precomputed Gower distance matrix."""
    agg = AgglomerativeClustering(
        n_clusters=k, metric="precomputed", linkage="average"
    )
    labels = agg.fit_predict(G)
    return ClusterResult("agglomerative_gower", labels, k, "gower")


# ---------------------------------------------------------------------------
# Convenience: fit every method at a given k.
# ---------------------------------------------------------------------------

def fit_all(X: pd.DataFrame, k: int, seed: int = 42) -> dict[str, ClusterResult]:
    pre = build_vector_preprocessor()
    Z = pre.fit_transform(X)
    G = gower_matrix(X)

    results = {}
    for res in [
        fit_kmeans(Z, k, seed),
        fit_agglomerative(Z, k),
        fit_gmm(Z, k, seed),
        fit_agglomerative_gower(G, k),
    ]:
        results[res.name] = res

    kp = fit_kprototypes(X, k, seed)
    if kp is not None:
        results[kp.name] = kp

    return results


if __name__ == "__main__":
    from .data import generate_patients

    X, _ = generate_patients(n=200)
    out = fit_all(X, k=5)
    for name, r in out.items():
        counts = np.bincount(r.labels)
        print(f"{name:24s} k={r.k} space={r.space:8s} sizes={counts.tolist()}")
