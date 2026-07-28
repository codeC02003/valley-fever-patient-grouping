"""Type-aware preprocessing and a Gower distance implementation.

The main thing this module gets right is treating each feature according to its
type. If you one-hot everything and run K-Means on the raw values, the big
numeric columns (age, days) end up dominating the Euclidean distance, and an
ordinal like education loses its ordering when it's split into dummies. So:

- numeric: z-score, so no single feature dominates the distance
- ordinal: min-max to [0, 1], which keeps the ordering and a comparable range
- binary: leave as 0/1
- categorical: one-hot for the vector-space methods (K-Means, GMM, PCA)

For the methods that handle mixed data directly there's also a Gower distance,
which computes a normalized dissimilarity per feature and averages them, so every
feature type gets an equal say.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from .data import CATEGORICAL_COLS, FEATURE_TYPES, ORDINAL_COLS


def build_vector_preprocessor() -> ColumnTransformer:
    """Preprocessor for vector-space methods (K-Means, GMM, PCA, t-SNE).

    Returns a fitted-on-demand ColumnTransformer producing a dense numeric
    matrix. Median/most-frequent imputation makes the pipeline robust to the
    missing values that real intake forms contain.
    """
    numeric = [c for c, t in FEATURE_TYPES.items() if t == "numeric"]
    ordinal = [c for c, t in FEATURE_TYPES.items() if t == "ordinal"]
    binary = [c for c, t in FEATURE_TYPES.items() if t == "binary"]
    categorical = [c for c, t in FEATURE_TYPES.items() if t == "categorical"]

    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    ordinal_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", MinMaxScaler()),
    ])
    binary_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("ord", ordinal_pipe, ordinal),
        ("bin", binary_pipe, binary),
        ("cat", categorical_pipe, categorical),
    ])


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Human-readable feature names after transformation (for interpretation)."""
    return list(preprocessor.get_feature_names_out())


# ---------------------------------------------------------------------------
# Gower distance
# ---------------------------------------------------------------------------

def gower_matrix(X: pd.DataFrame) -> np.ndarray:
    """Compute the Gower dissimilarity matrix for a mixed-type DataFrame.

    Gower's coefficient averages a per-feature dissimilarity d_k in [0, 1]:
      - numeric/ordinal: |x_i - x_j| / range_k   (range from observed data)
      - binary/categorical: 0 if equal else 1
    Missing values in a feature simply drop that feature from the pair's average.

    We implement it directly (rather than pulling a heavy dependency) both to
    avoid version-fragile packages and to make the metric fully transparent for
    the write-up. Complexity is O(n^2 * p); fine for the cohort sizes here.
    """
    n = len(X)
    cols = X.columns
    # Per-feature dissimilarity accumulation with a "valid comparison" counter
    # so missing values are handled without biasing the average.
    total = np.zeros((n, n), dtype=float)
    valid = np.zeros((n, n), dtype=float)

    for col in cols:
        ftype = FEATURE_TYPES[col]
        v = X[col].to_numpy()
        present = ~pd.isna(v)
        pair_present = np.outer(present, present).astype(float)

        if ftype in ("numeric", "ordinal"):
            vv = pd.to_numeric(X[col], errors="coerce").to_numpy(dtype=float)
            rng = np.nanmax(vv) - np.nanmin(vv)
            rng = rng if rng > 0 else 1.0
            d = np.abs(vv[:, None] - vv[None, :]) / rng
            d = np.nan_to_num(d, nan=0.0)
        else:  # binary or categorical -> simple matching
            eq = (v[:, None] == v[None, :]).astype(float)
            d = 1.0 - eq

        total += d * pair_present
        valid += pair_present

    valid[valid == 0] = 1.0  # avoid divide-by-zero for all-missing pairs
    return total / valid


if __name__ == "__main__":
    from .data import generate_patients

    X, _ = generate_patients(n=50)
    pre = build_vector_preprocessor()
    Z = pre.fit_transform(X)
    print("Vectorized shape:", Z.shape)
    print("First 5 feature names:", get_feature_names(pre)[:5])
    G = gower_matrix(X)
    print("Gower matrix shape:", G.shape, "range:", round(G.min(), 3), "-", round(G.max(), 3))
