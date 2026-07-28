"""Cluster profiling: turn cluster IDs into interpretable clinical personas.

A clustering is only *useful* to researchers if each group can be described in
plain clinical/social terms and acted on. This module characterizes each cluster
by contrasting its feature distribution against the overall cohort:

- numeric/ordinal features: cluster mean vs cohort mean (standardized effect size)
- binary symptoms:          prevalence within cluster vs overall
- categorical SDOH:         dominant category and its lift over baseline

It then emits a short auto-generated "persona" label per cluster from its most
distinctive features. This is the bridge from statistics to something a domain
expert can validate (face validity) and use for targeted interventions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import (
    CATEGORICAL_COLS,
    FEATURE_TYPES,
    NUMERIC_COLS,
    ORDINAL_COLS,
    SYMPTOM_COLS,
)


def profile_clusters(X: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Return a tidy per-cluster profile table (one row per cluster)."""
    df = X.copy()
    df["cluster"] = labels
    n_total = len(df)

    rows = []
    for cid, grp in df.groupby("cluster"):
        row = {"cluster": cid, "size": len(grp), "share": len(grp) / n_total}

        # Numeric + ordinal: report the group mean.
        for col in NUMERIC_COLS + list(ORDINAL_COLS.keys()):
            row[f"{col}_mean"] = float(pd.to_numeric(grp[col], errors="coerce").mean())

        # Binary symptoms: prevalence.
        for col in SYMPTOM_COLS:
            row[f"{col}_prev"] = float(pd.to_numeric(grp[col], errors="coerce").mean())

        # Categorical: dominant category.
        for col in CATEGORICAL_COLS:
            top = grp[col].mode()
            row[f"{col}_top"] = top.iloc[0] if len(top) else None

        rows.append(row)

    return pd.DataFrame(rows).set_index("cluster")


def distinctive_features(X: pd.DataFrame, labels: np.ndarray, top_n: int = 5) -> dict:
    """For each cluster, rank the features that most distinguish it from the rest.

    Uses a standardized mean difference (Cohen's-d-style) for numeric/ordinal and
    a prevalence-lift for binary/categorical. Returns {cluster: [(feature, note)]}.
    """
    df = X.copy()
    out = {}

    # Precompute cohort stats for numeric/ordinal.
    numords = NUMERIC_COLS + list(ORDINAL_COLS.keys())
    cohort_mean = {c: pd.to_numeric(df[c], errors="coerce").mean() for c in numords}
    cohort_std = {c: pd.to_numeric(df[c], errors="coerce").std() + 1e-9 for c in numords}
    cohort_prev = {c: pd.to_numeric(df[c], errors="coerce").mean() for c in SYMPTOM_COLS}

    df["cluster"] = labels
    for cid, grp in df.groupby("cluster"):
        scored = []

        for c in numords:
            g = pd.to_numeric(grp[c], errors="coerce").mean()
            d = (g - cohort_mean[c]) / cohort_std[c]
            direction = "high" if d > 0 else "low"
            scored.append((abs(d), c, f"{direction} {c} (d={d:+.2f})"))

        for c in SYMPTOM_COLS:
            g = pd.to_numeric(grp[c], errors="coerce").mean()
            lift = g - cohort_prev[c]
            scored.append((abs(lift), c, f"{c} {g:.0%} vs {cohort_prev[c]:.0%} baseline"))

        for c in CATEGORICAL_COLS:
            overall = df[c].value_counts(normalize=True)
            local = grp[c].value_counts(normalize=True)
            top_cat = local.idxmax()
            lift = local.max() - overall.get(top_cat, 0)
            scored.append((abs(lift), c, f"{c}={top_cat} ({local.max():.0%} vs {overall.get(top_cat,0):.0%})"))

        scored.sort(key=lambda t: t[0], reverse=True)
        out[cid] = [(feat, note) for _, feat, note in scored[:top_n]]

    return out


def name_personas(distinct: dict) -> dict:
    """Compose a short human-readable persona label per cluster from its top notes."""
    personas = {}
    for cid, feats in distinct.items():
        notes = "; ".join(note for _, note in feats[:3])
        personas[cid] = notes
    return personas


def summarize(X: pd.DataFrame, labels: np.ndarray, top_n: int = 5) -> str:
    """Produce a printable cluster summary report."""
    prof = profile_clusters(X, labels)
    distinct = distinctive_features(X, labels, top_n=top_n)

    lines = ["=" * 78, "CLUSTER PROFILES", "=" * 78]
    for cid in sorted(prof.index):
        size = int(prof.loc[cid, "size"])
        share = prof.loc[cid, "share"]
        lines.append(f"\nCluster {cid}  |  n={size}  ({share:.0%} of cohort)")
        lines.append("-" * 60)
        lines.append(
            f"  age~{prof.loc[cid,'age_mean']:.0f}  "
            f"severity~{prof.loc[cid,'symptom_severity_mean']:.1f}  "
            f"time_to_dx~{prof.loc[cid,'time_to_diagnosis_days_mean']:.0f}d"
        )
        lines.append(
            f"  SDOH: housing~{prof.loc[cid,'housing_stability_mean']:.1f} "
            f"educ~{prof.loc[cid,'education_mean']:.1f} "
            f"support~{prof.loc[cid,'social_support_mean']:.1f} "
            f"access~{prof.loc[cid,'access_to_care_mean']:.1f}"
        )
        lines.append(
            f"  Top employment={prof.loc[cid,'employment_status_top']}, "
            f"occupation={prof.loc[cid,'occupation_risk_top']}, "
            f"insurance={prof.loc[cid,'insurance_top']}"
        )
        lines.append("  Most distinctive:")
        for _, note in distinct[cid]:
            lines.append(f"    - {note}")
    lines.append("\n" + "=" * 78)
    return "\n".join(lines)


if __name__ == "__main__":
    from .clustering import fit_kmeans
    from .data import generate_patients
    from .preprocessing import build_vector_preprocessor

    X, _ = generate_patients(n=400)
    pre = build_vector_preprocessor()
    Z = pre.fit_transform(X)
    labels = fit_kmeans(Z, k=5).labels
    print(summarize(X, labels))
