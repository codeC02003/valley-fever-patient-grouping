"""End-to-end Valley Fever patient-grouping pipeline.

Run:  python run.py [--n 600] [--seed 42] [--kmin 2] [--kmax 8] [--missing 0.0]

Steps
-----
1. Generate a synthetic cohort (symptoms + SDOH) with hidden ground-truth groups.
2. Select k via internal metrics (silhouette / elbow).
3. Compare clustering methods at the chosen k on internal + external metrics.
4. Assess stability of the winning method via bootstrap resampling.
5. Profile the final clusters into interpretable clinical personas.
6. Write all figures and tables to ./outputs/.

Everything is seeded and reproducible.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make `import valley_fever` work whether or not the package is pip-installed.
sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
import pandas as pd

from valley_fever.clustering import fit_all
from valley_fever.data import generate_patients
from valley_fever.evaluation import (
    compare_methods,
    external_metrics,
    internal_metrics,
    select_k,
    stability_analysis,
)
from valley_fever.preprocessing import build_vector_preprocessor
from valley_fever.profiling import summarize, profile_clusters, distinctive_features
from valley_fever import viz

ROOT = Path(__file__).parent
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"


def banner(msg: str) -> None:
    print("\n" + "#" * 78 + f"\n# {msg}\n" + "#" * 78)


def main() -> None:
    ap = argparse.ArgumentParser(description="Valley Fever patient grouping pipeline")
    ap.add_argument("--n", type=int, default=600, help="number of synthetic patients")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--kmin", type=int, default=2)
    ap.add_argument("--kmax", type=int, default=8)
    ap.add_argument("--missing", type=float, default=0.0,
                    help="fraction of missing cells to inject (0..1)")
    args = ap.parse_args()

    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    # ---- 1. Data -----------------------------------------------------------
    banner("1. Generate synthetic Valley Fever cohort")
    X, y_true = generate_patients(n=args.n, seed=args.seed, missing_rate=args.missing)
    print(f"Cohort: {X.shape[0]} patients x {X.shape[1]} features")
    print("Hidden ground-truth group prevalence:")
    print(y_true.value_counts(normalize=True).round(3).to_string())
    X.assign(true_archetype=y_true).to_csv(TAB / "synthetic_cohort.csv", index=False)

    pre = build_vector_preprocessor()
    Z = pre.fit_transform(X)

    # ---- 2. Choose k -------------------------------------------------------
    banner("2. Select number of clusters k")
    scan = select_k(X, k_range=range(args.kmin, args.kmax + 1), seed=args.seed)
    print(scan.round(3).to_string())
    scan.to_csv(TAB / "k_selection.csv")
    best_k = int(scan["silhouette"].idxmax())
    n_true = y_true.nunique()
    print(f"\n-> silhouette-optimal k = {best_k}   (true #groups = {n_true})")
    viz.plot_k_selection(scan, FIG / "01_k_selection.png")

    # ---- 3. Compare methods ------------------------------------------------
    banner(f"3. Compare clustering methods at k={best_k}")
    cmp = compare_methods(X, k=best_k, y_true=y_true, seed=args.seed)
    print(cmp.round(3).to_string())
    cmp.to_csv(TAB / "method_comparison.csv")
    viz.plot_method_comparison(cmp, FIG / "04_method_comparison.png")

    # Pick the winner: best silhouette, tie-broken by ARI when labels exist.
    rank = cmp.sort_values(["silhouette"] + (["ARI"] if "ARI" in cmp else []),
                           ascending=False)
    winner = rank.index[0]
    print(f"\n-> selected method: {winner}")

    results = fit_all(X, k=best_k, seed=args.seed)
    final = results[winner]
    labels = final.labels

    # ---- 4. Stability ------------------------------------------------------
    banner("4. Bootstrap stability of the selected method")
    stab = stability_analysis(X, k=best_k, method=winner, n_boot=20, seed=args.seed)
    print(f"mean bootstrap ARI = {stab['mean_ARI']:.3f} "
          f"(+/- {stab['std_ARI']:.3f}, n={stab['n_boot']})")
    pd.DataFrame([stab]).to_csv(TAB / "stability.csv", index=False)

    # ---- 5. Profile clusters ----------------------------------------------
    banner("5. Profile clusters into clinical personas")
    report = summarize(X, labels, top_n=5)
    print(report)
    (TAB / "cluster_report.txt").write_text(report)
    profile_clusters(X, labels).to_csv(TAB / "cluster_profiles.csv")

    # Cross-tab discovered clusters vs true archetypes (validation view).
    xtab = pd.crosstab(pd.Series(labels, name="cluster"), y_true)
    print("\nDiscovered cluster vs TRUE archetype (rows=cluster, cols=truth):")
    print(xtab.to_string())
    xtab.to_csv(TAB / "cluster_vs_truth.csv")

    ext = external_metrics(labels, y_true)
    print(f"\nFinal external agreement — ARI={ext['ARI']:.3f} "
          f"AMI={ext['AMI']:.3f} V={ext['V_measure']:.3f}")

    # ---- 6. Figures --------------------------------------------------------
    banner("6. Write figures")
    viz.plot_projection(Z, labels, FIG / "02_pca_projection.png", y_true=y_true, seed=args.seed)
    viz.plot_silhouette(Z, labels, FIG / "03_silhouette.png")
    viz.plot_profile_heatmap(X, labels, FIG / "05_profile_heatmap.png")
    for f in sorted(FIG.glob("*.png")):
        print("  wrote", f.relative_to(ROOT))

    banner("Done")
    print(f"Tables -> {TAB.relative_to(ROOT)}/   Figures -> {FIG.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
