# Valley Fever Patient Grouping

Unsupervised grouping of Valley Fever (Coccidioidomycosis) patients from
**symptoms + social determinants of health (SDOH)**, built for the GRA
assessment. The emphasis here is on *design choices, assumptions, and a
defensible evaluation strategy* — the code is the vehicle for the reasoning.

---

## TL;DR

- Generates a realistic **synthetic cohort** of 600 patients from five
  clinically-motivated patient *archetypes* (hidden ground truth held out for
  validation only).
- Preprocesses **mixed-type** data (numeric / ordinal / binary / categorical)
  *by type*, and provides a hand-written **Gower distance** for honest mixed-type
  similarity.
- Compares **five clustering methods** (K-Means, Ward, GMM, Agglomerative-on-Gower,
  K-Prototypes) on a common footing.
- Chooses `k` with **internal validity** metrics, then evaluates the winner with
  **bootstrap stability** and (because the data is synthetic) **external agreement**.
- Profiles each cluster into an **interpretable clinical persona** — the bridge
  from statistics to research usefulness.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py            # writes tables + figures to ./outputs/
```

---

## Running & verifying

### Install and run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

The console prints k-selection, the method comparison, bootstrap stability, and
the cluster personas; all figures/tables are written to `outputs/`.

### CLI options

| flag | default | meaning |
|------|---------|---------|
| `--n` | 600 | number of synthetic patients |
| `--seed` | 42 | RNG seed (controls full reproducibility) |
| `--kmin` / `--kmax` | 2 / 8 | range of k scanned during selection |
| `--missing` | 0.0 | fraction of cells blanked to test missing-data handling |

```bash
python run.py --n 1000 --seed 7        # larger cohort, different seed
python run.py --missing 0.10           # inject 10% missing values
```

### View the outputs

```bash
open outputs/figures/                  # macOS — or: xdg-open (Linux)
cat  outputs/tables/cluster_report.txt # text personas
```

| open this | to see |
|---|---|
| `outputs/figures/01_k_selection.png` | why k was chosen (elbow + silhouette) |
| `outputs/figures/02_pca_projection.png` | discovered clusters vs true archetypes |
| `outputs/figures/05_profile_heatmap.png` | what defines each cluster |

### Verify it's working correctly

**1 — Each module runs standalone** (quick smoke test):

```bash
cd src
python -m valley_fever.data           # cohort + true group prevalence
python -m valley_fever.preprocessing  # vectorized shape + Gower matrix range
python -m valley_fever.clustering     # cluster sizes for all 5 methods
python -m valley_fever.evaluation     # k-scan, method comparison, stability
python -m valley_fever.profiling      # cluster personas
cd ..
```

**2 — Reproducibility** — the same seed must give identical numbers:

```bash
python run.py --seed 42 > /tmp/a.txt 2>&1
python run.py --seed 42 > /tmp/b.txt 2>&1
diff <(grep -v 'wrote\|Tables' /tmp/a.txt) <(grep -v 'wrote\|Tables' /tmp/b.txt) \
  && echo "REPRODUCIBLE"
```

**3 — Robustness** — how selection behaves across seeds and with missing data
(see the note below on seed-sensitivity):

```bash
for s in 7 42 99; do python run.py --seed $s 2>&1 \
  | grep -E "silhouette-optimal|mean bootstrap|Final external"; done
python run.py --missing 0.10 2>&1 | grep -E "mean bootstrap|Final external"
```

**What correct output looks like:**

| signal | typical (seeds 7, 42) | why it matters |
|---|---|---|
| bootstrap stability (mean ARI) | ~0.95+ | clusters are trustworthy, not noise |
| external ARI | ~0.5–0.7 | recovers real structure but *not* perfectly — by design (overlap) |
| silhouette-optimal k | 4 (truth is 5) | the headline finding — metrics disagree with truth |
| same seed, run twice | identical | scientifically reproducible |
| fresh-venv install | no errors | any reviewer can reproduce |

> **Note — silhouette is seed-sensitive here, and that is a finding, not a bug.**
> On most seeds silhouette selects k=4 with high stability. On some seeds (e.g.
> `--seed 99`) it collapses to **k=2** with low stability (mean ARI ≈ 0.6) and low
> external ARI. This is the *same lesson as the k=4-vs-5 merge, amplified*: when
> groups overlap, a single internal metric on a single sample is unreliable. The
> principled fix — and a concrete real-world extension — is **consensus / gap-
> statistic k-selection across many seeds and resamples**, plus clinician review,
> rather than trusting one silhouette curve. The bootstrap-stability check in this
> pipeline is exactly what flags the k=2 solution as untrustworthy.

---

## Problem framing

We are given, per patient, structured **symptoms** and **SDOH** (housing
stability, employment, education, social support, access to care) and asked to
*automatically create groups of patients who are similar to each other and
distinct from other groups*, then argue how we'd judge those groups.

This is an **unsupervised** problem: there is no label to predict. The research
value is in discovering subgroups that (a) are internally coherent, (b) are
stable, and (c) map to something a clinician/epidemiologist can act on (e.g.
"under-resourced patients with long time-to-diagnosis" is a target for outreach).

---

## Design choices (and why)

### 1. Synthetic data from latent archetypes — not random noise
Real patient data is protected/unavailable, so we synthesize it. The key choice
is to generate from **five personas** rather than sampling features
independently. Independent sampling produces no clusters to find; personas
produce realistic, *overlapping* structure. Each persona is defined in
`src/valley_fever/data.py` (e.g. *severe-pulmonary-under-resourced*,
*mild-well-resourced*, *chronic-disseminated*, *occupational-working-poor*,
*older-comorbid*). We keep the persona label **hidden** and only use it to
validate — mirroring how, in reality, we'd lean on clinical face validity.

Deliberately, the separating signal lives in **different feature groups** for
different personas — some differ mostly by symptoms, others mostly by SDOH — so
the pipeline is forced to use the whole feature space, not just the loudest signal.

### 2. Respect the data types — the single most important decision
A naive "one-hot everything + K-Means on raw values" pipeline fails twice: big
numerics (age, days) dominate Euclidean distance, and ordinals lose their order.
Instead (`preprocessing.py`):

| Type | Handling | Rationale |
|------|----------|-----------|
| numeric (age, durations) | median-impute → **z-score** | comparable scale, robust to outliers |
| ordinal (severity, SDOH scales) | median-impute → **min-max [0,1]** | preserves ordering, comparable range |
| binary (symptoms) | most-frequent impute, leave 0/1 | already comparable, order-free |
| categorical (employment, occupation, insurance) | **one-hot** | no false ordering |

### 3. Don't marry one algorithm — compare assumptions
Each method encodes a different assumption, so we fit all and let the metrics
decide (`clustering.py`):

- **K-Means** — spherical, equal-variance; fast strong baseline.
- **Agglomerative (Ward)** — hierarchical, no sphericity assumption.
- **Gaussian Mixture** — soft/elliptical; yields per-patient *membership
  probabilities* (clinically useful: "70% severe, 30% chronic").
- **Agglomerative on Gower distance** — mixed-type-native, hierarchical.
- **K-Prototypes** — clusters the **raw** mixed table directly (Huang's cost:
  Euclidean on numerics + matching on categoricals).

### 4. A transparent Gower distance
Rather than depend on a fragile package, Gower distance is implemented directly
(`preprocessing.gower_matrix`): per-feature normalized dissimilarity averaged
across features, with missing values dropped pairwise. This gives every feature
type an equal vote and is fully auditable for the write-up.

---

## Assumptions

- **Synthetic data is a reasonable proxy** for the real feature *shape* (types,
  ranges, plausible correlations). It is calibrated from domain knowledge of
  Coccidioidomycosis, not from a real dataset.
- Features are **MCAR** when we optionally inject missingness (`--missing`);
  real data is likelier MAR/MNAR, which would need more careful imputation.
- All features are treated as **equally important** a priori (no clinical
  weighting). Feature weighting is an obvious real-world extension.
- The number of true subgroups is **unknown to the algorithm**; `k` is selected
  from data, and we sanity-check against the (hidden) truth.

---

## Evaluation strategy — "quality *and* usefulness"

The assessment explicitly asks how we'd evaluate the groupings. In a real
deployment we have **no ground truth**, so the strategy stacks three independent
lenses (`evaluation.py`):

1. **Internal validity (no labels):** Silhouette (↑), Davies–Bouldin (↓),
   Calinski–Harabasz (↑). Used to pick `k` and rank methods.
2. **Stability (no labels):** re-cluster 20 bootstrap subsamples and measure
   label agreement (ARI) with the full-data solution. A pretty-but-unstable
   partition is not a real subgroup.
3. **External validity (labels — available *only* because synthetic):** ARI,
   AMI, V-measure vs the hidden archetypes. In the real world this is replaced
   by **clinical face validity** — do the personas make sense to a domain expert?

**Usefulness** is then a domain judgment, operationalized by `profiling.py`:
groups are useful if they are *interpretable, actionable, and stable*, not merely
separable. Each cluster is auto-described by its most distinctive features
(standardized mean differences for numeric/ordinal, prevalence lift for
binary/categorical).

---

## Results (default run, seed 42)

**Choosing k.** Silhouette peaks at **k = 4** (see `outputs/figures/01_k_selection.png`),
while the true number of personas is 5.

**Method comparison at k = 4:**

| method | space | silhouette | davies_bouldin | ARI | AMI |
|---|---|---|---|---|---|
| **kmeans** | vector | **0.185** | 1.706 | 0.657 | 0.725 |
| agglomerative_ward | vector | 0.179 | 1.692 | 0.662 | 0.748 |
| kprototypes | raw | 0.144 | 2.043 | 0.436 | 0.499 |
| agglomerative_gower | gower | 0.124 | 2.018 | 0.534 | 0.661 |
| gmm | vector | 0.112 | 2.102 | 0.481 | 0.568 |

K-Means / Ward lead on both internal and external metrics. **Bootstrap
stability** of the winner is **mean ARI ≈ 0.97** — the partition barely moves
under resampling, i.e. it's trustworthy.

**An honest finding worth discussing:** the metrics prefer k=4 because two
personas — *severe-pulmonary-under-resourced* and *occupational-working-poor* —
overlap heavily in feature space (both are respiratory + under-resourced) and
get merged into one cluster. This is visible in
`outputs/figures/02_pca_projection.png` (their point clouds sit on top of each
other). This is not a bug; it's a genuine property of the data and a good
illustration of why we don't blindly trust a single metric — clinically we might
*still* split them using a targeted feature (occupation/employment) or a
supervised refinement.

**Discovered personas** (from `outputs/tables/cluster_report.txt`):

- **Cluster 0 — Under-resourced respiratory (39%)**: low access/support/education,
  employed-outdoor-uninsured, long time-to-diagnosis. (Absorbs the two
  overlapping severe/occupational archetypes.)
- **Cluster 1 — Older / retired (18%)**: age ~70, retired, public insurance,
  good access, short time-to-dx.
- **Cluster 2 — Mild / well-resourced (30%)**: low severity, high support/access,
  private insurance, fast diagnosis.
- **Cluster 3 — Chronic / disseminated (13%)**: joint pain + skin lesions, very
  long symptom duration and time-to-diagnosis.

See `outputs/figures/05_profile_heatmap.png` for the full profile at a glance.

---

## Figures (in `outputs/figures/`)

| file | what it shows |
|---|---|
| `01_k_selection.png` | elbow (inertia) + silhouette vs k |
| `02_pca_projection.png` | PCA scatter: discovered clusters vs true archetypes |
| `03_silhouette.png` | per-sample silhouette (spot thin/negative clusters) |
| `04_method_comparison.png` | methods scored on silhouette / ARI / AMI |
| `05_profile_heatmap.png` | standardized feature means per cluster |

---

## Project layout

```
valley-fever-clustering/
├── run.py                     # end-to-end CLI pipeline
├── requirements.txt
├── src/valley_fever/
│   ├── data.py                # synthetic generator + archetypes + schema
│   ├── preprocessing.py       # type-aware transformer + Gower distance
│   ├── clustering.py          # 5 clustering methods
│   ├── evaluation.py          # internal/external metrics, k-selection, stability
│   ├── profiling.py           # cluster -> clinical persona
│   └── viz.py                 # all figures
└── outputs/                   # tables + figures (regenerated by run.py)
```

Each module is runnable standalone (`python -m valley_fever.<module>` from
`src/`) for quick inspection.

---

## Limitations & real-world extensions

- **Synthetic ≠ real.** The pipeline is validated on data whose structure we
  designed. On real EHR data we'd (1) drop external metrics and rely on
  stability + clinician review, (2) expect messier missingness and need MICE /
  model-based imputation, (3) watch for site/coding artifacts driving spurious
  clusters.
- **Feature weighting / selection.** Clinicians may weight symptoms and SDOH
  differently; consistent-clustering or supervised-informed weighting would help.
- **Mixed-data methods deserve more.** Gower + HDBSCAN (density-based, no fixed
  k, native noise handling) is a strong next step, as is a Gower→UMAP embedding.
- **Number of groups.** k=4 vs 5 shows metric selection is fragile near
  overlapping groups; a consensus/gap-statistic approach and clinician input
  would firm this up.
- **Actionability.** The end goal is targeted intervention (e.g. outreach to the
  under-resourced long-time-to-diagnosis cluster); groupings should ultimately be
  judged by whether they improve a downstream decision.

---

*Reproducibility:* everything is seeded (`--seed`, default 42). Re-running
`python run.py` regenerates all tables and figures deterministically.
