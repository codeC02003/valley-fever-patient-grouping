# Valley Fever Patient Grouping

This is my submission for Project Option 2. The task is to take structured
patient data (symptoms and social determinants of health) and automatically
group similar patients together, then argue how you'd judge whether the groups
are any good.

Most of the interesting work here isn't the clustering call itself, which is a
few lines of scikit-learn. It's the decisions around it: how to handle a mix of
data types, which algorithm's assumptions actually fit the data, and how to
evaluate groupings when you have no ground truth to check against. I've tried to
make those decisions explicit rather than burying them.

## What it does

Running `python run.py` generates a synthetic cohort of Valley Fever patients,
selects a number of clusters, compares several clustering methods, checks how
stable the result is, and writes out a profile of each patient group along with
figures. A short summary:

- Synthetic data comes from five clinically-motivated patient types, with the
  true type held out and used only to check the results afterward.
- Features are preprocessed by type (numeric, ordinal, binary, categorical),
  and there's a from-scratch Gower distance for the methods that work directly
  on mixed data.
- Five clustering methods are compared: K-Means, Ward, Gaussian mixture,
  agglomerative on Gower distance, and K-Prototypes.
- `k` is chosen from internal metrics, and the chosen solution is checked with
  bootstrap stability and (since the data is synthetic) agreement with the true
  patient types.
- Each cluster is turned into a readable profile so a person can judge whether
  it means anything.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

The run prints the k-selection scan, the method comparison, the stability
result, and the cluster profiles to the console, and writes tables and figures
into `outputs/`.

There are a few flags if you want to poke at it:

| flag | default | meaning |
|------|---------|---------|
| `--n` | 600 | number of synthetic patients |
| `--seed` | 42 | random seed |
| `--kmin` / `--kmax` | 2 / 8 | range of k to scan |
| `--missing` | 0.0 | fraction of cells to blank out, to test missing-data handling |

```bash
python run.py --n 1000 --seed 7
python run.py --missing 0.10
```

Each module also runs on its own if you want to inspect one piece, e.g.
`cd src && python -m valley_fever.clustering`.

## Design choices

**Synthetic data from patient types, not random features.** Since real patient
data isn't available, I generate it. The important part is that I generate it
from five patient types rather than sampling each feature independently.
Independent features would produce no real groups to find, which would make the
whole exercise circular. The five types (defined in `src/valley_fever/data.py`)
are roughly: severe-pulmonary-under-resourced, mild-well-resourced,
chronic-disseminated, occupational-working-poor, and older-comorbid. I keep the
type label hidden from the algorithms and only use it at the end to check
whether the clustering recovered something sensible.

I also spread the distinguishing signal across different features for different
types. Some types differ mainly in their symptoms, others mainly in their social
determinants. That forces the pipeline to use the whole feature space instead of
latching onto one obvious variable.

**Handling the data types properly.** This was the decision I spent the most
time on. The features are a mix: numeric (age, symptom duration), ordinal
(severity and the SDOH scales), binary (individual symptoms), and categorical
(employment, occupation, insurance). If you one-hot everything and run K-Means on
the raw values, two things go wrong: the large numeric columns dominate the
Euclidean distance, and an ordinal like education gets torn into unordered
dummies. So each type is handled separately in `preprocessing.py`:

- numeric: median-impute, then z-score so no single column dominates
- ordinal: median-impute, then scale to [0, 1] to keep the ordering
- binary: leave as 0/1
- categorical: one-hot

**Comparing methods instead of picking one.** Different algorithms assume
different things about cluster shape, so I fit several and let the metrics
decide (`clustering.py`): K-Means (spherical clusters, fast baseline),
agglomerative Ward (hierarchical, no sphericity assumption), Gaussian mixture
(soft assignments, gives per-patient membership probabilities), agglomerative on
Gower distance, and K-Prototypes (works on the raw mixed table directly).

**A hand-written Gower distance.** For the mixed-data methods I implemented Gower
distance directly (`preprocessing.gower_matrix`) rather than pulling in another
dependency. It averages a per-feature dissimilarity across all columns and drops
missing values pairwise, so every feature type gets an equal say. Writing it out
also keeps it transparent, which matters more than saving a few lines.

## Assumptions

- The synthetic data is a stand-in for the shape of real intake data (types,
  ranges, rough correlations), calibrated from what's known about
  Coccidioidomycosis rather than from a real dataset.
- When I inject missing values I treat them as missing-completely-at-random. Real
  data is usually not that clean and would need more careful imputation.
- All features are weighted equally to start. A clinician might reasonably weight
  some symptoms or determinants more heavily.
- The algorithms don't know the number of true groups. `k` is chosen from the
  data and only sanity-checked against the held-out truth.

## Evaluating the groups

The exercise asks specifically how you'd judge quality and usefulness. The catch
is that in a real setting there's no ground truth, so I lean on three separate
checks (`evaluation.py`):

1. Internal metrics, no labels needed: silhouette, Davies-Bouldin, and
   Calinski-Harabasz. These drive the choice of `k` and the ranking of methods.
2. Stability, also no labels: re-cluster 20 bootstrap subsamples and measure how
   much the assignments agree with the full-data result (via ARI). A grouping
   that reshuffles every time you resample isn't a real grouping, however good
   its silhouette looks.
3. Agreement with the true types. This one needs labels, so it only works here
   because the data is synthetic. In practice it would be replaced by a
   clinician looking at the profiles and saying whether they make sense.

Usefulness is a judgment call on top of that, which is what `profiling.py` is
for. A grouping is useful if it's interpretable, stable, and points to something
you could act on, not just if the clusters are far apart in feature space. Each
cluster is described by the features that most set it apart from the rest of the
cohort.

## Results

On the default run (seed 42), the silhouette score is highest at k=4, even
though there are really five patient types. The method comparison at k=4:

| method | space | silhouette | davies-bouldin | ARI | AMI |
|---|---|---|---|---|---|
| kmeans | vector | 0.185 | 1.706 | 0.657 | 0.725 |
| agglomerative_ward | vector | 0.179 | 1.692 | 0.662 | 0.748 |
| kprototypes | raw | 0.144 | 2.043 | 0.436 | 0.499 |
| agglomerative_gower | gower | 0.124 | 2.018 | 0.534 | 0.661 |
| gmm | vector | 0.112 | 2.102 | 0.481 | 0.568 |

K-Means and Ward come out ahead on both the internal and the external metrics.
Bootstrap stability for the winner is around 0.97, so the partition barely moves
when you resample, which is reassuring.

The k=4-vs-5 gap is worth dwelling on rather than hiding. Two of the types,
severe-pulmonary-under-resourced and occupational-working-poor, overlap a lot in
feature space (both are respiratory and under-resourced), so the metrics prefer
to merge them into one cluster. You can see this in
`outputs/figures/02_pca_projection.png`, where those two point clouds sit right
on top of each other. It isn't a bug so much as a real property of the data, and
it's a good reminder not to trust a single metric. If splitting those two groups
mattered clinically, you'd probably use a targeted feature like occupation to do
it rather than relying on the unsupervised score.

The four groups that come out (from `outputs/tables/cluster_report.txt`):

- Under-resourced respiratory (~39%): low access, support, and education,
  often employed outdoors and uninsured, long time to diagnosis. This is the
  cluster that absorbs the two overlapping types.
- Older / retired (~18%): around 70, retired, public insurance, good access,
  quick diagnosis.
- Mild / well-resourced (~30%): low severity, strong support and access,
  private insurance, fast diagnosis.
- Chronic / disseminated (~13%): joint pain and skin lesions, very long symptom
  duration and time to diagnosis.

`outputs/figures/05_profile_heatmap.png` shows all of this at a glance.

One more thing worth flagging: the silhouette choice of `k` is sensitive to the
seed. Most seeds give k=4, but some (e.g. `--seed 99`) collapse to k=2 with much
lower stability. That's the same overlap problem showing up more strongly, and
it's exactly the kind of thing the stability check is there to catch. The real
fix would be to choose `k` by consensus across many seeds and resamples rather
than from one silhouette curve.

## Figures

All written to `outputs/figures/`:

| file | what it shows |
|---|---|
| `01_k_selection.png` | inertia and silhouette across values of k |
| `02_pca_projection.png` | PCA scatter, discovered clusters next to true types |
| `03_silhouette.png` | per-sample silhouette |
| `04_method_comparison.png` | methods scored on silhouette, ARI, AMI |
| `05_profile_heatmap.png` | standardized feature means per cluster |

## Layout

```
valley-fever-clustering/
├── run.py                  end-to-end pipeline
├── requirements.txt
├── src/valley_fever/
│   ├── data.py             synthetic generator and feature schema
│   ├── preprocessing.py    type-aware preprocessing and Gower distance
│   ├── clustering.py       the five clustering methods
│   ├── evaluation.py       metrics, k-selection, stability
│   ├── profiling.py        cluster profiles / personas
│   └── viz.py              figures
└── outputs/                tables and figures (regenerated by run.py)
```

## Limitations and where I'd take it next

- The whole thing is validated on data I designed. On real EHR data I'd drop the
  external metric entirely, rely on stability plus clinician review, expect
  messier missingness that needs proper imputation (e.g. MICE), and watch out for
  coding or site artifacts creating fake clusters.
- Features are weighted equally here. Letting clinical knowledge weight them, or
  learning weights, would likely help.
- The mixed-data side could go further. Gower distance feeding HDBSCAN
  (density-based, no fixed k, handles noise) is a natural next step.
- The k=4-vs-5 issue shows that picking `k` from one metric on one sample is
  fragile near overlapping groups. Consensus selection across seeds plus a
  clinician's input would firm it up.
- Ultimately the groups should be judged by whether they help a real decision,
  like targeting outreach to the under-resourced, slow-to-diagnosis cluster.

Everything is seeded, so re-running `python run.py` reproduces the same tables
and figures.
