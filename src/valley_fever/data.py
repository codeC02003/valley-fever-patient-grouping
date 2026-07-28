"""Synthetic Valley Fever patient data generator.

Why synthetic data?
--------------------
The exercise asks us to group patients by symptoms and social determinants of
health (SDOH). Real clinical data is protected and unavailable, so we generate
realistic synthetic patients. Crucially, we generate them from a small set of
latent *archetypes* (clinical + social personas). This gives us two things:

1. A realistic mixed-type feature space (numeric, ordinal, categorical, binary)
   that mirrors what an EHR + social-history intake would produce.
2. A hidden ground-truth label for each patient. We NEVER feed this label to the
   clustering algorithms. Instead we hold it out and use it to *validate* that
   our unsupervised methods recover clinically meaningful structure (via ARI /
   AMI). In a real deployment we would not have this luxury, which is exactly
   why the evaluation module also leans on internal metrics + stability +
   clinical face validity.

Domain notes (Coccidioidomycosis / "Valley Fever")
--------------------------------------------------
Endemic fungal infection of the US Southwest (esp. Arizona/California). Clinical
course ranges from asymptomatic, to a self-limiting flu-like illness, to severe
pneumonia, to disseminated disease (skin, joints, CNS). Outcomes and time-to-care
are strongly modulated by social determinants (housing, employment, access to
care), which is precisely the intersection this exercise targets.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Feature schema. Keeping the "type" of every column explicit is a design
# choice: downstream preprocessing, distance metrics, and profiling all depend
# on knowing whether a column is numeric, ordinal, categorical, or binary.
# ---------------------------------------------------------------------------

SYMPTOM_COLS = [
    "cough",
    "fever",
    "fatigue",
    "chest_pain",
    "night_sweats",
    "shortness_of_breath",
    "joint_pain",
    "skin_lesions",  # marker of dissemination
    "headache",
    "weight_loss",
]

# Ordinal clinical/social scales (higher = "more" of the named quantity).
ORDINAL_COLS = {
    "symptom_severity": (0, 3),        # 0 none .. 3 severe
    "housing_stability": (0, 3),       # 0 unstable/homeless .. 3 very stable
    "education": (0, 3),               # 0 < HS, 1 HS, 2 some college, 3 degree
    "social_support": (0, 4),          # 0 isolated .. 4 strong network
    "access_to_care": (0, 3),          # 0 none .. 3 excellent
}

NUMERIC_COLS = ["age", "symptom_duration_days", "time_to_diagnosis_days"]

CATEGORICAL_COLS = {
    "employment_status": ["employed", "unemployed", "disabled", "retired"],
    "occupation_risk": ["outdoor_high", "outdoor_low", "indoor", "none"],
    "insurance": ["private", "public", "uninsured"],
}

# All binary symptom columns are 0/1.
FEATURE_TYPES = {
    **{c: "binary" for c in SYMPTOM_COLS},
    **{c: "ordinal" for c in ORDINAL_COLS},
    **{c: "numeric" for c in NUMERIC_COLS},
    **{c: "categorical" for c in CATEGORICAL_COLS},
}


@dataclass
class Archetype:
    """A latent patient persona used to synthesize a coherent subgroup.

    Each field encodes the *tendency* of that persona; individual patients are
    drawn stochastically around these tendencies so clusters overlap realistically
    (real patient groups are not cleanly separated).
    """

    name: str
    weight: float                       # relative prevalence in the population
    symptom_prob: dict                  # P(symptom present) per symptom
    severity_mean: float                # mean of ordinal symptom_severity
    age_mean: float
    age_sd: float
    duration_mean: float                # symptom duration (days)
    time_to_dx_mean: float              # time-to-diagnosis (days) — care-access proxy
    sdoh: dict                          # mean level for each ordinal SDOH scale
    employment_probs: dict
    occupation_probs: dict
    insurance_probs: dict


def _p(present, absent_fill=0.05):
    """Helper to build a symptom-probability dict with a low baseline."""
    base = {c: absent_fill for c in SYMPTOM_COLS}
    base.update(present)
    return base


# ---------------------------------------------------------------------------
# Five clinically-motivated archetypes. These are deliberately designed so the
# separating structure lives in DIFFERENT feature groups for different pairs:
# some archetypes differ mainly by symptoms, others mainly by SDOH. That stress-
# tests whether the pipeline uses the whole feature space, not just the loudest
# signal.
# ---------------------------------------------------------------------------

ARCHETYPES = [
    Archetype(
        name="mild_well_resourced",
        weight=0.28,
        symptom_prob=_p({"fatigue": 0.5, "cough": 0.4, "headache": 0.3, "fever": 0.25}),
        severity_mean=0.7,
        age_mean=41, age_sd=12,
        duration_mean=12, time_to_dx_mean=9,
        sdoh=dict(housing_stability=2.7, education=2.6, social_support=3.2, access_to_care=2.7),
        employment_probs={"employed": 0.82, "unemployed": 0.06, "disabled": 0.04, "retired": 0.08},
        occupation_probs={"outdoor_high": 0.05, "outdoor_low": 0.20, "indoor": 0.65, "none": 0.10},
        insurance_probs={"private": 0.80, "public": 0.15, "uninsured": 0.05},
    ),
    Archetype(
        name="severe_pulmonary_under_resourced",
        weight=0.20,
        symptom_prob=_p({
            "cough": 0.9, "fever": 0.8, "shortness_of_breath": 0.85, "chest_pain": 0.7,
            "night_sweats": 0.65, "fatigue": 0.8, "weight_loss": 0.55,
        }),
        severity_mean=2.6,
        age_mean=52, age_sd=14,
        duration_mean=45, time_to_dx_mean=52,
        sdoh=dict(housing_stability=0.7, education=1.0, social_support=1.0, access_to_care=0.6),
        employment_probs={"employed": 0.30, "unemployed": 0.45, "disabled": 0.20, "retired": 0.05},
        occupation_probs={"outdoor_high": 0.35, "outdoor_low": 0.30, "indoor": 0.20, "none": 0.15},
        insurance_probs={"private": 0.10, "public": 0.45, "uninsured": 0.45},
    ),
    Archetype(
        name="chronic_disseminated",
        weight=0.15,
        symptom_prob=_p({
            "joint_pain": 0.85, "skin_lesions": 0.7, "fatigue": 0.75, "weight_loss": 0.6,
            "night_sweats": 0.55, "headache": 0.45, "fever": 0.4,
        }),
        severity_mean=2.2,
        age_mean=49, age_sd=15,
        duration_mean=120, time_to_dx_mean=70,
        sdoh=dict(housing_stability=1.8, education=1.8, social_support=2.0, access_to_care=1.8),
        employment_probs={"employed": 0.40, "unemployed": 0.25, "disabled": 0.30, "retired": 0.05},
        occupation_probs={"outdoor_high": 0.20, "outdoor_low": 0.25, "indoor": 0.45, "none": 0.10},
        insurance_probs={"private": 0.40, "public": 0.45, "uninsured": 0.15},
    ),
    Archetype(
        name="occupational_working_poor",
        weight=0.22,
        symptom_prob=_p({
            "cough": 0.7, "fatigue": 0.65, "chest_pain": 0.45, "fever": 0.5,
            "shortness_of_breath": 0.5, "night_sweats": 0.4,
        }),
        severity_mean=1.7,
        age_mean=38, age_sd=10,
        duration_mean=30, time_to_dx_mean=40,
        # Distinctive SDOH signature: employed but low education/support/access.
        sdoh=dict(housing_stability=1.5, education=0.8, social_support=1.3, access_to_care=1.1),
        employment_probs={"employed": 0.85, "unemployed": 0.08, "disabled": 0.04, "retired": 0.03},
        occupation_probs={"outdoor_high": 0.70, "outdoor_low": 0.22, "indoor": 0.06, "none": 0.02},
        insurance_probs={"private": 0.20, "public": 0.30, "uninsured": 0.50},
    ),
    Archetype(
        name="older_comorbid",
        weight=0.15,
        symptom_prob=_p({
            "fatigue": 0.75, "shortness_of_breath": 0.6, "cough": 0.6, "weight_loss": 0.5,
            "joint_pain": 0.5, "chest_pain": 0.4,
        }),
        severity_mean=2.0,
        age_mean=71, age_sd=8,
        duration_mean=35, time_to_dx_mean=25,
        sdoh=dict(housing_stability=2.4, education=2.0, social_support=2.4, access_to_care=2.6),
        employment_probs={"employed": 0.08, "unemployed": 0.05, "disabled": 0.12, "retired": 0.75},
        occupation_probs={"outdoor_high": 0.05, "outdoor_low": 0.15, "indoor": 0.30, "none": 0.50},
        insurance_probs={"private": 0.45, "public": 0.53, "uninsured": 0.02},
    ),
]


def _draw_categorical(rng, probs: dict) -> str:
    labels = list(probs.keys())
    p = np.array(list(probs.values()), dtype=float)
    p = p / p.sum()
    return rng.choice(labels, p=p)


def _draw_ordinal(rng, mean: float, lo: int, hi: int, spread: float = 0.9) -> int:
    """Draw a bounded ordinal value around a target mean via a clipped normal."""
    val = rng.normal(mean, spread)
    return int(np.clip(round(val), lo, hi))


def generate_patients(
    n: int = 600,
    seed: int = 42,
    missing_rate: float = 0.0,
) -> tuple[pd.DataFrame, pd.Series]:
    """Generate a synthetic Valley Fever patient cohort.

    Parameters
    ----------
    n : number of patients.
    seed : RNG seed for full reproducibility (design choice: never rely on
        `Math.random`-style nondeterminism in a research pipeline).
    missing_rate : fraction of cells to blank out, to optionally exercise the
        missing-data handling in preprocessing (real intake data is incomplete).

    Returns
    -------
    (X, y_true) where X is the feature DataFrame and y_true is the hidden
    archetype label held out for external validation only.
    """
    rng = np.random.default_rng(seed)

    weights = np.array([a.weight for a in ARCHETYPES], dtype=float)
    weights /= weights.sum()
    assignments = rng.choice(len(ARCHETYPES), size=n, p=weights)

    rows = []
    labels = []
    for idx in assignments:
        arch = ARCHETYPES[idx]
        row = {}

        # Symptoms (binary) drawn from persona-specific probabilities.
        n_symptoms = 0
        for s in SYMPTOM_COLS:
            present = int(rng.random() < arch.symptom_prob[s])
            row[s] = present
            n_symptoms += present

        # Ordinal symptom severity, nudged up if many symptoms present.
        sev_lo, sev_hi = ORDINAL_COLS["symptom_severity"]
        sev = _draw_ordinal(rng, arch.severity_mean + 0.1 * (n_symptoms - 3), sev_lo, sev_hi)
        row["symptom_severity"] = sev

        # Numeric fields.
        row["age"] = float(np.clip(rng.normal(arch.age_mean, arch.age_sd), 5, 95))
        row["symptom_duration_days"] = float(max(1, rng.normal(arch.duration_mean, arch.duration_mean * 0.4)))
        row["time_to_diagnosis_days"] = float(max(1, rng.normal(arch.time_to_dx_mean, arch.time_to_dx_mean * 0.5)))

        # Ordinal SDOH scales.
        for col, (lo, hi) in ORDINAL_COLS.items():
            if col == "symptom_severity":
                continue
            row[col] = _draw_ordinal(rng, arch.sdoh[col], lo, hi)

        # Categorical SDOH / demographics.
        row["employment_status"] = _draw_categorical(rng, arch.employment_probs)
        row["occupation_risk"] = _draw_categorical(rng, arch.occupation_probs)
        row["insurance"] = _draw_categorical(rng, arch.insurance_probs)

        rows.append(row)
        labels.append(arch.name)

    X = pd.DataFrame(rows)
    # Stable column ordering: symptoms, ordinals, numerics, categoricals.
    ordered = (
        SYMPTOM_COLS
        + list(ORDINAL_COLS.keys())
        + NUMERIC_COLS
        + list(CATEGORICAL_COLS.keys())
    )
    X = X[ordered]

    # Optionally inject missingness (MCAR) to mirror messy intake data.
    if missing_rate > 0:
        mask = rng.random(X.shape) < missing_rate
        X = X.mask(mask)

    y_true = pd.Series(labels, name="archetype")
    return X, y_true


if __name__ == "__main__":
    X, y = generate_patients()
    print(X.head())
    print("\nShape:", X.shape)
    print("\nTrue group prevalence:")
    print(y.value_counts(normalize=True).round(3))
