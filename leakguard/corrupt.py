"""Inject the problems real datasets have, with ground truth, so the audit can be scored.

A clean "production" set is held back before anything is corrupted: it is the stand-in
for the data the model will meet after deployment."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.model_selection import train_test_split


def base_dataset(name: str, seed: int) -> pd.DataFrame:
    if name == "breast_cancer":
        d = load_breast_cancer(as_frame=True)
        df = d.frame.rename(columns={"target": "label"})
        df.columns = [c.replace(" ", "_") for c in df.columns]
        return df
    if name == "synthetic_churn":
        X, y = make_classification(n_samples=6000, n_features=20, n_informative=8, n_redundant=4,
                                   weights=[0.8, 0.2], flip_y=0.0, class_sep=0.9, random_state=seed)
        df = pd.DataFrame(X, columns=[f"f{i:02d}" for i in range(X.shape[1])])
        df["label"] = y
        return df
    raise ValueError(name)


def corrupt(df: pd.DataFrame, seed: int, target="label", dup_rate=0.12, noise_rate=0.05, miss_rate=0.08,
            leak=True):
    rng = np.random.default_rng(seed)
    df = df.copy().reset_index(drop=True)
    truth = {}
    # label noise
    n_noise = int(noise_rate * len(df))
    flip = rng.choice(len(df), n_noise, replace=False)
    df.loc[flip, target] = 1 - df.loc[flip, target]
    truth["noisy_rows"] = sorted(map(int, flip))
    # leakage: a field recorded after the outcome (e.g. "retention_offer_sent"), 97% aligned with the label
    if leak:
        lk = df[target].values.copy().astype(float)
        mask = rng.random(len(df)) < 0.03
        lk[mask] = 1 - lk[mask]
        df["post_outcome_flag"] = lk + rng.normal(0, 0.05, len(df))
        truth["leak_column"] = "post_outcome_flag"
    # missing values in a few columns
    cols = [c for c in df.columns if c not in (target, "post_outcome_flag")]
    miss_cols = list(rng.choice(cols, 3, replace=False))
    for c in miss_cols:
        m = rng.random(len(df)) < miss_rate
        df.loc[m, c] = np.nan
    truth["missing_columns"] = miss_cols
    # exact duplicates (re-ingested records)
    n_dup = int(dup_rate * len(df))
    src = rng.choice(len(df), n_dup, replace=False)
    dups = df.loc[src].copy()
    df = pd.concat([df, dups], ignore_index=True)
    truth["duplicate_sources"] = sorted(map(int, src))
    perm = rng.permutation(len(df))
    df = df.iloc[perm].reset_index(drop=True)
    # map noisy row ids through the permutation (originals only)
    inv = {old: new for new, old in enumerate(perm)}
    truth["noisy_rows"] = sorted(inv[i] for i in truth["noisy_rows"])
    return df, truth


def make_case(name: str, seed: int, target="label"):
    clean = base_dataset(name, seed)
    work, production = train_test_split(clean, test_size=0.25, stratify=clean[target], random_state=seed)
    dirty, truth = corrupt(work, seed, target)
    return dirty, production.reset_index(drop=True), truth
