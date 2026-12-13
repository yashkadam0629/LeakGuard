"""Audit a tabular dataset and a proposed train/test split before trusting any metric.

Each check returns a finding with severity, evidence (columns, row ids, numbers) and a
suggested fix. The checks target the problems that make offline results look better than
they will be in production."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score


@dataclass
class Finding:
    check: str
    severity: str            # high | medium | low
    message: str
    evidence: dict = field(default_factory=dict)
    fix: str = ""


def _row_hash(df: pd.DataFrame) -> pd.Series:
    return pd.util.hash_pandas_object(df.round(8), index=False)


def missing_values(df, target, threshold=0.0):
    out = []
    miss = df.drop(columns=[target]).isna().mean()
    for c, r in miss[miss > threshold].sort_values(ascending=False).items():
        sev = "high" if r > 0.3 else "medium" if r > 0.05 else "low"
        out.append(Finding("missing_values", sev, f"{c}: {r:.1%} missing", {"column": c, "rate": round(float(r), 4)},
                           "impute inside the training pipeline (fit on train only) or drop the column"))
    return out


def duplicates(df, target):
    feats = df.drop(columns=[target])
    h = _row_hash(feats)
    dup = h.duplicated(keep=False)
    out = []
    if dup.any():
        groups = h[dup].groupby(h[dup]).apply(lambda s: list(s.index)).tolist()
        conflicting = [g for g in groups if df.loc[g, target].nunique() > 1]
        out.append(Finding("duplicates", "medium", f"{int(dup.sum())} rows share identical features "
                           f"({len(groups)} groups, {len(conflicting)} with conflicting labels)",
                           {"groups": groups[:10], "conflicting_groups": conflicting[:10]},
                           "drop exact duplicates before splitting; review conflicting labels"))
    return out


def split_overlap(train, test, target):
    ht = set(_row_hash(train.drop(columns=[target])))
    hs = _row_hash(test.drop(columns=[target]))
    leaked = hs[hs.isin(ht)]
    if len(leaked):
        return [Finding("train_test_overlap", "high",
                        f"{len(leaked)} test rows ({len(leaked) / len(test):.1%}) also appear in train",
                        {"test_rows": list(map(int, leaked.index[:20]))},
                        "deduplicate before splitting, or split by entity/group id")]
    return []


def target_leakage(df, target, auc_threshold=0.95):
    """A single feature that predicts the label almost perfectly on its own is more often a
    leak (a field filled in after the outcome) than a miracle."""
    y = df[target].values
    out = []
    for c in df.columns.drop(target):
        x = pd.to_numeric(df[c], errors="coerce")
        if x.isna().all():
            continue
        x = x.fillna(x.median()).values
        auc = roc_auc_score(y, x)
        auc = max(auc, 1 - auc)
        if auc >= auc_threshold:
            out.append(Finding("target_leakage", "high", f"{c} alone separates the classes (AUC {auc:.3f})",
                               {"column": c, "single_feature_auc": round(float(auc), 4)},
                               "check when this field is recorded; if after the outcome, remove it"))
    return out


def label_noise(df, target, seed=0, threshold=0.8):
    """Rows whose out-of-fold predicted probability strongly disagrees with their label
    (confident-learning style). These are candidates for relabelling, not automatic drops."""
    X = df.drop(columns=[target]).apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median())
    y = df[target].values
    clf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    p = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")
    p_label = p[np.arange(len(y)), y]
    sus = np.where(p_label < 1 - threshold)[0]
    out = []
    if len(sus):
        out.append(Finding("label_noise", "medium",
                           f"{len(sus)} rows ({len(sus) / len(y):.1%}) have labels the model confidently disagrees with",
                           {"rows": list(map(int, df.index[sus][:30])),
                            "suspect_index": list(map(int, df.index[sus]))},
                           "send these rows for review before training"))
    return out


def class_balance(df, target):
    vc = df[target].value_counts(normalize=True)
    if vc.min() < 0.1:
        return [Finding("class_imbalance", "low", f"minority class is {vc.min():.1%} of rows",
                        {"distribution": {str(k): round(float(v), 4) for k, v in vc.items()}},
                        "use stratified splits and report PR-AUC / recall, not only accuracy")]
    return []


def audit(df: pd.DataFrame, target: str, train: pd.DataFrame | None = None, test: pd.DataFrame | None = None):
    findings = []
    findings += missing_values(df, target)
    findings += duplicates(df, target)
    if train is not None and test is not None:
        findings += split_overlap(train, test, target)
    leaks = target_leakage(df, target)
    findings += leaks
    # noise is judged without leaking columns (a leak derived from the label "explains" wrong labels)
    # and without duplicate rows (a duplicate in another fold would vouch for its own label)
    leak_cols = [f.evidence["column"] for f in leaks]
    base = df.drop(columns=leak_cols)
    base = base[~_row_hash(base.drop(columns=[target])).duplicated()]
    findings += label_noise(base.dropna(axis=1, how="all"), target)
    findings += class_balance(df, target)
    order = {"high": 0, "medium": 1, "low": 2}
    return sorted(findings, key=lambda f: order[f.severity])


def to_dicts(findings):
    return [asdict(f) for f in findings]
