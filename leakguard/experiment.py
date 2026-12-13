"""Train two ways and compare what each *reports* with what it *gets* on clean production data.

naive:   random split of the dirty data, all columns, no checks
audited: findings from audit() applied: dedupe before split, drop leaking columns,
         drop rows flagged as label noise from training only, impute inside the pipeline
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .audit import audit
from .corrupt import make_case


def _fit_eval(train, test, prod, target, drop_cols=()):
    feats = [c for c in train.columns if c != target and c not in drop_cols]
    clf = HistGradientBoostingClassifier(random_state=0)   # handles missing values natively
    clf.fit(train[feats], train[target])
    rep = roc_auc_score(test[target], clf.predict_proba(test[feats])[:, 1])
    prod_x = prod.reindex(columns=feats)
    if "post_outcome_flag" in feats:
        # in production the post-outcome field does not exist yet at prediction time
        prod_x["post_outcome_flag"] = np.nan
    real = roc_auc_score(prod[target], clf.predict_proba(prod_x)[:, 1])
    return rep, real


def run(name: str, seed: int, target="label"):
    dirty, prod, truth = make_case(name, seed, target)
    # naive
    tr, te = train_test_split(dirty, test_size=0.25, stratify=dirty[target], random_state=seed)
    naive_rep, naive_real = _fit_eval(tr, te, prod, target)
    # audited
    findings = audit(dirty, target, tr, te)
    leak_cols = [f.evidence["column"] for f in findings if f.check == "target_leakage"]
    noisy = set()
    for f in findings:
        if f.check == "label_noise":
            noisy = set(f.evidence["suspect_index"])
    feats = dirty.drop(columns=[target])
    keep = ~feats.round(8).duplicated()
    dedup = dirty[keep]
    tr2, te2 = train_test_split(dedup, test_size=0.25, stratify=dedup[target], random_state=seed)
    tr2 = tr2[~tr2.index.isin(noisy)]
    aud_rep, aud_real = _fit_eval(tr2, te2, prod, target, drop_cols=leak_cols)
    # how well did the audit find what was injected?
    found_noise = noisy & set(truth["noisy_rows"])
    checks = {f.check for f in findings}
    return {
        "dataset": name, "seed": seed,
        "naive": {"reported_auc": round(naive_rep, 4), "production_auc": round(naive_real, 4),
                  "gap": round(naive_rep - naive_real, 4)},
        "audited": {"reported_auc": round(aud_rep, 4), "production_auc": round(aud_real, 4),
                    "gap": round(aud_rep - aud_real, 4)},
        "audit": {
            "leak_column_found": truth.get("leak_column") in leak_cols,
            "other_columns_flagged_as_leak": [c for c in leak_cols if c != truth.get("leak_column")],
            "overlap_found": "train_test_overlap" in checks,
            "missing_columns_found": sorted(set(truth["missing_columns"]) & {f.evidence.get("column") for f in findings
                                                                            if f.check == "missing_values"})
            == sorted(truth["missing_columns"]),
            "label_noise_precision": round(len(found_noise) / len(noisy), 4) if noisy else None,
            "label_noise_recall": round(len(found_noise) / len(truth["noisy_rows"]), 4),
        },
    }
