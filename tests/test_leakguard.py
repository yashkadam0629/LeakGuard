import numpy as np
import pandas as pd

from leakguard.audit import audit, duplicates, missing_values, split_overlap, target_leakage
from leakguard.corrupt import make_case
from leakguard.experiment import run


def small():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
    df["label"] = (df.a + rng.normal(0, 1, 200) > 0).astype(int)
    return df


def test_missing_values_found():
    df = small()
    df.loc[:30, "b"] = np.nan
    f = missing_values(df, "label")
    assert f and f[0].evidence["column"] == "b"


def test_duplicates_with_conflicting_labels():
    df = small()
    d = pd.concat([df, df.iloc[[0, 1]].assign(label=1 - df.label.iloc[[0, 1]].values)], ignore_index=True)
    f = duplicates(d, "label")[0]
    assert len(f.evidence["conflicting_groups"]) == 2


def test_overlap_between_train_and_test():
    df = small()
    f = split_overlap(df.iloc[:150], pd.concat([df.iloc[150:], df.iloc[:5]]), "label")
    assert f and f[0].severity == "high"


def test_leak_detected_and_clean_features_not_flagged():
    df = small()
    df["leak"] = df.label + np.random.default_rng(1).normal(0, 0.01, len(df))
    cols = {f.evidence["column"] for f in target_leakage(df, "label")}
    assert cols == {"leak"}


def test_clean_data_has_no_high_findings():
    assert not [f for f in audit(small(), "label") if f.severity == "high"]


def test_corruption_ground_truth():
    dirty, prod, truth = make_case("breast_cancer", 0)
    assert "post_outcome_flag" in dirty and "post_outcome_flag" not in prod
    assert len(truth["noisy_rows"]) > 0 and len(truth["missing_columns"]) == 3


def test_audit_closes_the_gap():
    r = run("synthetic_churn", 1)
    assert r["audit"]["leak_column_found"] and r["audit"]["overlap_found"]
    # the naive model overstates itself; the audited one does better where it matters
    assert r["naive"]["reported_auc"] - r["naive"]["production_auc"] > 0.05
    assert r["audited"]["production_auc"] > r["naive"]["production_auc"]


def test_cli_report(tmp_path):
    from leakguard.cli import markdown
    df = small()
    df["leak"] = df.label * 1.0
    md = markdown(audit(df, "label"), "x.csv", len(df), df.shape[1])
    assert "[HIGH] target_leakage" in md
