import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from credit_pipeline import (
    ORIGINATION_FEATURES,
    POST_ORIGINATION_LEAKAGE_COLS,
    build_underwriting_pipeline,
    evaluate_origination_model,
    filter_resolved_loans,
    make_underwriting_decision,
    select_origination_features,
)


def _synthetic_lending_club(n: int = 400, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    int_rate = rng.uniform(6.0, 26.0, size=n)
    dti = rng.uniform(2.0, 42.0, size=n)
    annual_inc = rng.uniform(30000.0, 160000.0, size=n)
    revol_util = rng.uniform(5.0, 95.0, size=n)
    loan_amnt = rng.uniform(3000.0, 35000.0, size=n)

    logits = (
        -4.2
        + 0.14 * int_rate
        + 0.05 * dti
        + 0.015 * revol_util
        - 0.000012 * annual_inc
        + rng.normal(0, 0.5, size=n)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    defaults = rng.binomial(1, probs)

    statuses = np.where(defaults == 1, "Charged Off", "Fully Paid")
    # Inject active 'Current' loans that must be excluded from resolved training
    statuses[:30] = "Current"

    return pd.DataFrame(
        {
            "loan_amnt": loan_amnt,
            "int_rate": int_rate,
            "installment": loan_amnt / 36.0,
            "annual_inc": annual_inc,
            "dti": dti,
            "revol_util": revol_util,
            "term": rng.choice(["36 months", "60 months"], size=n),
            "grade": rng.choice(["A", "B", "C", "D", "E"], size=n),
            "home_ownership": rng.choice(["RENT", "MORTGAGE", "OWN"], size=n),
            "purpose": rng.choice(["debt_consolidation", "credit_card", "home_improvement"], size=n),
            # Post-origination leakage columns that MUST be stripped automatically
            "total_pymnt": np.where(defaults == 1, loan_amnt * 0.2, loan_amnt * 1.15),
            "out_prncp": np.where(statuses == "Current", loan_amnt * 0.6, 0.0),
            "recoveries": np.where(defaults == 1, 950.0, 0.0),
            "last_pymnt_amnt": np.where(defaults == 1, 0.0, 420.0),
            "debt_settlement_flag": np.where(defaults == 1, "Y", "N"),
            "loan_status": statuses,
        }
    )


def test_allowlist_and_blocklist_are_strictly_disjoint():
    assert set(ORIGINATION_FEATURES).isdisjoint(POST_ORIGINATION_LEAKAGE_COLS)


def test_select_origination_features_strips_post_origination_leakage():
    df = _synthetic_lending_club(60)
    X = select_origination_features(df)
    for col in ("total_pymnt", "out_prncp", "recoveries", "last_pymnt_amnt", "debt_settlement_flag"):
        assert col not in X.columns
    assert "int_rate" in X.columns
    assert "dti" in X.columns


def test_filter_resolved_loans_excludes_current_status():
    df = _synthetic_lending_club(100)
    resolved, y = filter_resolved_loans(df)
    assert "Current" not in set(resolved["loan_status"])
    assert len(resolved) == 70
    assert set(y.unique()).issubset({0, 1})


def test_pipeline_handles_unseen_categories_and_missing_values():
    df = _synthetic_lending_club(180)
    resolved, y = filter_resolved_loans(df)
    X = select_origination_features(resolved)
    X.loc[X.index[:5], "dti"] = np.nan

    pipe = build_underwriting_pipeline(
        numeric_cols=["loan_amnt", "int_rate", "installment", "annual_inc", "dti", "revol_util"],
        categorical_cols=["term", "grade", "home_ownership", "purpose"],
        use_smote=True,
    )
    pipe.fit(X.iloc[:120], y.iloc[:120])

    test_batch = X.iloc[120:].copy()
    test_batch.loc[test_batch.index[0], "purpose"] = "unseen_new_purpose"
    probs = pipe.predict_proba(test_batch)[:, 1]
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_evaluate_origination_model_returns_realistic_metrics():
    df = _synthetic_lending_club(450)
    metrics = evaluate_origination_model(df, test_size=0.25, use_smote=True, random_state=42)
    assert metrics["n_test"] > 0
    assert 0.55 <= metrics["roc_auc"] <= 0.99
    assert 0.0 <= metrics["brier"] <= 0.5


def test_underwriting_decision_policy_bands():
    assert make_underwriting_decision(0.05) == "APPROVE"
    assert make_underwriting_decision(0.18) == "MANUAL_REVIEW"
    assert make_underwriting_decision(0.35) == "DECLINE"
