"""Leakage-free origination-time credit underwriting pipeline for Lending Club data."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

# Strict allowlist of Lending Club attributes known at application / origination time.
ORIGINATION_NUMERIC_FEATURES: List[str] = [
    "loan_amnt",
    "int_rate",
    "installment",
    "annual_inc",
    "dti",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "mort_acc",
    "pub_rec_bankruptcies",
]

ORIGINATION_CATEGORICAL_FEATURES: List[str] = [
    "term",
    "grade",
    "sub_grade",
    "emp_length",
    "home_ownership",
    "purpose",
    "verification_status",
]

ORIGINATION_FEATURES: List[str] = (
    ORIGINATION_NUMERIC_FEATURES + ORIGINATION_CATEGORICAL_FEATURES
)

# Explicit blocklist of post-origination payment/settlement columns that cause target leakage.
POST_ORIGINATION_LEAKAGE_COLS = frozenset(
    {
        "out_prncp",
        "out_prncp_inv",
        "total_pymnt",
        "total_pymnt_inv",
        "total_rec_prncp",
        "total_rec_int",
        "total_rec_late_fee",
        "recoveries",
        "collection_recovery_fee",
        "last_pymnt_d",
        "last_pymnt_amnt",
        "next_pymnt_d",
        "last_credit_pull_d",
        "debt_settlement_flag",
        "debt_settlement_flag_date",
        "settlement_status",
        "settlement_date",
        "settlement_amount",
        "settlement_percentage",
        "settlement_term",
        "hardship_flag",
        "hardship_type",
        "hardship_status",
        "hardship_start_date",
        "hardship_end_date",
        "payment_plan_start_date",
    }
)

RESOLVED_PAID_STATUSES = frozenset({"Fully Paid"})
RESOLVED_DEFAULT_STATUSES = frozenset({"Charged Off", "Default"})


def filter_resolved_loans(
    df: pd.DataFrame, status_col: str = "loan_status"
) -> Tuple[pd.DataFrame, pd.Series]:
    """Filter dataset strictly to resolved outcomes (Fully Paid vs Charged Off/Default)."""
    if status_col not in df.columns:
        raise ValueError(f"Expected target column '{status_col}' in dataframe.")

    valid_mask = df[status_col].isin(RESOLVED_PAID_STATUSES | RESOLVED_DEFAULT_STATUSES)
    resolved = df.loc[valid_mask].copy()
    target = resolved[status_col].isin(RESOLVED_DEFAULT_STATUSES).astype(int)
    return resolved, target


def select_origination_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return only origination-time features, strictly excluding post-origination leakage."""
    available = [col for col in ORIGINATION_FEATURES if col in df.columns]
    leaked = set(available) & POST_ORIGINATION_LEAKAGE_COLS
    if leaked:
        raise RuntimeError(f"Leakage columns detected in allowlist: {sorted(leaked)}")
    if not available:
        raise ValueError("No valid origination-time features found in dataframe.")
    return df[available].copy()


def build_underwriting_pipeline(
    numeric_cols: List[str],
    categorical_cols: List[str],
    use_smote: bool = True,
    random_state: int = 42,
) -> ImbPipeline:
    """Build a fold-isolated preprocessing + optional SMOTE + GBDT pipeline."""
    transformers = []
    if numeric_cols:
        transformers.append(
            ("num", SimpleImputer(strategy="median"), numeric_cols)
        )
    if categorical_cols:
        cat_pipe = Pipeline(
            steps=[
                ("impute", SimpleImputer(strategy="most_frequent")),
                (
                    "encode",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    if LGBMClassifier is not None:
        clf = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            random_state=random_state,
            verbose=-1,
        )
    else:
        clf = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=31,
            random_state=random_state,
        )

    steps = [("prep", preprocessor)]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=random_state)))
    steps.append(("clf", clf))
    return ImbPipeline(steps=steps)


def make_underwriting_decision(pd_score: float) -> str:
    """Map predicted default probability into credit policy decision bands."""
    if pd_score < 0.12:
        return "APPROVE"
    if pd_score <= 0.28:
        return "MANUAL_REVIEW"
    return "DECLINE"


def evaluate_origination_model(
    df: pd.DataFrame,
    test_size: float = 0.2,
    use_smote: bool = True,
    random_state: int = 42,
) -> Dict[str, float]:
    """Split strictly before imputation/encoding/SMOTE and report untouched test metrics."""
    resolved_df, y = filter_resolved_loans(df)
    X = select_origination_features(resolved_df)

    num_cols = [c for c in ORIGINATION_NUMERIC_FEATURES if c in X.columns]
    cat_cols = [c for c in ORIGINATION_CATEGORICAL_FEATURES if c in X.columns]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    pipeline = build_underwriting_pipeline(
        numeric_cols=num_cols,
        categorical_cols=cat_cols,
        use_smote=use_smote,
        random_state=random_state,
    )
    pipeline.fit(X_train, y_train)

    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    return {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "positive_rate_test": float(y_test.mean()),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "pr_auc": float(average_precision_score(y_test, y_prob)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "brier": float(brier_score_loss(y_test, y_prob)),
    }
