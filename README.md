# Loan Default Prediction (Lending Club Credit Risk Audit)

**Interactive Underwriting & Leakage Audit Lab:** [ahsankhizar5.github.io/loan-default-prediction](https://ahsankhizar5.github.io/loan-default-prediction/)

![Credit Underwriting Ledger Broadsheet Lab](docs/broadsheet-hero.png)

My original university notebook ([Code.ipynb](Code.ipynb)) trained **LightGBM + SMOTE** across `654,710` Lending Club loans and reported `99.83% F1` (`0.9999` precision, `0.9967` recall on `130,942` test rows). When I audited my own notebook later, I realized a score that high in consumer credit risk isn't model skill; it's textbook target leakage. Rather than deleting the original submission, I've kept [Code.ipynb](Code.ipynb), [Report.pdf](Report.pdf), and [VideoPresentation.mp4](VideoPresentation.mp4) intact and built a strict origination-time pipeline in [credit_pipeline.py](credit_pipeline.py) backed by automated `pytest` leakage checks.

## What Went Wrong in `Code.ipynb` (and How `credit_pipeline.py` Fixes It)

| Issue Found in `Code.ipynb` | Why It Inflated Metrics | Fix in `credit_pipeline.py` |
| :--- | :--- | :--- |
| **Post-origination payment columns** | Keeping 124 columns left `total_pymnt`, `out_prncp`, `recoveries`, and `last_pymnt_amnt` in `X`, which you don't know when approving a loan. | `select_origination_features()` enforces a 19-column application-time allowlist and explicitly blocks 26 hindsight columns. |
| **Active loans labeled as defaults** | Mapping `0 if x == 'Fully Paid' else 1` threw active `Current` loans into class `1` (83.1% positive rate). | `filter_resolved_loans()` drops `Current` loans and scores strictly `Fully Paid` vs `Charged Off / Default`. |
| **Pre-split imputation & encoding** | Median/mode imputation and a single reused `LabelEncoder` were fit on the full dataframe before splitting. | `build_underwriting_pipeline()` wraps `SimpleImputer`, `OrdinalEncoder(unknown_value=-1)`, and `SMOTE` strictly inside `imblearn.Pipeline` on training folds only. |

## Run Locally & Verify All 6 Leakage Tests

You don't need the 1 GB Lending Club CSV just to run the automated test suite; `tests/test_credit_pipeline.py` tests every leakage guard and the fold-isolated pipeline headlessly:

```bash
git clone https://github.com/ahsankhizar5/loan-default-prediction.git
cd loan-default-prediction
pip install -r requirements.txt
pytest -v
```

If you're training on the full Lending Club `loan.csv` file locally, import `evaluate_origination_model(df)` from `credit_pipeline.py` or open [Code.ipynb](Code.ipynb) to inspect the original academic run.

## Repository Structure

```text
loan-default-prediction/
├── credit_pipeline.py             # Strict origination-only imblearn + LightGBM pipeline
├── tests/test_credit_pipeline.py  # 6 pytest leakage and pipeline verification tests
├── docs/index.html                # Interactive Broadsheet Underwriting & Leakage Audit lab
├── Code.ipynb                     # Original 30-cell academic LightGBM + SMOTE notebook
├── Report.pdf                     # Academic project report
├── VideoPresentation.mp4          # Recorded project walkthrough
└── requirements.txt               # Python dependencies
```

## License & Author

Released under the MIT License. You're free to adapt `credit_pipeline.py` and its origination allowlist for your own tabular credit-risk benchmarks.

Built by **Ahsan Khizar** | [Portfolio (ahsankhizar.me)](https://ahsankhizar.me) | [LinkedIn](https://www.linkedin.com/in/ahsankhizar5/) | [GitHub](https://github.com/ahsankhizar5)
