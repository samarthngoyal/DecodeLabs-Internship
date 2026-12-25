# Task 2 — Supervised Learning: Fraud Detection Pipeline (DecodeLabs)

## Files in this submission
- `task2_pipeline.py` — the full, reproducible pipeline (pandas, scikit-learn, imbalanced-learn). Run with `python3 task2_pipeline.py`. Paths are set as constants at the top of the script (`CLEANED_PATH` = Task 1 output, `RAW_PATH` = original upload, `OUT_DIR` = output folder), matching Task 1.
- `task2_report.md` — auto-generated run log with every number the pipeline produced.
- `dataset_with_fraud_label.csv` — Task 1's cleaned dataset plus the synthetic `IsFraudulent` target used for training.
- `model_comparison.csv` — side-by-side metrics for both models, at default and tuned thresholds.
- `test_predictions_summary.json` — the same comparison as structured JSON.
- `confusion_matrix_logistic_regression.png`, `confusion_matrix_random_forest.png` — confusion matrix heatmaps on the untouched test set.
- `roc_curves.png` — ROC curves for both models on the test set.
- `README.md` — this file.

## Builds directly on Task 1
This task loads Task 1's `cleaned_dataset.csv` (1,200 rows × 44 columns, already cleaned,
imputed, outlier-flagged, feature-engineered, and one-hot encoded) and does **not** repeat
any of that work. Identifier columns (`OrderID`, `Date`, `CustomerID`, `ShippingAddress`,
`TrackingNumber`) continue to be excluded from the feature set, consistent with Task 1.

## Why a synthetic fraud label
The internship's shared dataset (`Dataset_for_Data_Analytics.csv`) is the 1,200-row
e-commerce order dataset from Task 1 — it has no fraud/label column. The project brief's
own reference numbers (284,807 transactions, 0.17% fraud) come from the classic Kaggle
credit-card fraud dataset used to illustrate the *technique*, not a file that was actually
provided here. Rather than skip the exercise, a transparent, reproducible, multi-factor
**risk score** is built from independently justifiable signals — high order value, bulk
high-value orders, cancelled/returned status, higher-risk payment methods (Gift Card /
Online), no coupon used, first-time customers, and weekend orders — mixed with Gaussian
noise so the resulting `IsFraudulent` label is **not** a deterministic function of the
features (real fraud is never fully explained by the features a model sees either).

The target imbalance is calibrated to **~3.5% fraudulent (42 of 1,200 rows)** rather than
the PDF's 0.17%: at this dataset's size, 0.17% would be ~2 rows total, too few to stratify
into train/test and evaluate meaningfully. ~97:3 is still a severe imbalance that fully
exercises every required technique (SMOTE, imblearn pipelines, GridSearchCV tuning,
Precision/Recall/ROC-AUC evaluation) while remaining statistically workable.

## Pipeline — the Zero-Leakage Protocol
1. **Stratified 80/20 train/test split first**, before any scaling or resampling — the
   test set's 3.33% fraud rate mirrors the real-world imbalance untouched.
2. Two `imblearn.pipeline.Pipeline` objects (not `sklearn.pipeline.Pipeline`, which
   silently ignores or crashes on a resampling step):
   - **Logistic Regression**: `StandardScaler → SMOTE → LogisticRegression`
   - **Random Forest**: `SMOTE → RandomForestClassifier` (no scaler — tree splits are
     scale-invariant)
3. **GridSearchCV** (5-fold `StratifiedKFold`, `scoring='roc_auc'`) tunes SMOTE's
   `k_neighbors` jointly with each model's hyperparameters (`C` for Logistic Regression;
   `n_estimators`/`max_depth` for Random Forest), so SMOTE is re-applied fresh inside every
   training fold of every CV split — zero leakage, by construction.
4. **Accuracy is reported for context only and never used to select or tune a model** —
   with ~96.5% legitimate orders, "always predict legitimate" scores ~96.5% accuracy while
   catching zero fraud.

## Results (test set, n=240, 8 fraudulent)

| Model | CV ROC-AUC | Test ROC-AUC | Default-threshold Recall | Default-threshold Precision |
|---|---|---|---|---|
| Logistic Regression | 0.940 | 0.908 | 0.875 | 0.206 |
| Random Forest | 0.938 | 0.925 | 0.125 | 0.143 |

Both models rank cases almost equally well (ROC-AUC ≈ 0.91–0.93), but Random Forest's
probabilities are poorly calibrated at the default 0.5 cutoff for this small minority
class, so it misses most fraud at that threshold despite good overall separability —
exactly the kind of threshold-vs-ranking gap that makes relying on a single metric risky.

**Threshold tuning** (maximizing F2, which weights Recall twice as heavily as Precision —
matching the brief's framing that a missed fraud is a direct financial loss, while a false
decline only costs customer friction) changes the picture:

| Model | Tuned Threshold | Recall | Precision | F1 | F2 |
|---|---|---|---|---|---|
| Logistic Regression | 0.558 | 0.875 | 0.233 | 0.368 | 0.565 |
| **Random Forest (selected)** | **0.275** | **0.875** | **0.304** | **0.452** | **0.636** |

**Selected model: Random Forest at its F2-optimized threshold (0.275).** It catches 7 of
8 fraudulent test orders (same Recall as Logistic Regression) while raising 16 false
alarms instead of 23 — a meaningfully better Precision/Recall trade-off, and the better
test-set ROC-AUC (0.925 vs. 0.908).

## Notes & limitations
- At n=1,200 with ~3.5% positive class, the test set contains only 8 fraud cases — every
  metric above has wide statistical uncertainty; one or two flipped predictions move
  Recall by ~12.5 percentage points. This is disclosed, not hidden.
- Because the target is synthetic, these results demonstrate correct application of the
  SMOTE/imblearn/GridSearchCV/threshold-tuning methodology on real data, not a claim about
  real-world fraud rates for this business.
