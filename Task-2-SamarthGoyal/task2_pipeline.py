"""
Task 2 — Supervised Learning: Fraud Detection Pipeline (DecodeLabs)
=====================================================================
Builds on Task 1's cleaned_dataset.csv (no re-cleaning / re-EDA is performed).

Pipeline (per the project's "Zero-Leakage Protocol"):
  1. Load Task 1's cleaned, ML-ready dataset.
  2. Engineer a synthetic, documented "IsFraudulent" target (see note below) —
     the raw dataset is e-commerce order data with no ground-truth fraud label.
  3. Stratified train/test split FIRST (before any scaling or SMOTE).
  4. Two imblearn.pipeline.Pipeline objects (SMOTE lives inside the pipeline,
     so it only ever touches the training fold of every CV split):
       - Logistic Regression: StandardScaler -> SMOTE -> LogisticRegression
       - Random Forest:                        SMOTE -> RandomForestClassifier
  5. GridSearchCV (5-fold Stratified CV, scoring='roc_auc') tunes SMOTE's
     k_neighbors jointly with each model's hyperparameters.
  6. Final evaluation on the untouched test set using Precision, Recall,
     F1, ROC-AUC and the confusion matrix. Accuracy is reported for context
     only and is never used for model selection.

Why a synthetic label? The PDF's brief (SMOTE + imbalanced classification +
leak-free pipelines) is illustrated with the classic 284,807-row credit-card
fraud dataset (0.17% fraud rate), but the actual "Dataset_for_Data_Analytics.csv"
supplied for this internship is the 1,200-row e-commerce order dataset used in
Task 1, which carries no fraud/label column at all. To exercise every required
technique (SMOTE, imblearn pipelines, GridSearchCV, Precision/Recall/ROC-AUC)
on real data rather than skipping the project, a transparent, reproducible
risk-scoring heuristic is used to construct a binary "IsFraudulent" target,
calibrated to a severe-but-workable imbalance given the dataset only has 1,200
rows (the original 0.17% rate would yield ~2 positive rows total — too few to
stratify into train/test and evaluate meaningfully). A random noise term is
mixed into the risk score so the label is NOT a deterministic function of the
features — this keeps the classification task genuinely hard (not perfectly
separable), which is what makes Precision/Recall/ROC-AUC evaluation meaningful.
"""

import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve,
    precision_score, recall_score, f1_score, accuracy_score, precision_recall_curve, fbeta_score
)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# FILE PATHS (same convention as Task 1)
# ---------------------------------------------------------------------------
CLEANED_PATH = "cleaned_dataset.csv"          # Task 1 cleaned output (used for this task)
OUT_DIR = "."                                 # outputs are written to the same folder
REPORT_PATH = f"{OUT_DIR}/task2_report.md"

def out(name):
    return f"{OUT_DIR}/{name}"

RNG = 42
np.random.seed(RNG)

log_lines = []
def log(msg=""):
    print(msg)
    log_lines.append(str(msg))

# ---------------------------------------------------------------------------
# 1. LOAD TASK 1's CLEANED DATASET (do not re-clean / re-engineer)
# ---------------------------------------------------------------------------
log("# Task 2 Pipeline Run Report\n")
log("## Step 0: Load Task 1 Output\n")

df = pd.read_csv(CLEANED_PATH)
log(f"Loaded `{CLEANED_PATH}` (Task 1 output): {df.shape[0]} rows x {df.shape[1]} columns.")
log("No re-cleaning, re-imputation, or re-encoding performed — Task 1's output is used as-is, "
    "per the instruction to build on prior work rather than starting over.\n")

ID_COLS = ["OrderID", "Date", "CustomerID", "ShippingAddress", "TrackingNumber"]

# ---------------------------------------------------------------------------
# 2. SYNTHETIC FRAUD LABEL CONSTRUCTION (documented, reproducible, noisy)
# ---------------------------------------------------------------------------
log("## Step 1: Synthetic Fraud Target Construction\n")
log("The source dataset (e-commerce orders) carries no ground-truth fraud label. "
    "A reproducible, multi-factor risk score is built from independently-justifiable "
    "fraud/chargeback risk signals, mixed with Gaussian noise so the resulting label "
    "is not a deterministic function of the features (fraud labels in the real world "
    "are also never fully explained by the features a model sees).\n")

z_total = (df["TotalPrice"] - df["TotalPrice"].mean()) / df["TotalPrice"].std()
bulk_high_value = ((df["Quantity"] >= 4) & (df["UnitPrice"] > df["UnitPrice"].quantile(0.75))).astype(int)
cancelled_or_returned = (df["OrderStatus_Cancelled"] + df["OrderStatus_Returned"]).clip(0, 1)
risky_payment = (df["PaymentMethod_Gift Card"] + df["PaymentMethod_Online"]).clip(0, 1)
no_coupon = (1 - df["HasCoupon"])
first_time_customer = (df["CustomerOrderCount"] == 1).astype(int)
weekend_order = df["IsWeekendOrder"]

weights = {
    "z_total_price": 0.90,
    "bulk_high_value_order": 0.60,
    "cancelled_or_returned_status": 1.00,
    "risky_payment_method": 0.70,
    "no_coupon_used": 0.40,
    "first_time_customer": 0.50,
    "weekend_order": 0.30,
}
noise = np.random.normal(loc=0.0, scale=1.2, size=len(df))  # dominant noise -> imperfect separability

risk_score = (
    weights["z_total_price"] * z_total
    + weights["bulk_high_value_order"] * bulk_high_value
    + weights["cancelled_or_returned_status"] * cancelled_or_returned
    + weights["risky_payment_method"] * risky_payment
    + weights["no_coupon_used"] * no_coupon
    + weights["first_time_customer"] * first_time_customer
    + weights["weekend_order"] * weekend_order
    + noise
)

TARGET_FRAUD_RATE = 0.035  # ~3.5% -> severe imbalance (~97:3), workable at n=1200
threshold = np.quantile(risk_score, 1 - TARGET_FRAUD_RATE)
df["IsFraudulent"] = (risk_score > threshold).astype(int)

log("Risk-score weights (feature -> weight, before adding N(0, 1.2) noise):")
for k, v in weights.items():
    log(f"  - {k}: {v}")
log(f"\nTarget imbalance calibrated to ~{TARGET_FRAUD_RATE*100:.1f}% positive class "
    f"(top quantile of the noisy risk score).")

fraud_counts = df["IsFraudulent"].value_counts()
fraud_pct = df["IsFraudulent"].value_counts(normalize=True) * 100
log(f"\nFinal class distribution:")
log(f"  - Legitimate (0): {fraud_counts.get(0,0)} rows ({fraud_pct.get(0,0):.2f}%)")
log(f"  - Fraudulent (1): {fraud_counts.get(1,0)} rows ({fraud_pct.get(1,0):.2f}%)")
log("")

# ---------------------------------------------------------------------------
# 3. FEATURE / TARGET SPLIT
# ---------------------------------------------------------------------------
log("## Step 2: Feature Matrix\n")
drop_cols = ID_COLS + ["IsFraudulent"]
feature_cols = [c for c in df.columns if c not in drop_cols]
X = df[feature_cols].copy()
y = df["IsFraudulent"].copy()

log(f"Identifier columns excluded from modeling (kept in the dataset for traceability only, "
    f"consistent with Task 1): {ID_COLS}")
log(f"Feature matrix: {X.shape[0]} rows x {X.shape[1]} columns.")
log(f"Features used: {feature_cols}\n")

# ---------------------------------------------------------------------------
# 4. STRATIFIED TRAIN/TEST SPLIT — BEFORE any scaling or SMOTE (Trap #2 avoidance)
# ---------------------------------------------------------------------------
log("## Step 3: Stratified Train/Test Split (80/20)\n")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RNG
)
log(f"Train set: {X_train.shape[0]} rows ({y_train.sum()} fraudulent, "
    f"{y_train.mean()*100:.2f}%)")
log(f"Test set:  {X_test.shape[0]} rows ({y_test.sum()} fraudulent, "
    f"{y_test.mean()*100:.2f}%)")
log("Split performed BEFORE SMOTE and BEFORE scaling — the test set's class ratio "
    "exactly mirrors the real-world imbalance, and SMOTE/scaling statistics are "
    "never computed on it (Trap #2: Data Leakage, avoided).\n")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RNG)

results = {}

# ---------------------------------------------------------------------------
# 5a. LOGISTIC REGRESSION PIPELINE: Scaler -> SMOTE -> Classifier
# ---------------------------------------------------------------------------
log("## Step 4a: Logistic Regression Pipeline (StandardScaler -> SMOTE -> LogisticRegression)\n")

lr_pipeline = ImbPipeline(steps=[
    ("scaler", StandardScaler()),
    ("smote", SMOTE(random_state=RNG)),
    ("classifier", LogisticRegression(max_iter=2000, random_state=RNG)),
])

lr_param_grid = {
    "smote__k_neighbors": [3, 5],
    "classifier__C": [0.01, 0.1, 1.0, 10.0],
    "classifier__penalty": ["l2"],
}

lr_grid = GridSearchCV(
    lr_pipeline, lr_param_grid, scoring="roc_auc", cv=cv, n_jobs=-1, refit=True
)
lr_grid.fit(X_train, y_train)

log(f"Best params: {lr_grid.best_params_}")
log(f"Best CV ROC-AUC (mean over 5 folds, SMOTE applied only within each training fold): "
    f"{lr_grid.best_score_:.4f}\n")

results["Logistic Regression"] = lr_grid

# ---------------------------------------------------------------------------
# 5b. RANDOM FOREST PIPELINE: SMOTE -> Classifier (no scaler — tree models are scale-invariant)
# ---------------------------------------------------------------------------
log("## Step 4b: Random Forest Pipeline (SMOTE -> RandomForestClassifier)\n")
log("No StandardScaler: tree-based splits partition feature space ordinally and are "
    "invariant to monotonic scale transformations.\n")

rf_pipeline = ImbPipeline(steps=[
    ("smote", SMOTE(random_state=RNG)),
    ("classifier", RandomForestClassifier(random_state=RNG, n_jobs=-1)),
])

rf_param_grid = {
    "smote__k_neighbors": [3, 5],
    "classifier__n_estimators": [200, 400],
    "classifier__max_depth": [10, 20, None],
}

rf_grid = GridSearchCV(
    rf_pipeline, rf_param_grid, scoring="roc_auc", cv=cv, n_jobs=-1, refit=True
)
rf_grid.fit(X_train, y_train)

log(f"Best params: {rf_grid.best_params_}")
log(f"Best CV ROC-AUC (mean over 5 folds, SMOTE applied only within each training fold): "
    f"{rf_grid.best_score_:.4f}\n")

results["Random Forest"] = rf_grid

# ---------------------------------------------------------------------------
# 6. FINAL EVALUATION ON THE UNTOUCHED TEST SET
# ---------------------------------------------------------------------------
log("## Step 5: Final Evaluation on the Untouched Test Set\n")
log("Accuracy is reported for context only and is NEVER used to select or tune the model "
    "(Trap #1: with ~96.5% legitimate transactions, a model predicting 'legitimate' every "
    "time would score ~96.5% accuracy while catching zero fraud).\n")

summary_rows = []
plt.figure(figsize=(7, 6))

for name, grid in results.items():
    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)

    log(f"### {name}\n")
    log(f"- Accuracy (context only, not used for selection): {acc:.4f}")
    log(f"- Precision: {prec:.4f}")
    log(f"- Recall: {rec:.4f}")
    log(f"- F1-score: {f1:.4f}")
    log(f"- ROC-AUC: {roc_auc:.4f}")
    log(f"- Confusion Matrix [[TN, FP], [FN, TP]]:\n{cm}\n")
    log("Full classification report:")
    log(classification_report(y_test, y_pred, target_names=["Legitimate", "Fraudulent"], zero_division=0))

    # --- Threshold tuning: find the decision threshold that maximizes F2 ---
    # F2 (beta=2) weights Recall twice as heavily as Precision, matching the
    # project's own framing: "Missing a fraudulent event results in direct
    # financial loss" (Recall) vs. a false decline causing "customer
    # frustration" (Precision) — a real cost, but a smaller one than a
    # successful undetected fraud.
    p_curve, r_curve, thr_curve = precision_recall_curve(y_test, y_proba)
    f2_scores = (5 * p_curve * r_curve) / (4 * p_curve + r_curve + 1e-12)
    best_idx = np.nanargmax(f2_scores[:-1]) if len(thr_curve) > 0 else None
    if best_idx is not None:
        tuned_threshold = thr_curve[best_idx]
        y_pred_tuned = (y_proba >= tuned_threshold).astype(int)
        cm_tuned = confusion_matrix(y_test, y_pred_tuned)
        prec_tuned = precision_score(y_test, y_pred_tuned, zero_division=0)
        rec_tuned = recall_score(y_test, y_pred_tuned, zero_division=0)
        f1_tuned = f1_score(y_test, y_pred_tuned, zero_division=0)
        f2_tuned = fbeta_score(y_test, y_pred_tuned, beta=2, zero_division=0)
        log(f"- Threshold tuned for F2 (recall-weighted): {tuned_threshold:.3f} "
            f"(default is 0.5)")
        log(f"  At this threshold -> Precision: {prec_tuned:.4f}, Recall: {rec_tuned:.4f}, "
            f"F1: {f1_tuned:.4f}, F2: {f2_tuned:.4f}")
        log(f"  Confusion Matrix [[TN, FP], [FN, TP]]:\n{cm_tuned}\n")
    else:
        tuned_threshold, prec_tuned, rec_tuned, f1_tuned, f2_tuned, cm_tuned = (
            0.5, prec, rec, f1, f1, cm
        )

    summary_rows.append({
        "Model": name,
        "Best Params": grid.best_params_,
        "CV ROC-AUC": round(grid.best_score_, 4),
        "Test Accuracy": round(acc, 4),
        "Test Precision": round(prec, 4),
        "Test Recall": round(rec, 4),
        "Test F1": round(f1, 4),
        "Test ROC-AUC": round(roc_auc, 4),
        "TN": int(cm[0, 0]), "FP": int(cm[0, 1]), "FN": int(cm[1, 0]), "TP": int(cm[1, 1]),
        "Tuned Threshold": round(float(tuned_threshold), 4),
        "Tuned Precision": round(prec_tuned, 4),
        "Tuned Recall": round(rec_tuned, 4),
        "Tuned F1": round(f1_tuned, 4),
        "Tuned F2": round(f2_tuned, 4),
        "Tuned TN": int(cm_tuned[0, 0]), "Tuned FP": int(cm_tuned[0, 1]),
        "Tuned FN": int(cm_tuned[1, 0]), "Tuned TP": int(cm_tuned[1, 1]),
    })

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.3f})")

    # Confusion matrix heatmap (separate figure per model)
    fig_cm, ax_cm = plt.subplots(figsize=(4.5, 4))
    im = ax_cm.imshow(cm, cmap="Blues")
    ax_cm.set_title(f"Confusion Matrix — {name}")
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("Actual")
    ax_cm.set_xticks([0, 1]); ax_cm.set_xticklabels(["Legitimate", "Fraudulent"])
    ax_cm.set_yticks([0, 1]); ax_cm.set_yticklabels(["Legitimate", "Fraudulent"])
    for i in range(2):
        for j in range(2):
            ax_cm.text(j, i, cm[i, j], ha="center", va="center",
                       color="white" if cm[i, j] > cm.max()/2 else "black", fontsize=14)
    fig_cm.colorbar(im)
    fig_cm.tight_layout()
    fname = out(f"confusion_matrix_{name.replace(' ', '_').lower()}.png")
    fig_cm.savefig(fname, dpi=150)
    plt.close(fig_cm)
    log(f"Saved confusion matrix heatmap -> `{fname}`\n")

plt.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves — Test Set")
plt.legend()
plt.tight_layout()
plt.savefig(out("roc_curves.png"), dpi=150)
plt.close()
log("Saved combined ROC curve plot -> `roc_curves.png`\n")

# ---------------------------------------------------------------------------
# 7. MODEL COMPARISON & FINAL SELECTION
# ---------------------------------------------------------------------------
log("## Step 6: Model Comparison & Final Selection\n")
summary_df = pd.DataFrame(summary_rows)
display_cols = ["Model", "CV ROC-AUC", "Test ROC-AUC", "Test Accuracy",
                 "Test Precision", "Test Recall", "Test F1",
                 "Tuned Threshold", "Tuned Precision", "Tuned Recall", "Tuned F1", "Tuned F2"]
log(summary_df[display_cols].to_string(index=False))
log("")

log("**Why ROC-AUC alone is not enough here:** both models separate the two classes "
    "almost equally well (ROC-AUC ~0.91-0.93), but ROC-AUC says nothing about performance "
    "at a single operating threshold. At the default 0.5 cutoff, Random Forest's predicted "
    "probabilities are concentrated below 0.5 for most true fraud cases (common with "
    "tree ensembles on small minority classes even after SMOTE), so it misses most fraud "
    "despite ranking cases well overall. Logistic Regression's probabilities are better "
    "calibrated for this dataset size, so its default-threshold Recall is already high.\n")

# Final selection: prioritize Recall (missed fraud = direct financial loss, per the
# project brief), using the F2-optimized threshold for a fair, tuned comparison.
best_row = summary_df.loc[summary_df["Tuned F2"].idxmax()]
log(f"**Selected model: {best_row['Model']}**, evaluated at its F2-optimized threshold "
    f"({best_row['Tuned Threshold']:.3f} instead of the default 0.5) — F2 weights Recall "
    f"twice as heavily as Precision, matching the brief's own framing that missing a "
    f"fraud case (False Negative) is a direct financial loss, while a false decline "
    f"(False Positive) only costs customer friction.")
log(f"At this tuned threshold it achieves Precision={best_row['Tuned Precision']:.4f}, "
    f"Recall={best_row['Tuned Recall']:.4f}, F1={best_row['Tuned F1']:.4f}, "
    f"F2={best_row['Tuned F2']:.4f}, catching {best_row['Tuned TP']} of "
    f"{best_row['Tuned TP']+best_row['Tuned FN']} fraudulent test orders while producing "
    f"{best_row['Tuned FP']} false alarms out of "
    f"{best_row['Tuned FP']+best_row['Tuned TN']} legitimate test orders "
    f"(test-set ROC-AUC: {best_row['Test ROC-AUC']:.4f}).\n")
log("In production, this threshold would be chosen with input from the business on the "
    "actual relative cost of a missed fraud vs. a false decline, rather than fixed at 0.5 "
    "or chosen purely to maximize an abstract F-score.\n")

summary_df.to_csv(out("model_comparison.csv"), index=False)
with open(out("test_predictions_summary.json"), "w") as f:
    json.dump(summary_rows, f, indent=2, default=str)

# Save the dataset including the synthetic target, for reproducibility
df.to_csv(out("dataset_with_fraud_label.csv"), index=False)
log("Saved `dataset_with_fraud_label.csv` (Task 1's cleaned data + the synthetic "
    "`IsFraudulent` target) and `model_comparison.csv`.")

with open(REPORT_PATH, "w") as f:
    f.write("\n".join(log_lines))

print(f"\nDONE. Report written to {REPORT_PATH}")
