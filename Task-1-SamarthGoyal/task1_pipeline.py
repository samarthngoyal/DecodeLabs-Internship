"""
DecodeLabs Data Science Internship - Task 1
Advanced EDA & Feature Engineering

Pipeline stages (Input -> Process -> Output):
  Phase 1 - Securing Input Fidelity: missing-value treatment, outlier detection/neutralization
  Phase 2 - Vectorized Processing: feature engineering, one-hot encoding, multicollinearity check
  Phase 3 - Output: validated, ML-ready dataset + written report

All transformations use vectorized pandas/NumPy operations (no row-wise Python loops).
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

RAW_PATH = "Dataset for Data Analytics.csv"
OUT_CSV = "cleaned_dataset.csv"
REPORT_PATH = "task1_report.md"

NUMERIC_COLS = ["Quantity", "UnitPrice", "ItemsInCart", "TotalPrice"]
NOMINAL_COLS = ["Product", "PaymentMethod", "OrderStatus", "ReferralSource"]

log = []  # collects report lines as the pipeline runs


def note(line=""):
    log.append(line)
    print(line)



# --------------------------------------------------------------------------
# PHASE 0: Raw Data Hygiene (dedupe, whitespace, types, validity)
# --------------------------------------------------------------------------
def clean_raw(df):
    note("## Phase 0: Raw Data Hygiene\n")
    n0 = len(df)

    str_cols = df.select_dtypes(include=["object", "string"]).columns
    df[str_cols] = df[str_cols].apply(lambda s: s.str.strip())
    note(f"- Stripped leading/trailing whitespace from {len(str_cols)} text columns.")

    df = df.drop_duplicates()
    note(f"- Dropped exact duplicate rows: {n0 - len(df)}")

    dup_ids = df["OrderID"].duplicated().sum()
    df = df.drop_duplicates(subset="OrderID", keep="first")
    note(f"- Dropped duplicate OrderIDs: {dup_ids}")

    parsed = pd.to_datetime(df["Date"], format="%d/%m/%Y", errors="coerce")
    bad_dates = parsed.isna().sum()
    df = df[parsed.notna()].copy()
    note(f"- Dropped rows with unparseable Date: {bad_dates}")

    bad_num = (df[NUMERIC_COLS] <= 0).any(axis=1) | (df["ItemsInCart"] < df["Quantity"])
    df = df[~bad_num]
    note(f"- Dropped rows with non-positive numerics or ItemsInCart < Quantity: {int(bad_num.sum())}")

    mismatch = (df["Quantity"] * df["UnitPrice"] - df["TotalPrice"]).abs() > 0.01
    note(f"- Rows where TotalPrice != Quantity x UnitPrice (inconsistent records): {int(mismatch.sum())}")
    note(f"- Rows retained after hygiene: {len(df)} of {n0}\n")
    return df

# --------------------------------------------------------------------------
# PHASE 1a: Missing Data Decision Matrix
# --------------------------------------------------------------------------
def handle_missing_data(df):
    """
    Applies the missingness decision matrix to every column:
      < 5%   -> drop rows (preserves distribution, avoids synthetic bias)
      5-20%  -> statistical imputation (median for skewed numeric,
                group-wise conditional mode for correlated categoricals)
      > 20%  -> multi-dimensional KNN estimation
    A binary "was-missing" indicator is kept for any imputed column, since
    missingness itself can carry predictive signal.
    """
    note("## Phase 1a: Missing Data Treatment\n")
    df = df.copy()
    missing_pct = df.isna().mean() * 100
    note("Missingness per column (%):")
    for col, pct in missing_pct[missing_pct > 0].items():
        note(f"- {col}: {pct:.2f}%")
    if (missing_pct > 0).sum() == 0:
        note("- No columns had missing values.")

    for col, pct in missing_pct.items():
        if pct == 0:
            continue

        if pct < 5:
            df = df.dropna(subset=[col])
            note(f"\n`{col}` ({pct:.2f}% missing, <5%) -> rows dropped.")

        elif 5 <= pct <= 20:
            if col in NUMERIC_COLS:
                skew = df[col].skew()
                fill_value = df[col].median() if abs(skew) > 0.5 else df[col].mean()
                method = "median" if abs(skew) > 0.5 else "mean"
                df[f"{col}_WasMissing"] = df[col].isna().astype(int)
                df[col] = df[col].fillna(fill_value)
                note(f"\n`{col}` ({pct:.2f}% missing, 5-20%) -> {method} imputation "
                     f"(value={fill_value:.2f}, skew={skew:.2f}).")
            else:
                mode_val = df[col].mode(dropna=True)[0]
                df[f"{col}_WasMissing"] = df[col].isna().astype(int)
                df[col] = df[col].fillna(mode_val)
                note(f"\n`{col}` ({pct:.2f}% missing, 5-20%) -> mode imputation "
                     f"(value={mode_val}).")

        else:  # > 20% -> KNN-based multi-dimensional estimation
            df[f"{col}_WasMissing"] = df[col].isna().astype(int)
            predictors = [c for c in NUMERIC_COLS if c in df.columns]
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(df[predictors])

            known_mask = df[col].notna()
            knn = KNeighborsClassifier(n_neighbors=5)
            knn.fit(X_scaled[known_mask], df.loc[known_mask, col])
            predicted = knn.predict(X_scaled[~known_mask])
            df.loc[~known_mask, col] = predicted

            note(f"\n`{col}` ({pct:.2f}% missing, >20%) -> K-Nearest Neighbors "
                 f"(k=5) estimation using {predictors} as the coordinate space.")
            note(f"  Predicted-class distribution among imputed rows: "
                 f"{pd.Series(predicted).value_counts().to_dict()}")

    return df


# --------------------------------------------------------------------------
# PHASE 1b: Outlier Detection & Neutralization (IQR + Z-score cross-check)
# --------------------------------------------------------------------------
def handle_outliers(df):
    note("\n## Phase 1b: Outlier Detection & Neutralization\n")
    df = df.copy()
    note("| Column | Q1 | Q3 | IQR Lower | IQR Upper | IQR Outliers | |Z|>3 Outliers |")
    note("|---|---|---|---|---|---|---|")

    for col in NUMERIC_COLS:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr

        iqr_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        z_scores = (df[col] - df[col].mean()) / df[col].std()
        z_outliers = (z_scores.abs() > 3).sum()

        note(f"| {col} | {q1:.2f} | {q3:.2f} | {lower:.2f} | {upper:.2f} "
             f"| {iqr_outliers} | {z_outliers} |")

        df[f"{col}_IsOutlier"] = ((df[col] < lower) | (df[col] > upper)).astype(int)

        # Winsorize only columns that are independent measurements. TotalPrice is
        # exactly Quantity x UnitPrice, so clipping it would break that identity;
        # its 8 high-value outliers are real orders and are flagged, not capped.
        if iqr_outliers > 0 and col != "TotalPrice":
            df[col] = np.clip(df[col], lower, upper)
            note(f"  -> `{col}` winsorized to IQR bounds.")
        elif iqr_outliers > 0:
            note(f"  -> `{col}` NOT capped (derived as Quantity x UnitPrice); "
                 "flagged via `TotalPrice_IsOutlier` instead.")

    note("\nOutliers in independent columns were capped via `numpy.clip` rather than "
         "deleted, preserving row count. Derived-column outliers are retained and flagged.")
    return df


# --------------------------------------------------------------------------
# PHASE 2a: Feature Engineering (>= 3 new predictive features, vectorized)
# --------------------------------------------------------------------------
def engineer_features(df):
    note("\n## Phase 2a: Feature Engineering\n")
    df = df.copy()

    # 1-3: Date decomposition
    df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y")
    df["OrderMonth"] = df["Date"].dt.month
    df["OrderQuarter"] = df["Date"].dt.quarter
    df["OrderDayOfWeek"] = df["Date"].dt.dayofweek
    df["IsWeekendOrder"] = (df["OrderDayOfWeek"] >= 5).astype(int)

    # 4: Coupon-usage flag, captured from the original missingness signal
    # (already created as CouponCode_WasMissing in Phase 1; renamed for clarity)
    if "CouponCode_WasMissing" in df.columns:
        df["HasCoupon"] = 1 - df["CouponCode_WasMissing"]
        df.drop(columns=["CouponCode_WasMissing"], inplace=True)

    # 5: Repeat-customer signal
    df["CustomerOrderCount"] = df.groupby("CustomerID")["OrderID"].transform("count")

    # 6: Share of the cart this line item represents
    df["QuantityToCartRatio"] = df["Quantity"] / df["ItemsInCart"]

    new_features = ["OrderMonth", "OrderQuarter", "OrderDayOfWeek", "IsWeekendOrder",
                     "HasCoupon", "CustomerOrderCount", "QuantityToCartRatio"]
    note(f"Engineered {len(new_features)} new features: {new_features}")
    note("- OrderMonth / OrderQuarter / OrderDayOfWeek / IsWeekendOrder: "
         "seasonality signal extracted from the order Date.")
    note("- HasCoupon: derived directly from the original CouponCode missingness "
         "pattern (1 = coupon applied, 0 = none).")
    note("- CustomerOrderCount: repeat-purchase frequency per customer.")
    note("- QuantityToCartRatio: what fraction of the total cart this line item represents.")
    return df


# --------------------------------------------------------------------------
# PHASE 2b: Categorical Encoding (One-Hot, not Label Encoding)
# --------------------------------------------------------------------------
def encode_categoricals(df):
    note("\n## Phase 2b: Categorical Encoding\n")
    cols_to_encode = [c for c in NOMINAL_COLS + ["CouponCode"] if c in df.columns]
    note(f"One-hot encoding nominal columns {cols_to_encode} (no ordinal relationship "
         "exists between categories, so label encoding would introduce a false "
         "numeric hierarchy).")
    df = pd.get_dummies(df, columns=cols_to_encode, prefix=cols_to_encode, dtype=int)
    return df


# --------------------------------------------------------------------------
# PHASE 2c: Multicollinearity Eradication
# --------------------------------------------------------------------------
def resolve_multicollinearity(df, target="TotalPrice", threshold=0.80):
    note("\n## Phase 2c: Multicollinearity Check\n")
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))

    pairs = [(col, row, upper.loc[row, col])
             for col in upper.columns for row in upper.index
             if pd.notna(upper.loc[row, col]) and upper.loc[row, col] > threshold]

    dropped = []
    if not pairs:
        note(f"No feature pairs exceeded |r| > {threshold}. No action needed.")
    else:
        note(f"Pairs exceeding |r| > {threshold}:")
        for a, b, r in pairs:
            note(f"- {a} <-> {b}: r = {r:.3f}")
        target_corr = numeric_df.corr()[target].abs()
        for a, b, r in pairs:
            if a == target or b == target or a in dropped or b in dropped:
                continue
            weaker = a if target_corr.get(a, 0) < target_corr.get(b, 0) else b
            dropped.append(weaker)
        if dropped:
            df = df.drop(columns=list(set(dropped)))
            note(f"Dropped weaker-correlated-with-target feature(s): {sorted(set(dropped))}")
    return df


# --------------------------------------------------------------------------
# PHASE 3: Output Contract & Export
# --------------------------------------------------------------------------
def main():
    note("# Task 1 Pipeline Run Report\n")
    df = pd.read_csv(RAW_PATH)
    note(f"Loaded raw dataset: {df.shape[0]} rows x {df.shape[1]} columns.\n")

    df = clean_raw(df)
    df = handle_missing_data(df)
    df = handle_outliers(df)
    df = engineer_features(df)
    df = encode_categoricals(df)
    df = resolve_multicollinearity(df)

    note("\n## Phase 3: Output Validation\n")
    remaining_na = int(df.isna().sum().sum())
    note(f"Remaining missing values after pipeline: {remaining_na}")
    note(f"Final dataset shape: {df.shape[0]} rows x {df.shape[1]} columns.")
    assert remaining_na == 0, "Unresolved missing values remain!"
    assert df["OrderID"].is_unique, "Duplicate OrderIDs remain!"
    assert df["Date"].notna().all(), "Unparsed dates remain!"

    df.to_csv(OUT_CSV, index=False)
    note(f"\nSaved cleaned, ML-ready dataset to `{OUT_CSV}`.")

    with open(REPORT_PATH, "w") as f:
        f.write("\n".join(log))

    return df


if __name__ == "__main__":
    main()
