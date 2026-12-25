# Task 1 Pipeline Run Report

Loaded raw dataset: 1200 rows x 14 columns.

## Phase 0: Raw Data Hygiene

- Stripped leading/trailing whitespace from 10 text columns.
- Dropped exact duplicate rows: 0
- Dropped duplicate OrderIDs: 0
- Dropped rows with unparseable Date: 0
- Dropped rows with non-positive numerics or ItemsInCart < Quantity: 0
- Rows where TotalPrice != Quantity x UnitPrice (inconsistent records): 0
- Rows retained after hygiene: 1200 of 1200

## Phase 1a: Missing Data Treatment

Missingness per column (%):
- CouponCode: 25.75%

`CouponCode` (25.75% missing, >20%) -> K-Nearest Neighbors (k=5) estimation using ['Quantity', 'UnitPrice', 'ItemsInCart', 'TotalPrice'] as the coordinate space.
  Predicted-class distribution among imputed rows: {'FREESHIP': 144, 'SAVE10': 104, 'WINTER15': 61}

## Phase 1b: Outlier Detection & Neutralization

| Column | Q1 | Q3 | IQR Lower | IQR Upper | IQR Outliers | |Z|>3 Outliers |
|---|---|---|---|---|---|---|
| Quantity | 2.00 | 4.00 | -1.00 | 7.00 | 0 | 0 |
| UnitPrice | 186.06 | 521.57 | -317.20 | 1024.83 | 0 | 0 |
| ItemsInCart | 4.00 | 7.00 | -0.50 | 11.50 | 0 | 0 |
| TotalPrice | 410.52 | 1578.47 | -1341.41 | 3330.41 | 8 | 0 |
  -> `TotalPrice` NOT capped (derived as Quantity x UnitPrice); flagged via `TotalPrice_IsOutlier` instead.

Outliers in independent columns were capped via `numpy.clip` rather than deleted, preserving row count. Derived-column outliers are retained and flagged.

## Phase 2a: Feature Engineering

Engineered 7 new features: ['OrderMonth', 'OrderQuarter', 'OrderDayOfWeek', 'IsWeekendOrder', 'HasCoupon', 'CustomerOrderCount', 'QuantityToCartRatio']
- OrderMonth / OrderQuarter / OrderDayOfWeek / IsWeekendOrder: seasonality signal extracted from the order Date.
- HasCoupon: derived directly from the original CouponCode missingness pattern (1 = coupon applied, 0 = none).
- CustomerOrderCount: repeat-purchase frequency per customer.
- QuantityToCartRatio: what fraction of the total cart this line item represents.

## Phase 2b: Categorical Encoding

One-hot encoding nominal columns ['Product', 'PaymentMethod', 'OrderStatus', 'ReferralSource', 'CouponCode'] (no ordinal relationship exists between categories, so label encoding would introduce a false numeric hierarchy).

## Phase 2c: Multicollinearity Check

Pairs exceeding |r| > 0.8:
- OrderQuarter <-> OrderMonth: r = 0.969
Dropped weaker-correlated-with-target feature(s): ['OrderQuarter']

## Phase 3: Output Validation

Remaining missing values after pipeline: 0
Final dataset shape: 1200 rows x 44 columns.

Saved cleaned, ML-ready dataset to `cleaned_dataset.csv`.