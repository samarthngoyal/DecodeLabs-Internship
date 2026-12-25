# Task 1 — Advanced EDA & Feature Engineering (DecodeLabs)

## Files in this submission
- `task1_pipeline.py` — the full, vectorized Python pipeline (Pandas/NumPy/scikit-learn). Run with `python3 task1_pipeline.py`.
- `cleaned_dataset.csv` — the final, ML-ready output (1200 rows x 44 columns, zero missing values).
- `task1_report.md` — auto-generated run log with every number the pipeline produced.
- `README.md` — this file.

## Dataset
`Dataset_for_Data_Analytics.csv`: 1,200 e-commerce order records (OrderID, Date, CustomerID, Product,
Quantity, UnitPrice, ShippingAddress, PaymentMethod, OrderStatus, TrackingNumber, ItemsInCart,
CouponCode, ReferralSource, TotalPrice).

## 0. Raw Data Hygiene
Before any statistics, the pipeline strips whitespace from all text columns, drops exact duplicate
rows and duplicate `OrderID`s, drops unparseable dates, drops non-positive numerics or rows where
`ItemsInCart < Quantity`, and checks that `TotalPrice = Quantity x UnitPrice` on every row.
On this dataset all of these checks passed with zero rows removed (no duplicates, no whitespace
issues, no invalid values, no inconsistent totals), so the checks are in place but change nothing here.

## 1. Missing Data — Statistical Imputation
Only one column had missing values: **CouponCode**, 25.75% missing (309/1200 rows).
Per the missingness decision matrix (<5% drop, 5–20% statistical impute, >20% multi-dimensional
estimation), this falls in the **>20% bracket**, so it was imputed with a **K-Nearest Neighbors
classifier (k=5)**, trained on the scaled numeric columns (`Quantity`, `UnitPrice`, `ItemsInCart`,
`TotalPrice`) of rows with a known coupon, then used to predict the coupon class for the missing rows.
The pipeline's `handle_missing_data()` function is written generically to also perform mean/median
(skew-aware) and mode imputation for the 5–20% bracket and row-dropping for <5%, so the full
Mean/Median/KNN framework is implemented even though only the KNN branch was exercised on this
particular dataset.

A `HasCoupon` flag (see Feature Engineering) preserves the *original* missingness pattern as a
feature in its own right, so no information is lost by imputing.

## 2. Outlier Detection & Neutralization
IQR bounds (`Q1 - 1.5*IQR`, `Q3 + 1.5*IQR`) and Z-scores (|z| > 3) were computed for every numeric
column. `Quantity`, `UnitPrice`, and `ItemsInCart` are bounded, uniformly distributed inputs with no
outliers under either method. `TotalPrice` (which is `Quantity x UnitPrice`) had **8 IQR outliers**
(high-value orders: Quantity 5 at unit prices of roughly $667–$691) and 0 Z-score outliers.
Independent columns are winsorized (`numpy.clip` to the IQR bounds) rather than deleted. `TotalPrice`
is **not** clipped: it is exactly `Quantity x UnitPrice`, so capping it would make 8 rows internally
inconsistent. Those orders are valid, so they are kept and flagged in `TotalPrice_IsOutlier` instead.
An earlier version of this pipeline did clip them; that was corrected.

## 3. Feature Engineering (7 new features, exceeds the 3-minimum)
| Feature | Description |
|---|---|
| `OrderMonth` | Month (1–12) extracted from `Date` |
| `OrderQuarter` | Calendar quarter — *dropped in the collinearity step, see below* |
| `OrderDayOfWeek` | Day of week (0=Mon ... 6=Sun) |
| `IsWeekendOrder` | 1 if the order fell on Sat/Sun |
| `HasCoupon` | 1 if a coupon was originally present, 0 if `CouponCode` was missing |
| `CustomerOrderCount` | How many orders that `CustomerID` placed (repeat-customer signal) |
| `QuantityToCartRatio` | `Quantity / ItemsInCart` — this line item's share of the full cart |

## 4. Categorical Encoding
`Product`, `PaymentMethod`, `OrderStatus`, `ReferralSource`, and the imputed `CouponCode` were
**one-hot encoded** rather than label-encoded, since they are nominal (no natural order) — label
encoding would have imposed a false numeric hierarchy between categories.

## 5. Multicollinearity Check
Correlation matrix of all numeric/engineered columns was screened for pairs with |r| > 0.80.
`OrderMonth` and `OrderQuarter` were found to be redundant (r = 0.969, since quarter is derived
from month); `OrderQuarter` was dropped as the one less correlated with the target (`TotalPrice`).
Notably, `Quantity` and `UnitPrice` — despite multiplying together to form `TotalPrice` exactly —
are only weakly linearly correlated with each other (r = 0.015), so the algorithm correctly left
them both in: a deterministic/multiplicative relationship does not automatically imply linear
collinearity between the two inputs.

## Final Output
`cleaned_dataset.csv`: 1,200 rows x 44 columns, zero missing values, no duplicates, outlier flags added,
7 engineered features (one later pruned for redundancy -> 6 retained), all categoricals one-hot
encoded (identifier columns `OrderID`/`TrackingNumber`/`CustomerID`/`ShippingAddress` and the
parsed `Date` are kept as-is for traceability, not meant as model inputs), and no severe
multicollinearity remaining.
