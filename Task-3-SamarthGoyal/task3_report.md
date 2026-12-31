# Task 3 Pipeline Run Report

Loaded Task 1's cleaned_dataset.csv: 1200 rows x 44 columns.

## Phase 1: SCALE (Standardization)

Feature set for clustering: 39 columns (identifier columns ['OrderID', 'Date', 'CustomerID', 'ShippingAddress', 'TrackingNumber'] excluded, consistent with Tasks 1-2).
StandardScaler fit on all 39 features -> mean ~0, std ~1 on every axis.

## Phase 2: COMPRESS (Principal Component Analysis)

Full scree computed across all 39 possible components.
Components needed to cross the enterprise 95% cumulative-variance threshold: **27** (cumulative variance = 0.9690).
First 3 components alone explain 0.1634 of total variance.

Final clustering PCA: 39 columns -> 3 principal components, retaining 0.1634 of variance (PC1=0.0665, PC2=0.0515, PC3=0.0453).

## Phase 3: CLUSTER (K-Means, K estimated with Elbow Method + Silhouette Score)

| K | WCSS (Inertia) | Silhouette Score |
|---|---|---|
| 2 | 5133.78 | 0.2554 |
| 3 | 3746.25 | 0.3063 |
| 4 | 2956.78 | 0.3129 |
| 5 | 2470.43 | 0.3260 |
| 6 | 2110.66 | 0.3220 |
| 7 | 1840.46 | 0.3385 |
| 8 | 1622.66 | 0.3295 |
| 9 | 1463.11 | 0.3333 |
| 10 | 1347.87 | 0.3252 |

Elbow Method (kneedle algorithm) points to K = **5**.
Silhouette Score is maximized at K = **7** (score = 0.3385).

**K selected for the final model: 5** (the diagnostics disagree (elbow=5, silhouette-best=7), but the silhouette curve is close to flat between them (gap = 0.0125, below the 0.03 threshold this pipeline requires to override the elbow). K=5 is kept as the more interpretable, lower-K segmentation -- this is a reasoned judgment call, not a mathematical proof that K=5 is uniquely correct.)

Final K-Means (K=5) fit on 3-D PCA space. Overall silhouette score: 0.3260.

## Phase 4: TRANSLATE (Reverse-Engineering Centroids into Business Personas)

Cluster sizes:
- Cluster 0: 355 orders (29.6%)
- Cluster 1: 241 orders (20.1%)
- Cluster 2: 199 orders (16.6%)
- Cluster 3: 159 orders (13.2%)
- Cluster 4: 246 orders (20.5%)

### Reverse-engineered centroid profile (original units, per cluster)

| Cluster | TotalPrice | UnitPrice | Quantity | ItemsInCart | HasCoupon | CustomerOrderCount | IsWeekendOrder | OrderStatus_Cancelled | OrderStatus_Returned | OrderStatus_Delivered | PaymentMethod_Credit Card | PaymentMethod_Gift Card | PaymentMethod_Online |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 631.23 | 275.21 | 2.47 | 4.95 | 0.81 | 1.02 | 0.03 | 0.22 | 0.14 | 0.25 | 0.20 | 0.13 | 0.23 |
| 1 | 2000.52 | 482.55 | 4.43 | 7.27 | 0.73 | 1.01 | 0.04 | 0.26 | 0.11 | 0.20 | 0.23 | 0.19 | 0.20 |
| 2 | 467.89 | 269.83 | 2.07 | 4.48 | 0.78 | 1.02 | 0.87 | 0.14 | 0.34 | 0.23 | 0.18 | 0.17 | 0.19 |
| 3 | 1713.70 | 450.35 | 3.91 | 6.67 | 0.74 | 1.01 | 0.90 | 0.18 | 0.30 | 0.21 | 0.21 | 0.21 | 0.16 |
| 4 | 785.07 | 359.37 | 2.27 | 4.55 | 0.62 | 1.02 | 0.08 | 0.21 | 0.23 | 0.06 | 0.15 | 0.29 | 0.26 |

### Business Personas

**Cluster 0 — Budget Weekday Shoppers** (355 orders, 29.6%)
- Profile: avg order value $631, avg qty 2.5, coupon usage 81%, weekend-order rate 3%, cancel rate 22%, return rate 14%
- Recommended action: Drive volume and frequency in this price-sensitive segment. Weekday email campaigns and lunch-hour push notifications, since this segment rarely shops on weekends.

**Cluster 1 — High-Value Weekday Shoppers** (241 orders, 20.1%)
- Profile: avg order value $2001, avg qty 4.4, coupon usage 73%, weekend-order rate 4%, cancel rate 26%, return rate 11%
- Recommended action: Protect this margin-rich segment with exclusive perks and early access. Weekday email campaigns and lunch-hour push notifications, since this segment rarely shops on weekends. Also shows an elevated cancellation rate (26% vs. 20% average across segments) worth monitoring.

**Cluster 2 — Budget Weekend Shoppers** (199 orders, 16.6%)
- Profile: avg order value $468, avg qty 2.1, coupon usage 78%, weekend-order rate 87%, cancel rate 14%, return rate 34%
- Recommended action: Drive volume and frequency in this price-sensitive segment. Weekend-only flash promotions and push notifications timed to their Saturday/Sunday shopping window. Also shows an elevated return rate (34% vs. 22% average across segments) worth monitoring.

**Cluster 3 — High-Value Weekend Shoppers** (159 orders, 13.2%)
- Profile: avg order value $1714, avg qty 3.9, coupon usage 74%, weekend-order rate 90%, cancel rate 18%, return rate 30%
- Recommended action: Protect this margin-rich segment with exclusive perks and early access. Weekend-only flash promotions and push notifications timed to their Saturday/Sunday shopping window. Also shows an elevated return rate (30% vs. 22% average across segments) worth monitoring.

**Cluster 4 — Mid-Tier Weekday Shoppers** (246 orders, 20.5%)
- Profile: avg order value $785, avg qty 2.3, coupon usage 62%, weekend-order rate 8%, cancel rate 21%, return rate 23%
- Recommended action: Nudge this segment toward the high-value tier. Weekday email campaigns and lunch-hour push notifications, since this segment rarely shops on weekends. Also shows a below-average delivered-order rate (6% vs. 19% average across segments) worth monitoring.

### Repeat-customer sanity check

11 customers placed more than one order. 2/11 of them land in the same cluster across all their orders.

## Output Files

- `dataset_with_clusters.csv` -- Task 1's cleaned dataset + `Cluster` label per order.
- `cluster_centroids_original_units.csv` -- reverse-engineered, human-readable centroids.
- `pca_scree_plot.png`, `elbow_method.png`, `silhouette_scores.png`, `silhouette_detail_plot.png`
- `clusters_pca_2d.png`, `clusters_pca_3d.png`
- `persona_summary.json` -- machine-readable persona + diagnostics summary.