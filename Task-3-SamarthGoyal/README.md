# Task 3 — Unsupervised Learning: Customer Segmentation (DecodeLabs)

## Files in this submission
- `task3_pipeline.py` — the full, reproducible pipeline (pandas, scikit-learn, kneed, matplotlib).
  Run with `python3 task3_pipeline.py` from inside this folder. `CLEANED_PATH` and every output
  path are relative to the working directory — nothing in this submission is an absolute path, so
  it reproduces unchanged on any machine. Verified by running it in a clean folder containing only
  this script and `cleaned_dataset.csv`.
- `task3_report.md` — auto-generated run log with every number the pipeline produced.
- `cleaned_dataset.csv` — **copied from Task 1's submission** (`Task-1-SamarthGoyal/cleaned_dataset.csv`),
  unchanged. See "Files carried forward from Task 1" below.
- `dataset_with_clusters.csv` — Task 1's cleaned dataset plus the final `Cluster` label per order.
- `cluster_centroids_original_units.csv` — the 5 cluster centroids, reverse-engineered out of
  PCA space and the StandardScaler back into original, human-readable units.
- `persona_summary.json` — machine-readable summary of the diagnostics and the 5 business personas.
- `pca_scree_plot.png` — cumulative explained variance vs. number of principal components.
- `elbow_method.png`, `silhouette_scores.png`, `silhouette_detail_plot.png` — the two "K" diagnostics.
- `clusters_pca_2d.png`, `clusters_pca_3d.png` — the final segmentation visualized in PCA space.
- `Data Science Project 3.pdf` — the project brief, carried forward for reference (same convention
  Tasks 1 and 2 used for their own briefs).
- `README.md` — this file.

## Files carried forward from Task 1 (not re-generated)
Per the internship instructions ("the tasks may be interlinked... use existing work product from
previous tasks"), this submission reuses Task 1's cleaning/feature-engineering output rather than
repeating it:

| File in this zip | Copied from | Relative path from this zip's root |
|---|---|---|
| `cleaned_dataset.csv` | `Task-1-SamarthGoyal.zip` → `Task-1-SamarthGoyal/cleaned_dataset.csv` | `./cleaned_dataset.csv` |

No other file was reused unchanged from Task 1 or Task 2 (Task 2's fraud-detection outputs are not
inputs to this clustering task). Everything else in this folder — `dataset_with_clusters.csv`,
`cluster_centroids_original_units.csv`, `persona_summary.json`, the 6 plots, `task3_report.md` — is
generated fresh by `task3_pipeline.py` from `cleaned_dataset.csv`.

## Unit of analysis
The shared dataset has 1,200 orders from 1,189 distinct customers — only 11 customers placed a
second order. A true "one row per customer" aggregation would therefore be nearly identical to the
order-level data for 99%+ of rows, so this pipeline clusters **at the order level** (consistent
with Tasks 1–2). As a sanity check, of the 11 customers who placed 2 orders, only 2 land in the
same cluster both times. This is reported as a fact, not interpreted as either a flaw or a
confirmation — with only 11 repeat customers there isn't enough data to draw a conclusion either
way about whether the segments reflect a stable per-customer identity.

## Pipeline — the Input-Process-Output (IPO) Architecture
1. **SCALE** — `StandardScaler` on all 39 non-identifier features (`OrderID`, `Date`, `CustomerID`,
   `ShippingAddress`, `TrackingNumber` excluded) so no single column (e.g. `TotalPrice` in hundreds
   of dollars) dominates Euclidean distance over smaller-scale behavioral flags.
2. **COMPRESS** — PCA is first run in full (39 components) to report the complete scree curve and
   the number of components needed to cross the enterprise 95% cumulative-variance threshold
   (**27 of 39 components**). The brief's own illustrative example uses a small set of continuous
   features (Age, Income, Spending Score), where ~4–5 components typically suffice for 95%
   variance; this dataset's feature set is more than half one-hot-encoded categorical dummies,
   which spread variance thinly across many components, so needing 27 here is a property of *this*
   dataset, not a pipeline error, and is reported as such rather than smoothed over. The brief's
   hard requirement — reducing to **2 or 3 dimensions** for the actual clustering — is applied
   next: the first **3 principal components** are used, retaining **16.3%** of total variance.
   This is a disclosed trade-off of fidelity for visualizability, not a claim that 3 components
   capture most of the signal.
3. **CLUSTER** — K-Means is fit for K = 2 to 10 inside the 3-D PCA space. The Elbow Method (WCSS,
   located with the `kneed` package's Kneedle algorithm) and the Silhouette Score are both computed
   as **diagnostics that estimate a reasonable K** — neither is a mathematical proof that one K
   value is uniquely correct, and this submission does not claim otherwise:
   - **Elbow Method → K = 5.**
   - **Silhouette Score → maximized at K = 7** (0.3385), only marginally above K = 5 (0.3260); the
     curve is close to flat from K=5 to K=9 (range 0.322–0.339).
   - Because the gap between the two is small (0.0125, below the 0.03 margin this pipeline
     requires to override the Elbow Method), **K = 5 is kept** as the more interpretable,
     lower-complexity segmentation. This is a documented judgment call, not an automatic result.
4. **TRANSLATE** — The 5 final centroids are mapped back through `pca.inverse_transform()` and
   `scaler.inverse_transform()` into original units, then named by (a) a relative price tier across
   the 5 clusters and (b) whichever two-sided behavioral trait (e.g. Weekend vs. Weekday, rather
   than only "high weekend rate" with no label for "low weekend rate") sits furthest, in population
   standard deviations, from the full dataset's mean for that cluster. A secondary risk callout
   (elevated cancellation/return rate, or a depressed delivered-order rate) is appended to the
   recommended action whenever a cluster shows one, even when it isn't the primary naming trait.

## Results

**Final model:** K-Means, K=5, fit on 3 PCA components. Overall silhouette score **0.326** — this
indicates real but only weak-to-moderate cluster separation (scores above ~0.5 would indicate
strong separation), consistent with clustering 39 mostly-sparse, mostly-binary features compressed
into 3 dimensions. The business personas below should be read as a useful starting segmentation,
not as a claim of sharply distinct customer types.

| Cluster | Size | Persona | Avg. Order Value | Coupon Use | Weekend Orders | Cancel Rate | Return Rate |
|---|---|---|---|---|---|---|---|
| 0 | 355 (29.6%) | Budget Weekday Shoppers | $631 | 81% | 3% | 22% | 14% |
| 1 | 241 (20.1%) | High-Value Weekday Shoppers | $2,001 | 73% | 4% | 26% | 11% |
| 2 | 199 (16.6%) | Budget Weekend Shoppers | $468 | 78% | 87% | 14% | 34% |
| 3 | 159 (13.2%) | High-Value Weekend Shoppers | $1,714 | 74% | 90% | 18% | 30% |
| 4 | 246 (20.5%) | Mid-Tier Weekday Shoppers | $785 | 62% | 8% | 21% | 23% |

**Business actions** (full text per cluster in `persona_summary.json`):
- **Clusters 2 & 3 (Weekend Shoppers, 29.8% of orders combined):** the single clearest behavioral
  signal in the data — weekend order rates of 87–90% vs. 3–8% elsewhere — so weekend-timed flash
  promotions are the highest-leverage lever here. Both also carry an elevated return rate (30–34%
  vs. ~22% average), worth monitoring alongside the marketing push.
- **Clusters 0, 1 & 4 (Weekday Shoppers, 70.2% combined):** weekday-timed email/push campaigns,
  split by price tier — exclusive perks for Cluster 1's high spenders, standard volume-driving
  offers for Cluster 0's budget segment, and upsell nudges for Cluster 4's mid-tier segment.
  Cluster 1 separately shows the highest cancellation rate in the dataset (26% vs. ~20% average)
  and Cluster 4 shows the lowest delivered-order rate (6% vs. ~19% average) — both flagged as
  secondary risk callouts worth operational attention, not folded silently into the marketing
  recommendation.

## Notes & limitations
- Retaining only 3 of 39 PCA dimensions (16.3% of variance) is a deliberate trade for the
  visualizable clustering the brief requires; a production segmentation could instead cluster on
  the 27-component, 95%-variance representation at the cost of losing the 2D/3D plots.
- The Elbow Method and Silhouette Score are heuristics for estimating K, not proofs of a single
  correct value — the silhouette curve here is close to flat across K=5–9, meaning several nearby
  K values are roughly equally defensible. K=5 was chosen for interpretability; a reviewer could
  reasonably choose K=7 instead without being "wrong."
- An overall silhouette score of 0.326 indicates weak-to-moderate cluster separation, not sharply
  distinct groups. The personas describe real, measurable average differences between segments,
  not hard boundaries between customer types.
- Persona secondary risk callouts use a population mean/std approximated from the K cluster
  centroids rather than every individual order, which is accurate here because the 5 clusters are
  reasonably balanced in size, but would need the exact per-order population statistics for a
  dataset with very uneven cluster sizes.
- The repeat-customer check (2/11 consistent) is reported as a fact; with only 11 repeat customers
  there is not enough data to conclude whether this reflects something real about customer
  stability or is simply what noise looks like at n=11.
