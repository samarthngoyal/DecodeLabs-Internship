"""
Task 3 -- Unsupervised Learning: Customer Segmentation (DecodeLabs)
=====================================================================
Builds on Task 1's cleaned_dataset.csv (no re-cleaning / re-EDA is performed).

Pipeline (the PDF's "Input-Process-Output" architecture):
  1. SCALE   -- StandardScaler on every numeric/engineered/encoded feature
               (identifier columns are excluded, exactly as in Tasks 1-2).
  2. COMPRESS -- PCA reduces the 39-column feature space to 3 principal
               components (the PDF's 2-3 dimension requirement), after first
               reporting the full 39-component scree curve and the number of
               components needed for the enterprise 95% cumulative-variance
               threshold, so the compression choice is justified, not assumed.
  3. CLUSTER -- K-Means is fit for K = 2..10 inside PCA space. The optimal K
               is estimated with both diagnostic gatekeepers from the PDF:
                 - Elbow Method (WCSS / inertia, kneedle algorithm)
                 - Silhouette Score (cohesion vs. separation)
               Both are heuristics, not proofs: they quantify a trade-off and
               point to a reasonable K, they do not establish a single
               "correct" K the way a hypothesis test would.
  4. TRANSLATE -- Final cluster centroids are reverse-engineered out of PCA
               space and out of the StandardScaler back to human-readable,
               original-unit feature values, then written up as named,
               actionable business personas.

Note on the unit of analysis: the shared dataset has 1,189 distinct
CustomerIDs across 1,200 orders (only 11 customers placed a 2nd order), so an
order-level and a customer-level clustering would be almost identical. This
pipeline clusters at the order level (consistent with Tasks 1-2) and reports
the few repeat customers' cluster distribution as a sanity check rather than
collapsing to 1,189 rows for a near-zero analytical difference.
"""

import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
from kneed import KneeLocator

warnings.filterwarnings("ignore")
np.random.seed(42)

CLEANED_PATH = "cleaned_dataset.csv"
OUT_DIR = "."
RANDOM_STATE = 42
PCA_DIMS_FOR_CLUSTERING = 3
K_RANGE = range(2, 11)

ID_COLS = ["OrderID", "Date", "CustomerID", "ShippingAddress", "TrackingNumber"]

report_lines = []


def log(line=""):
    print(line)
    report_lines.append(line)


def main():
    log("# Task 3 Pipeline Run Report\n")

    # ------------------------------------------------------------------
    # Load Task 1's cleaned, ML-ready dataset
    # ------------------------------------------------------------------
    df = pd.read_csv(CLEANED_PATH)
    log(f"Loaded Task 1's cleaned_dataset.csv: {df.shape[0]} rows x {df.shape[1]} columns.\n")

    feature_cols = [c for c in df.columns if c not in ID_COLS]
    X_raw = df[feature_cols].copy()
    log(f"## Phase 1: SCALE (Standardization)\n")
    log(f"Feature set for clustering: {len(feature_cols)} columns (identifier columns "
        f"{ID_COLS} excluded, consistent with Tasks 1-2).")

    # ------------------------------------------------------------------
    # 1. SCALE
    # ------------------------------------------------------------------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    log(f"StandardScaler fit on all {X_scaled.shape[1]} features -> mean ~0, std ~1 on every axis.\n")

    # ------------------------------------------------------------------
    # 2. COMPRESS (PCA)
    # ------------------------------------------------------------------
    log("## Phase 2: COMPRESS (Principal Component Analysis)\n")
    pca_full = PCA(n_components=min(X_scaled.shape), random_state=RANDOM_STATE)
    pca_full.fit(X_scaled)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    n_95 = int(np.argmax(cum_var >= 0.95) + 1)
    log(f"Full scree computed across all {len(cum_var)} possible components.")
    log(f"Components needed to cross the enterprise 95% cumulative-variance threshold: "
        f"**{n_95}** (cumulative variance = {cum_var[n_95 - 1]:.4f}).")
    log(f"First {PCA_DIMS_FOR_CLUSTERING} components alone explain "
        f"{cum_var[PCA_DIMS_FOR_CLUSTERING - 1]:.4f} of total variance.\n")

    # Scree plot
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(cum_var) + 1), cum_var, marker="o", ms=3, lw=1.5, color="#2c6e49")
    plt.axhline(0.95, color="#e07a5f", ls="--", lw=1.2, label="95% threshold")
    plt.axvline(n_95, color="#e07a5f", ls=":", lw=1.2)
    plt.xlabel("Number of Principal Components")
    plt.ylabel("Cumulative Explained Variance")
    plt.title("PCA Scree Plot: Cumulative Explained Variance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/pca_scree_plot.png", dpi=150)
    plt.close()

    # The task requires reducing to 2 or 3 dimensions for the clustering itself
    pca = PCA(n_components=PCA_DIMS_FOR_CLUSTERING, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    log(f"Final clustering PCA: {X_scaled.shape[1]} columns -> {PCA_DIMS_FOR_CLUSTERING} "
        f"principal components, retaining {pca.explained_variance_ratio_.sum():.4f} of variance "
        f"(PC1={pca.explained_variance_ratio_[0]:.4f}, PC2={pca.explained_variance_ratio_[1]:.4f}, "
        f"PC3={pca.explained_variance_ratio_[2]:.4f}).\n")

    # ------------------------------------------------------------------
    # 3. CLUSTER (K-Means + Elbow + Silhouette)
    # ------------------------------------------------------------------
    log("## Phase 3: CLUSTER (K-Means, K estimated with Elbow Method + Silhouette Score)\n")

    wcss = []
    sil_scores = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=RANDOM_STATE)
        labels_k = km.fit_predict(X_pca)
        wcss.append(km.inertia_)
        sil_scores.append(silhouette_score(X_pca, labels_k))

    knee = KneeLocator(list(K_RANGE), wcss, curve="convex", direction="decreasing")
    elbow_k = knee.elbow if knee.elbow is not None else list(K_RANGE)[0]
    best_sil_k = list(K_RANGE)[int(np.argmax(sil_scores))]

    log("| K | WCSS (Inertia) | Silhouette Score |")
    log("|---|---|---|")
    for k, w, s in zip(K_RANGE, wcss, sil_scores):
        log(f"| {k} | {w:.2f} | {s:.4f} |")
    log(f"\nElbow Method (kneedle algorithm) points to K = **{elbow_k}**.")
    log(f"Silhouette Score is maximized at K = **{best_sil_k}** "
        f"(score = {sil_scores[best_sil_k - list(K_RANGE)[0]]:.4f}).")

    # Reconcile the two gatekeepers. Neither diagnostic is a proof of a single
    # "correct" K; this is a documented, reasoned judgment call, not an
    # automatic or objective determination:
    #   - If they agree, use that K outright.
    #   - If they disagree, check how much silhouette score is actually left
    #     on the table by using the elbow K instead of the silhouette-best K.
    #     Only override the (more interpretable, lower) elbow K if the
    #     silhouette-best K is meaningfully better (>0.03 higher) -- a smaller
    #     gap is treated as "the curve is flat here" rather than a real signal
    #     to prefer a larger, less interpretable K.
    optimal_k = elbow_k
    elbow_sil = sil_scores[elbow_k - list(K_RANGE)[0]]
    best_sil_val = sil_scores[best_sil_k - list(K_RANGE)[0]]
    sil_gap = best_sil_val - elbow_sil
    if best_sil_k != elbow_k and abs(best_sil_k - elbow_k) <= 2 and sil_gap > 0.03:
        optimal_k = best_sil_k

    if optimal_k == elbow_k == best_sil_k:
        reconciliation_note = "the two diagnostics agree outright."
    elif optimal_k == best_sil_k:
        reconciliation_note = (
            f"the diagnostics disagree (elbow={elbow_k}, silhouette-best={best_sil_k}), and the "
            f"silhouette-best K scores meaningfully higher (gap = {sil_gap:.4f}, above the 0.03 "
            f"override threshold), so K={best_sil_k} is used despite the elbow pointing elsewhere."
        )
    else:
        reconciliation_note = (
            f"the diagnostics disagree (elbow={elbow_k}, silhouette-best={best_sil_k}), "
            f"but the silhouette curve is close to flat between them "
            f"(gap = {sil_gap:.4f}, below the 0.03 threshold this pipeline requires to override "
            f"the elbow). K={elbow_k} is kept as the more interpretable, lower-K segmentation -- "
            f"this is a reasoned judgment call, not a mathematical proof that K={elbow_k} is uniquely correct."
        )
    log(f"\n**K selected for the final model: {optimal_k}** ({reconciliation_note})\n")

    # Elbow plot
    plt.figure(figsize=(8, 5))
    plt.plot(list(K_RANGE), wcss, marker="o", color="#3d5a80")
    plt.axvline(elbow_k, color="#e07a5f", ls="--", lw=1.2, label=f"Elbow at K={elbow_k}")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("WCSS (Within-Cluster Sum of Squares)")
    plt.title("Elbow Method for Optimal K")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/elbow_method.png", dpi=150)
    plt.close()

    # Silhouette plot (score vs K)
    plt.figure(figsize=(8, 5))
    plt.plot(list(K_RANGE), sil_scores, marker="o", color="#8d4f9e")
    plt.axvline(best_sil_k, color="#e07a5f", ls="--", lw=1.2, label=f"Max at K={best_sil_k}")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Average Silhouette Score")
    plt.title("Silhouette Score for Optimal K")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/silhouette_scores.png", dpi=150)
    plt.close()

    # Final model
    final_km = KMeans(n_clusters=optimal_k, init="k-means++", n_init=10, random_state=RANDOM_STATE)
    cluster_labels = final_km.fit_predict(X_pca)
    final_sil = silhouette_score(X_pca, cluster_labels)
    log(f"Final K-Means (K={optimal_k}) fit on {PCA_DIMS_FOR_CLUSTERING}-D PCA space. "
        f"Overall silhouette score: {final_sil:.4f}.\n")

    # Per-cluster silhouette detail plot
    sample_sil = silhouette_samples(X_pca, cluster_labels)
    fig, ax = plt.subplots(figsize=(8, 5))
    y_lower = 10
    cmap = plt.get_cmap("tab10", optimal_k)
    for i in range(optimal_k):
        ith = np.sort(sample_sil[cluster_labels == i])
        size_i = ith.shape[0]
        y_upper = y_lower + size_i
        ax.fill_betweenx(np.arange(y_lower, y_upper), 0, ith, facecolor=cmap(i), alpha=0.8)
        ax.text(-0.02, y_lower + 0.5 * size_i, str(i))
        y_lower = y_upper + 10
    ax.axvline(x=final_sil, color="red", ls="--", label=f"Mean = {final_sil:.3f}")
    ax.set_xlabel("Silhouette Coefficient")
    ax.set_ylabel("Cluster")
    ax.set_title(f"Per-Cluster Silhouette Plot (K={optimal_k})")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/silhouette_detail_plot.png", dpi=150)
    plt.close()

    # 2D PCA scatter
    discrete_cmap_2d = plt.get_cmap("tab10", optimal_k)
    bounds_2d = np.arange(optimal_k + 1) - 0.5
    norm_2d = matplotlib.colors.BoundaryNorm(bounds_2d, discrete_cmap_2d.N)
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, cmap=discrete_cmap_2d,
                           norm=norm_2d, s=18, alpha=0.8)
    centers_2d = final_km.cluster_centers_[:, :2]
    plt.scatter(centers_2d[:, 0], centers_2d[:, 1], c="black", marker="X", s=200, label="Centroids")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.title(f"Customer Segments in PCA Space (K={optimal_k})")
    plt.legend(*scatter.legend_elements(), title="Cluster", loc="upper right")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/clusters_pca_2d.png", dpi=150)
    plt.close()

    # 3D PCA scatter -- discrete colormap with one color per cluster and a
    # colorbar whose ticks land exactly on the integer cluster labels (a
    # plain continuous "tab10" colorbar mislabels/mis-ticks for a discrete
    # label set).
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    discrete_cmap = plt.get_cmap("tab10", optimal_k)
    bounds = np.arange(optimal_k + 1) - 0.5
    norm = matplotlib.colors.BoundaryNorm(bounds, discrete_cmap.N)
    p = ax.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2], c=cluster_labels,
                    cmap=discrete_cmap, norm=norm, s=18, alpha=0.8)
    centers_3d = final_km.cluster_centers_
    ax.scatter(centers_3d[:, 0], centers_3d[:, 1], centers_3d[:, 2], c="black", marker="X", s=200)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.set_title(f"Customer Segments in 3D PCA Space (K={optimal_k})")
    cbar = fig.colorbar(p, ax=ax, label="Cluster", shrink=0.6, ticks=range(optimal_k))
    cbar.set_ticklabels([str(i) for i in range(optimal_k)])
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/clusters_pca_3d.png", dpi=150)
    plt.close()

    # ------------------------------------------------------------------
    # 4. TRANSLATE (reverse-engineer centroids + business personas)
    # ------------------------------------------------------------------
    log("## Phase 4: TRANSLATE (Reverse-Engineering Centroids into Business Personas)\n")

    centroids_pca = final_km.cluster_centers_
    centroids_scaled = pca.inverse_transform(centroids_pca)
    centroids_original = scaler.inverse_transform(centroids_scaled)
    centroid_df = pd.DataFrame(centroids_original, columns=feature_cols)
    centroid_df.insert(0, "Cluster", range(optimal_k))
    centroid_z_df = pd.DataFrame(centroids_scaled, columns=feature_cols)
    centroid_z_df.insert(0, "Cluster", range(optimal_k))

    df_out = df.copy()
    df_out["Cluster"] = cluster_labels

    cluster_sizes = df_out["Cluster"].value_counts().sort_index()
    log("Cluster sizes:")
    for c in range(optimal_k):
        pct = 100 * cluster_sizes[c] / len(df_out)
        log(f"- Cluster {c}: {cluster_sizes[c]} orders ({pct:.1f}%)")
    log("")

    persona_profile_cols = [
        "TotalPrice", "UnitPrice", "Quantity", "ItemsInCart",
        "HasCoupon", "CustomerOrderCount", "IsWeekendOrder",
        "OrderStatus_Cancelled", "OrderStatus_Returned", "OrderStatus_Delivered",
        "PaymentMethod_Credit Card", "PaymentMethod_Gift Card", "PaymentMethod_Online",
    ]
    persona_profile_cols = [c for c in persona_profile_cols if c in centroid_df.columns]

    log("### Reverse-engineered centroid profile (original units, per cluster)\n")
    log("| Cluster | " + " | ".join(persona_profile_cols) + " |")
    log("|---|" + "---|" * len(persona_profile_cols))
    for c in range(optimal_k):
        row = centroid_df.loc[centroid_df["Cluster"] == c, persona_profile_cols].iloc[0]
        vals = " | ".join(f"{v:.2f}" for v in row)
        log(f"| {c} | {vals} |")
    log("")

    personas = build_personas(centroid_df, centroid_z_df, cluster_sizes, len(df_out), optimal_k)
    log("### Business Personas\n")
    for p in personas:
        log(f"**Cluster {p['cluster']} — {p['name']}** ({p['size']} orders, {p['pct']:.1f}%)")
        log(f"- Profile: {p['profile']}")
        log(f"- Recommended action: {p['action']}")
        log("")

    # ------------------------------------------------------------------
    # Save outputs
    # ------------------------------------------------------------------
    df_out.to_csv(f"{OUT_DIR}/dataset_with_clusters.csv", index=False)
    centroid_df.to_csv(f"{OUT_DIR}/cluster_centroids_original_units.csv", index=False)

    with open(f"{OUT_DIR}/persona_summary.json", "w") as f:
        json.dump({
            "optimal_k": int(optimal_k),
            "elbow_k": int(elbow_k),
            "silhouette_best_k": int(best_sil_k),
            "final_silhouette_score": float(final_sil),
            "pca_components_used": PCA_DIMS_FOR_CLUSTERING,
            "pca_variance_retained": float(pca.explained_variance_ratio_.sum()),
            "components_for_95pct_variance": int(n_95),
            "personas": personas,
        }, f, indent=2)

    # Repeat-customer sanity check
    repeat_customers = df_out["CustomerID"].value_counts()
    repeat_customers = repeat_customers[repeat_customers > 1].index
    if len(repeat_customers) > 0:
        rc_df = df_out[df_out["CustomerID"].isin(repeat_customers)]
        consistent = (rc_df.groupby("CustomerID")["Cluster"].nunique() == 1).sum()
        log(f"### Repeat-customer sanity check\n")
        log(f"{len(repeat_customers)} customers placed more than one order. "
            f"{consistent}/{len(repeat_customers)} of them land in the same cluster across all their orders.\n")

    log("## Output Files\n")
    log("- `dataset_with_clusters.csv` -- Task 1's cleaned dataset + `Cluster` label per order.")
    log("- `cluster_centroids_original_units.csv` -- reverse-engineered, human-readable centroids.")
    log("- `pca_scree_plot.png`, `elbow_method.png`, `silhouette_scores.png`, `silhouette_detail_plot.png`")
    log("- `clusters_pca_2d.png`, `clusters_pca_3d.png`")
    log("- `persona_summary.json` -- machine-readable persona + diagnostics summary.")

    with open(f"{OUT_DIR}/task3_report.md", "w") as f:
        f.write("\n".join(report_lines))


def build_personas(centroid_df, centroid_z_df, cluster_sizes, total_n, k):
    """
    Names each cluster from its price tier (relative rank of TotalPrice across
    the K centroids) plus its single most distinguishing behavioral trait,
    with a secondary risk callout where one exists.

    Traits are read off `centroid_z_df`: each cluster's centroid mapped back
    into *StandardScaler* space, i.e. how many standard deviations of the
    full 1,200-order population that cluster's average sits from the
    population mean on each feature. This is deliberately NOT a z-score
    recomputed across only the K cluster means (which blows up for
    near-constant columns like `CustomerOrderCount`, where 99%+ of customers
    place exactly one order, and would spuriously declare "loyalty" the
    standout trait for every cluster).

    Traits are two-sided: a cluster that is distinctly BELOW the population
    mean on a trait (e.g. rarely orders on weekends) is just as much a real,
    nameable persona as one distinctly above it -- collapsing the "below
    average" direction into a generic fallback label discards information and
    was the main defect of the first version of this function (two clusters
    both landed on "General Shoppers" despite each having the single largest
    |z| in the whole table, just on the low side of a trait).
    """
    two_sided_traits = {
        "IsWeekendOrder": ("Weekend Shoppers", "Weekday Shoppers"),
        "HasCoupon": ("Coupon-Driven Buyers", "Coupon-Indifferent Buyers"),
        "OrderStatus_Delivered": ("Reliably Fulfilled Orders", "Fulfillment-at-Risk Orders"),
        "PaymentMethod_Gift Card": ("Gift-Card Shoppers", None),
        "OrderStatus_Cancelled": ("Cancellation-Prone Orders", None),
        "OrderStatus_Returned": ("Return-Prone Orders", None),
    }
    two_sided_traits = {c: v for c, v in two_sided_traits.items() if c in centroid_df.columns}
    risk_cols = ["OrderStatus_Cancelled", "OrderStatus_Returned", "OrderStatus_Delivered"]
    risk_cols = [c for c in risk_cols if c in centroid_df.columns]

    price_rank = centroid_df["TotalPrice"].rank(ascending=False, method="first")
    n_high = max(1, round(k / 3))
    n_low = max(1, round(k / 3))

    def price_tier(rank):
        if rank <= n_high:
            return "High-Value"
        if rank > k - n_low:
            return "Budget"
        return "Mid-Tier"

    z = centroid_z_df[list(two_sided_traits.keys())]
    pop_mean = {}  # filled in from centroid_df's own column means as a rough population reference
    for col in risk_cols:
        pop_mean[col] = centroid_df[col].mean()  # mean of the K centroids approximates the population mean closely for a balanced K-Means fit

    actions = {
        "Weekend Shoppers": "Weekend-only flash promotions and push notifications timed to their Saturday/Sunday shopping window.",
        "Weekday Shoppers": "Weekday email campaigns and lunch-hour push notifications, since this segment rarely shops on weekends.",
        "Coupon-Driven Buyers": "Flash sales, coupon campaigns, and buy-now-pay-later options to convert price sensitivity into volume.",
        "Coupon-Indifferent Buyers": "Skip discount-led messaging for this group; lead with product quality and service instead of price.",
        "Cancellation-Prone Orders": "Pre-shipment order verification and proactive support calls to cut cancellation losses.",
        "Return-Prone Orders": "Clearer product descriptions/sizing info and a tightened return policy for this segment.",
        "Reliably Fulfilled Orders": "Low fulfillment risk -- safe to prioritize for expansion/upsell campaigns without extra ops overhead.",
        "Fulfillment-at-Risk Orders": "Expedited fulfillment review and proactive status-update communication to reduce stalled/at-risk orders.",
        "Gift-Card Shoppers": "Gift-card balance reminder emails and cross-sell bundles at checkout.",
    }
    tier_action_prefix = {
        "High-Value": "Protect this margin-rich segment with exclusive perks and early access. ",
        "Mid-Tier": "Nudge this segment toward the high-value tier. ",
        "Budget": "Drive volume and frequency in this price-sensitive segment. ",
    }
    risk_callout = {
        "OrderStatus_Cancelled": "an elevated cancellation rate",
        "OrderStatus_Returned": "an elevated return rate",
        "OrderStatus_Delivered": "a below-average delivered-order rate",
    }

    personas = []
    for c in range(k):
        row = centroid_df[centroid_df["Cluster"] == c].iloc[0]
        size = int(cluster_sizes[c])
        pct = 100 * size / total_n

        tier = price_tier(price_rank[c])
        z_row = z.iloc[c].abs().sort_values(ascending=False)

        # Primary trait: the largest |z| whose sign has a defined label.
        primary_label = None
        primary_col = None
        for col in z_row.index:
            trait_z = centroid_z_df.iloc[c][col]
            high_label, low_label = two_sided_traits[col]
            label = high_label if trait_z >= 0 else low_label
            if label is not None:
                primary_label, primary_col = label, col
                break
        if primary_label is None:
            primary_label = "General Shoppers"

        name = f"{tier} {primary_label}"
        action = tier_action_prefix[tier] + actions.get(primary_label, "Standard lifecycle marketing.")

        # Secondary risk callout: the strongest risk-trait signal (cancel/
        # return elevated, or delivered depressed) that ISN'T already the
        # primary trait and clears a modest but real threshold (|z| > 0.1,
        # roughly a few percentage points above/below the population rate
        # for these binary features).
        secondary_note = None
        for col in risk_cols:
            if col == primary_col:
                continue
            trait_z = centroid_z_df.iloc[c][col]
            is_elevated = (col in ("OrderStatus_Cancelled", "OrderStatus_Returned") and trait_z > 0.1) or \
                          (col == "OrderStatus_Delivered" and trait_z < -0.1)
            if is_elevated:
                secondary_note = (
                    f"Also shows {risk_callout[col]} ({row[col] * 100:.0f}% vs. "
                    f"{pop_mean[col] * 100:.0f}% average across segments) worth monitoring."
                )
                break
        if secondary_note:
            action = f"{action} {secondary_note}"

        profile_bits = [
            f"avg order value ${row['TotalPrice']:.0f}",
            f"avg qty {row['Quantity']:.1f}",
            f"coupon usage {row['HasCoupon']*100:.0f}%",
        ]
        if "IsWeekendOrder" in row:
            profile_bits.append(f"weekend-order rate {row['IsWeekendOrder']*100:.0f}%")
        if "OrderStatus_Cancelled" in row:
            profile_bits.append(f"cancel rate {row['OrderStatus_Cancelled']*100:.0f}%")
        if "OrderStatus_Returned" in row:
            profile_bits.append(f"return rate {row['OrderStatus_Returned']*100:.0f}%")

        personas.append({
            "cluster": c,
            "name": name,
            "size": size,
            "pct": pct,
            "profile": ", ".join(profile_bits),
            "action": action,
        })
    return personas


if __name__ == "__main__":
    main()
