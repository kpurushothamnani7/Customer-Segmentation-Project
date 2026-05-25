"""
Customer Segmentation using K-Means Clustering
================================================
Features: RFM analysis + demographic attributes
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings("ignore")

# ─── Reproducibility ──────────────────────────────────────────────────────────
np.random.seed(42)

# ─── 1. Generate synthetic customer dataset ───────────────────────────────────

def generate_customers(n=1000):
    """Simulate realistic customer behavior across 4 natural segments."""
    segments = {
        "Champions":  dict(n=int(n*0.18), recency=(1,15),   freq=(6,12),  spend=(200,500), age=(28,45)),
        "Loyalists":  dict(n=int(n*0.30), recency=(10,40),  freq=(3,7),   spend=(80,220),  age=(25,42)),
        "At-risk":    dict(n=int(n*0.24), recency=(40,100), freq=(1,4),   spend=(40,120),  age=(32,58)),
        "Dormant":    dict(n=int(n*0.28), recency=(90,365), freq=(1,2),   spend=(10,60),   age=(40,70)),
    }
    rows = []
    for label, p in segments.items():
        k = p["n"]
        rows.append(pd.DataFrame({
            "customer_id":   range(len(rows)*100, len(rows)*100 + k),
            "recency_days":  np.random.randint(*p["recency"], k),
            "frequency":     np.random.randint(*p["freq"], k),
            "monetary_usd":  np.random.uniform(*p["spend"], k).round(2),
            "age":           np.random.randint(*p["age"], k),
            "tenure_months": np.random.randint(1, 60, k),
            "true_segment":  label,
        }))
    df = pd.concat(rows, ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    df["customer_id"] = [f"C{str(i).zfill(5)}" for i in range(len(df))]
    return df


# ─── 2. Preprocessing ─────────────────────────────────────────────────────────

def preprocess(df):
    features = ["recency_days", "frequency", "monetary_usd", "age", "tenure_months"]
    X = df[features].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, features, scaler


# ─── 3. Optimal k via Elbow + Silhouette ──────────────────────────────────────

def find_optimal_k(X_scaled, k_range=range(2, 9)):
    inertias, silhouettes = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, labels))
    return list(k_range), inertias, silhouettes


# ─── 4. Fit final model ───────────────────────────────────────────────────────

def fit_model(X_scaled, k=4):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    return km, labels, score


# ─── 5. Segment profiling ─────────────────────────────────────────────────────

SEGMENT_NAMES = {0: "Champions", 1: "Loyalists", 2: "At-risk", 3: "Dormant"}
COLORS = ["#3266ad", "#1D9E75", "#D85A30", "#888780"]

def profile_segments(df, labels, features):
    df = df.copy()
    df["cluster"] = labels
    profile = df.groupby("cluster")[features].mean().round(2)
    profile["count"] = df.groupby("cluster").size()
    profile["pct"] = (profile["count"] / len(df) * 100).round(1)
    # name clusters by recency rank (lowest recency = most active = Champions)
    rank = profile["recency_days"].rank().astype(int) - 1
    profile["segment_name"] = rank.map(SEGMENT_NAMES)
    return profile, df


# ─── 6. Visualisations ────────────────────────────────────────────────────────

def plot_elbow_silhouette(ks, inertias, silhouettes, save_path="outputs/01_elbow_silhouette.png"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Choosing optimal k", fontsize=13, fontweight="bold", y=1.01)

    ax1.plot(ks, inertias, "o-", color="#3266ad", linewidth=2)
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Inertia (within-cluster SSE)")
    ax1.set_title("Elbow method")
    ax1.axvline(4, linestyle="--", color="#D85A30", alpha=0.6, label="k=4 selected")
    ax1.legend(fontsize=9)
    ax1.grid(axis="y", alpha=0.3)

    ax2.plot(ks, silhouettes, "s-", color="#1D9E75", linewidth=2)
    ax2.set_xlabel("Number of clusters (k)")
    ax2.set_ylabel("Silhouette score")
    ax2.set_title("Silhouette analysis")
    ax2.axvline(4, linestyle="--", color="#D85A30", alpha=0.6, label="k=4 selected")
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_pca_scatter(X_scaled, labels, profile, save_path="outputs/02_pca_scatter.png"):
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    var = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=(9, 6))
    for c in range(4):
        mask = labels == c
        seg = profile.loc[c, "segment_name"]
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   c=COLORS[c], alpha=0.55, s=30, label=seg, edgecolors="none")

    ax.set_xlabel(f"PC1 ({var[0]:.1f}% variance)", fontsize=10)
    ax.set_ylabel(f"PC2 ({var[1]:.1f}% variance)", fontsize=10)
    ax.set_title("Customer clusters — PCA projection", fontsize=12, fontweight="bold")
    ax.legend(title="Segment", framealpha=0.9, fontsize=9)
    ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_segment_profile(profile, features, save_path="outputs/03_segment_profile.png"):
    display_features = ["recency_days", "frequency", "monetary_usd", "age", "tenure_months"]
    labels_map = {"recency_days": "Recency (days)", "frequency": "Frequency",
                  "monetary_usd": "Spend (USD)", "age": "Age", "tenure_months": "Tenure (mo)"}

    fig, axes = plt.subplots(1, len(display_features), figsize=(16, 4))
    fig.suptitle("Segment feature profiles", fontsize=13, fontweight="bold")

    for ax, feat in zip(axes, display_features):
        vals = []
        names = []
        for c in range(4):
            row = profile[profile["segment_name"] == SEGMENT_NAMES[c]]
            if not row.empty:
                vals.append(row[feat].values[0])
                names.append(SEGMENT_NAMES[c])
        bars = ax.bar(range(len(names)), vals, color=COLORS[:len(names)], width=0.6)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([n.split()[0] for n in names], fontsize=8, rotation=15)
        ax.set_title(labels_map[feat], fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(vals)*0.01,
                    f"{v:.0f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_revenue_share(df_labeled, profile, save_path="outputs/04_revenue_share.png"):
    seg_order = ["Champions", "Loyalists", "At-risk", "Dormant"]
    color_map = dict(zip(seg_order, COLORS))

    revenue = (df_labeled.groupby("cluster")["monetary_usd"].sum()
               .reset_index().merge(profile[["segment_name"]].reset_index(), on="cluster"))
    revenue = revenue.set_index("segment_name").reindex(seg_order)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))
    fig.suptitle("Revenue & size distribution", fontsize=13, fontweight="bold")

    wedges1, texts1, autotexts1 = ax1.pie(
        revenue["monetary_usd"],
        labels=revenue.index,
        colors=[color_map[s] for s in revenue.index],
        autopct="%1.0f%%", startangle=140,
        pctdistance=0.75, textprops={"fontsize": 9}
    )
    ax1.set_title("Revenue share")

    size_data = profile.set_index("segment_name").reindex(seg_order)["count"]
    wedges2, _, autotexts2 = ax2.pie(
        size_data,
        labels=size_data.index,
        colors=[color_map[s] for s in size_data.index],
        autopct="%1.0f%%", startangle=140,
        pctdistance=0.75, textprops={"fontsize": 9}
    )
    ax2.set_title("Customer count share")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_heatmap(profile, features, save_path="outputs/05_heatmap.png"):
    heat = profile.set_index("segment_name")[features]
    # z-score normalise for heatmap
    heat_norm = (heat - heat.mean()) / heat.std()
    heat_norm.columns = ["Recency", "Frequency", "Spend", "Age", "Tenure"]

    fig, ax = plt.subplots(figsize=(9, 4))
    sns.heatmap(heat_norm, annot=heat.values, fmt=".0f", cmap="RdYlGn_r",
                linewidths=0.5, ax=ax, cbar_kws={"label": "Z-score"})
    ax.set_title("Segment feature heatmap (raw values annotated)", fontsize=12, fontweight="bold")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ─── 7. Main pipeline ─────────────────────────────────────────────────────────

def main():
    import os
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    print("=== Customer Segmentation Pipeline ===\n")

    print("[1/6] Generating dataset...")
    df = generate_customers(n=1000)
    df.to_csv("data/customers.csv", index=False)
    print(f"      {len(df)} customers · {df.shape[1]} features\n")

    print("[2/6] Preprocessing (StandardScaler)...")
    X_scaled, features, scaler = preprocess(df)

    print("[3/6] Finding optimal k (elbow + silhouette)...")
    ks, inertias, silhouettes = find_optimal_k(X_scaled)
    best_k = ks[int(np.argmax(silhouettes))]
    print(f"      Best silhouette at k={best_k}  (using k=4 for interpretability)\n")
    plot_elbow_silhouette(ks, inertias, silhouettes)

    print("[4/6] Fitting KMeans (k=4)...")
    km, labels, score = fit_model(X_scaled, k=4)
    print(f"      Silhouette score: {score:.3f}\n")

    print("[5/6] Profiling segments...")
    profile, df_labeled = profile_segments(df, labels, features)
    print(profile[["segment_name", "count", "pct", "recency_days", "frequency", "monetary_usd"]].to_string())
    print()

    print("[6/6] Generating visualisations...")
    plot_pca_scatter(X_scaled, labels, profile)
    plot_segment_profile(profile, features)
    plot_revenue_share(df_labeled, profile)
    plot_heatmap(profile, features)

    df_labeled["segment"] = df_labeled["cluster"].map(
        profile["segment_name"].to_dict()
    )
    df_labeled.drop(columns=["true_segment", "cluster"]).to_csv(
        "outputs/segmented_customers.csv", index=False
    )
    print("\n  Saved: outputs/segmented_customers.csv")

    print(f"\n✓ Pipeline complete — silhouette score: {score:.3f}")
    print("  All charts saved in outputs/")


if __name__ == "__main__":
    main()