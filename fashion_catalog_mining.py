#!/usr/bin/env python3
"""
Advanced Product Catalog & Pricing Strategy Analytics - Fashion Data (2022 scrape)
Run:  python fashion_catalog_mining.py "Fashion Data.csv" out_dir
Needs: pandas, numpy, scikit-learn, scipy, matplotlib   (no mlxtend: Apriori is implemented below)
Tested: Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, scipy 1.18.1, matplotlib 3.11.2
"""
import sys, json, itertools, os, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")

CSV = sys.argv[1] if len(sys.argv) > 1 else "Fashion Data.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "out"
os.makedirs(OUT, exist_ok=True)
RS = 42
rng = np.random.default_rng(RS)
M = {}                                   # metrics collected for the report
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

def log(*a):
    print(*a, flush=True)

# ------------------------------------------------------------------ 1. LOAD + AUDIT
cols = ["title", "brand", "date_stored", "selling_price", "star_rating", "size", "colour", "mrp",
        "category", "competitor"]
raw = pd.read_csv(CSV, low_memory=False, usecols=cols)
M["rows_raw"] = len(raw)
for c in ["selling_price", "star_rating", "mrp"]:
    raw[c] = pd.to_numeric(raw[c], errors="coerce")
raw["platform"] = raw["competitor"].replace({"Ajio_b": "Ajio B2B", "Ajio-Trends": "Ajio Trends",
                                              "bijnis": "Bijnis", "udaan": "Udaan"})
valid_plat = ["Ajio", "Ajio B2B", "Ajio Trends", "Bijnis", "Udaan"]
M["corrupt_rows"] = int((~raw["platform"].isin(valid_plat)).sum())
df = raw[raw["platform"].isin(valid_plat)].copy()

audit = {
    "missing_size_pct": round(df["size"].isna().mean() * 100, 1),
    "missing_colour_pct": round(df["colour"].isna().mean() * 100, 1),
    "missing_rating_pct": round(df["star_rating"].isna().mean() * 100, 1),
    "rating_zero_pct": round((df["star_rating"] == 0).mean() * 100, 1),
    "rating_median": float(df["star_rating"].median()),
    "selling_price_zero": int((df["selling_price"] == 0).sum()),
    "mrp_zero": int((df["mrp"] == 0).sum()),
    "sp_gt_mrp": int((df["selling_price"] > df["mrp"]).sum()),
    "mrp_max": float(df["mrp"].max()), "mrp_p99": float(df["mrp"].quantile(.99)),
    "mrp_p999": float(df["mrp"].quantile(.999)),
    "rated_share_by_platform_pct": (df.assign(r=df["star_rating"] > 0).groupby("platform")["r"].mean() * 100).round(1).to_dict(),
}
M["audit"] = audit
log("=== DATA QUALITY AUDIT ==="); log(json.dumps(audit, indent=1))

# before-cleaning descriptive stats (for before/after evidence)
before = df[["selling_price", "mrp"]].describe(percentiles=[.5, .99]).round(1)

# ------------------------------------------------------------------ 2. CLEANING + FEATURES
n0 = len(df)
df = df[(df["selling_price"] > 0) & (df["mrp"] > 0)]; n1 = len(df)          # placeholder zeros
df = df[df["selling_price"] <= df["mrp"]]; n2 = len(df)                      # inconsistent price pairs
key = ["title", "brand", "selling_price", "mrp", "category", "platform"]
print("Duplicate rows found:", df.duplicated(subset=key).sum())
df = df.drop_duplicates(key); n3 = len(df)                                   # repeated colour/size listings
M["cleaning_funnel"] = {"start": n0, "after_zero_price_removed": n1, "after_sp_le_mrp": n2, "after_dedup": n3}
cap_mrp, cap_sp = df["mrp"].quantile(.995), df["selling_price"].quantile(.995)
df["mrp_w"] = df["mrp"].clip(upper=cap_mrp); df["sp_w"] = df["selling_price"].clip(upper=cap_sp)
M["winsor_caps"] = {"mrp_p99.5": float(cap_mrp), "sp_p99.5": float(cap_sp)}
df["discount_pct"] = (df["mrp_w"] - df["sp_w"]) / df["mrp_w"] * 100
df["price_to_mrp"] = df["sp_w"] / df["mrp_w"]
df["log_mrp"], df["log_sp"] = np.log1p(df["mrp_w"]), np.log1p(df["sp_w"])
df["brand"] = df["brand"].fillna("UNKNOWN").str.strip().str.upper()
df["category"] = df["category"].fillna("Unknown").str.strip()
M["clean_rows"] = len(df)
M["after_stats"] = df[["sp_w", "mrp_w", "discount_pct"]].describe(percentiles=[.5, .99]).round(2).to_dict()
M["before_stats"] = before.to_dict()
M["n_brands"], M["n_categories"] = int(df["brand"].nunique()), int(df["category"].nunique())
M["discount_summary"] = df["discount_pct"].describe().round(2).to_dict()
M["rows_by_platform"] = df["platform"].value_counts().to_dict()
log("\n=== CLEANING FUNNEL ==="); log(M["cleaning_funnel"])

bins = [-0.01, 10, 30, 50, 70, 100.01]; labs = ["0-10%", "10-30%", "30-50%", "50-70%", "70%+"]
df["disc_tier"] = pd.cut(df["discount_pct"], bins=bins, labels=labs)
pb = [0, 300, 700, 1500, np.inf]; pl = ["<300", "300-700", "700-1500", "1500+"]
df["price_tier"] = pd.cut(df["sp_w"], bins=pb, labels=pl, right=False)
M["disc_tier_share"] = (df["disc_tier"].value_counts(normalize=True).reindex(labs) * 100).round(1).to_dict()

# EDA figure: before vs after distributions + discount hist
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
ax[0].hist(np.log10(raw["mrp"].replace(0, np.nan).dropna()), bins=60, color="#c0392b"); ax[0].set_title("MRP before cleaning (log10)")
ax[1].hist(df["log_mrp"] / np.log(10), bins=60, color="#1f77b4"); ax[1].set_title("MRP after capping + log")
ax[2].hist(df["discount_pct"], bins=50, color="#2e8b57"); ax[2].set_title("Derived discount %"); ax[2].set_xlabel("discount %")
plt.tight_layout(); plt.savefig(f"{OUT}/fig1_eda.png"); plt.close()

# segments for the audit
def seg(c):
    cl = c.lower()
    if any(k in cl for k in ["saree", "kurta", "ethnic", "dress material", "lehenga", "salwar", "dupatta"]): return "Ethnic"
    if any(k in cl for k in ["slipper", "sandal", "shoe", "footwear", "casual", "sport", "sneaker", "boot", "loafer", "flip"]): return "Footwear"
    if any(k in cl for k in ["shirt", "jean", "top", "dress", "trouser", "track", "sweater", "pant", "short", "jacket", "tee", "legging", "skirt", "bra"]): return "Western"
    return "Other"
df["segment"] = df["category"].map(seg)
M["segment_counts"] = df["segment"].value_counts().to_dict()

# ------------------------------------------------------------------ 3. CLUSTERING
FEATS = ["log_mrp", "log_sp", "discount_pct"]
X = StandardScaler().fit_transform(df[FEATS]); N = len(X)
sil_idx = rng.choice(N, size=min(10000, N), replace=False)
res = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=20, random_state=RS).fit(X)
    res.append(dict(k=k, sse=km.inertia_, silhouette=silhouette_score(X[sil_idx], km.labels_[sil_idx]),
                    dbi=davies_bouldin_score(X, km.labels_)))
    log(f"k={k} SSE={km.inertia_:.0f} sil={res[-1]['silhouette']:.3f} DBI={res[-1]['dbi']:.3f}")
R = pd.DataFrame(res); M["kmeans_grid"] = R.round(4).to_dict("records")
# Selection rule: silhouette alone always favours the trivial k=2 split here, so we take the k>=3 with the lowest Davies-Bouldin index
K = int(sys.argv[3]) if len(sys.argv) > 3 else int(R[R.k >= 3].loc[lambda r: r["dbi"].idxmin(), "k"])
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
ax[0].plot(R.k, R.sse, "o-"); ax[0].set_title("Elbow: SSE vs k"); ax[0].set_xlabel("k")
ax[1].plot(R.k, R.silhouette, "o-", color="#2e8b57"); ax[1].set_title("Silhouette vs k"); ax[1].set_xlabel("k")
ax[2].plot(R.k, R.dbi, "o-", color="#c0392b"); ax[2].set_title("Davies-Bouldin vs k (lower=better)"); ax[2].set_xlabel("k")
plt.tight_layout(); plt.savefig(f"{OUT}/fig3_elbow_silhouette.png"); plt.close()

km = KMeans(n_clusters=K, n_init=20, random_state=RS).fit(X); df["km"] = km.labels_
M["K"] = K
M["kmeans_final"] = dict(silhouette=float(silhouette_score(X[sil_idx], km.labels_[sil_idx])), dbi=float(davies_bouldin_score(X, km.labels_)), sse=float(km.inertia_))

# Ward hierarchical on a random sample (O(n^2) memory)
hs = rng.choice(N, size=6000, replace=False)
Z = linkage(X[hs], method="ward")
hl = fcluster(Z, t=K, criterion="maxclust") - 1
M["ward"] = dict(sample=len(hs), silhouette=float(silhouette_score(X[hs], hl)), dbi=float(davies_bouldin_score(X[hs], hl)),
                 ari_vs_kmeans=float(adjusted_rand_score(km.labels_[hs], hl)),
                 kmeans_sil_same_sample=float(silhouette_score(X[hs], km.labels_[hs])),
                 kmeans_dbi_same_sample=float(davies_bouldin_score(X[hs], km.labels_[hs])),
                 top_merge_heights=[round(float(h), 1) for h in Z[-6:, 2]])
fig, ax = plt.subplots(figsize=(9, 3.8))
dendrogram(Z, truncate_mode="lastp", p=30, ax=ax, color_threshold=Z[-(K - 1), 2], no_labels=True)
ax.axhline(Z[-(K - 1), 2] * 0.999, ls="--", c="k", lw=.8); ax.set_title(f"Ward dendrogram (6,000-listing sample, last 30 merges) - cut at k={K}")
ax.set_ylabel("Ward distance"); plt.tight_layout(); plt.savefig(f"{OUT}/fig4_dendrogram.png"); plt.close()

# baselines + stability
rand_lab = rng.integers(0, K, size=N)
q_lab = pd.qcut(df["sp_w"], K, labels=False).to_numpy()
M["baselines"] = dict(random_labels_sil=float(silhouette_score(X[sil_idx], rand_lab[sil_idx])),
                      price_quantile_bins_sil=float(silhouette_score(X[sil_idx], q_lab[sil_idx])))
aris = []
for s in range(10):
    sub = rng.choice(N, size=N // 2, replace=False)
    kms = KMeans(n_clusters=K, n_init=5, random_state=s).fit(X[sub])
    aris.append(adjusted_rand_score(km.labels_, kms.predict(X)))
M["stability_ari_mean_sd"] = [float(np.mean(aris)), float(np.std(aris))]

# PCA scatter
pca = PCA(2, random_state=RS).fit(X); P = pca.transform(X)
M["pca_var"] = pca.explained_variance_ratio_.round(3).tolist()
vi = rng.choice(N, size=12000, replace=False)
fig, ax = plt.subplots(figsize=(6.2, 4.6))
sc = ax.scatter(P[vi, 0], P[vi, 1], c=df["km"].to_numpy()[vi], s=4, cmap="tab10", alpha=.6)
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)"); ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
ax.legend(*sc.legend_elements(), title="cluster", loc="best", fontsize=7); ax.set_title("PCA projection of K-Means clusters (12k sample)")
plt.tight_layout(); plt.savefig(f"{OUT}/fig5_pca.png"); plt.close()

# profiles
def prof(g):
    top_cat = ", ".join(g["category"].value_counts().head(3).index)
    top_pl = g["platform"].value_counts(normalize=True).head(1)
    return pd.Series(dict(n=len(g), share_pct=round(len(g) / N * 100, 1), med_mrp=g["mrp"].median(), med_price=g["selling_price"].median(),
                          med_disc=round(g["discount_pct"].median(), 1), top_platform=f"{top_pl.index[0]} ({top_pl.iloc[0]*100:.0f}%)", top_categories=top_cat))
P_ = df.groupby("km").apply(prof); M["cluster_profiles"] = P_.reset_index().to_dict("records")
log("\n=== CLUSTER PROFILES ==="); log(P_.to_string())

# Model B: 4 features on rated Udaan listings only (ratings exist only there)
rb = df[(df["platform"] == "Udaan") & (df["star_rating"] > 0)].copy()
XB = StandardScaler().fit_transform(rb[FEATS].assign(rating=rb["star_rating"].clip(upper=5)))
resB = []
for k in range(2, 7):
    kb = KMeans(n_clusters=k, n_init=20, random_state=RS).fit(XB)
    resB.append(dict(k=k, silhouette=float(silhouette_score(XB, kb.labels_, sample_size=min(8000, len(XB)), random_state=RS)), dbi=float(davies_bouldin_score(XB, kb.labels_))))
M["modelB"] = dict(n=len(rb), grid=resB)
kbest = max(resB, key=lambda r: r["silhouette"])["k"]; kb = KMeans(n_clusters=kbest, n_init=20, random_state=RS).fit(XB); rb["kb"] = kb.labels_
M["modelB"]["k"] = kbest
M["modelB"]["profile"] = rb.groupby("kb").agg(n=("mrp", "size"), med_price=("selling_price", "median"), med_disc=("discount_pct", "median"), med_rating=("star_rating", "median")).round(2).reset_index().to_dict("records")
M["rating_discount_spearman"] = [float(x) for x in spearmanr(rb["discount_pct"], rb["star_rating"])]
M["price_discount_spearman_all"] = float(spearmanr(df["sp_w"], df["discount_pct"])[0])

# ------------------------------------------------------------------ 4. APRIORI (own implementation)
def apriori(B, names, attr, min_sup, max_len=3):
    """B: bool ndarray (n x m). attr: attribute id per column (items of the same attribute never co-occur)."""
    n = B.shape[0]; sup = {}
    s1 = B.mean(0); L1 = [i for i in range(B.shape[1]) if s1[i] >= min_sup]
    for i in L1: sup[(i,)] = s1[i]
    F = {1: [(i,) for i in L1]}
    Bf = B.astype(np.float32)
    if max_len >= 2:
        sub = Bf[:, L1]; co = (sub.T @ sub) / n
        F[2] = []
        for a, b in itertools.combinations(range(len(L1)), 2):
            i, j = L1[a], L1[b]
            if attr[i] != attr[j] and co[a, b] >= min_sup:
                sup[(i, j)] = co[a, b]; F[2].append((i, j))
    for k in range(3, max_len + 1):
        prev = set(F[k - 1]); cand = set()
        for x in F[k - 1]:
            for y in F[k - 1]:
                if x[:-1] == y[:-1] and x[-1] < y[-1]:
                    c = x + (y[-1],)
                    if all(tuple(sorted(set(c) - {e})) in prev for e in c): cand.add(c)
        F[k] = []
        for c in cand:
            s = np.logical_and.reduce([B[:, i] for i in c]).mean()
            if s >= min_sup: sup[c] = s; F[k].append(c)
    return sup

def rules_from(sup, names, min_conf, min_lift):
    out = []
    for iset, s in sup.items():
        if len(iset) < 2: continue
        for c in iset:
            ant = tuple(x for x in iset if x != c); conf = s / sup[ant]; lift = conf / sup[(c,)]
            if conf >= min_conf and lift >= min_lift:
                out.append(dict(antecedent=" & ".join(names[a] for a in ant), consequent=names[c], support=s * 100,
                                confidence=conf * 100, lift=lift, n_ant=len(ant)))
    return pd.DataFrame(out).sort_values("lift", ascending=False).reset_index(drop=True) if out else pd.DataFrame(columns=["antecedent", "consequent", "support", "confidence", "lift", "n_ant"])

# --- 4a. listing-level multi-attribute itemsets
top_b = df["brand"].value_counts().head(40).index; top_c = df["category"].value_counts().head(40).index
top_col = df["colour"].str.lower().str.split(",").str[0].str.strip().value_counts().head(10).index
D = pd.DataFrame({"Brand": df["brand"].where(df["brand"].isin(top_b)), "Category": df["category"].where(df["category"].isin(top_c)),
                  "Discount": df["disc_tier"].astype(object), "PriceTier": df["price_tier"].astype(object), "Platform": df["platform"],
                  "Colour": df["colour"].str.lower().str.split(",").str[0].str.strip().where(lambda s: s.isin(top_col))}).reset_index(drop=True)

def build(D):
    names, attr, cols_ = [], [], []
    for ai, c in enumerate(D.columns):
        for v in D[c].dropna().unique():
            names.append(f"{c}={v}"); attr.append(ai); cols_.append((D[c] == v).to_numpy())
    return np.column_stack(cols_), names, np.array(attr)

MIN_SUP, MIN_CONF, MIN_LIFT = 0.005, 0.30, 1.2
B, names, attr = build(D)
sup = apriori(B, names, attr, MIN_SUP, 3)
RL = rules_from(sup, names, MIN_CONF, MIN_LIFT)
M["apriori_listing"] = dict(n_tx=len(D), n_items=len(names), n_frequent=len(sup), n_rules=len(RL), thresholds=[MIN_SUP, MIN_CONF, MIN_LIFT])
RLs = RL[RL["support"] >= 0.5].sort_values("lift", ascending=False)
M["top_rules_listing"] = RLs.head(10).round(2).to_dict("records")
# discount-consequent rules (business use)
M["discount_rules_listing"] = RL[RL["consequent"].str.startswith("Discount=")].sort_values("lift", ascending=False).head(8).round(2).to_dict("records")
log("\n=== TOP 10 RULES (listing level, by lift) ==="); log(RLs.head(10).round(2).to_string())

# permutation baseline: shuffle every attribute column independently (keeps item frequencies, destroys co-occurrence)
perm = []
for p in range(10):
    Dp = pd.DataFrame({c: D[c].sample(frac=1, random_state=RS + 1000 * p + ci).reset_index(drop=True)   # independent shuffle per column
                       for ci, c in enumerate(D.columns)})
    Bp, npn, ap = build(Dp); sp = apriori(Bp, npn, ap, MIN_SUP, 3); Rp = rules_from(sp, npn, MIN_CONF, MIN_LIFT)
    perm.append(dict(rules=len(Rp), max_lift=float(Rp["lift"].max()) if len(Rp) else 1.0))
M["perm_listing"] = dict(runs=perm, mean_rules=float(np.mean([r["rules"] for r in perm])), max_lift_over_runs=float(max(r["max_lift"] for r in perm)))
log("permutation baseline:", M["perm_listing"])

# --- 4b. brand-level basket: items = categories a brand lists (cross-category co-occurrence)
bc = df.groupby("brand")["category"].agg(lambda s: set(s.value_counts()[lambda v: v >= 3].index))
bn = df.groupby("brand").size(); bc = bc[bn[bc.index] >= 20]
cats = pd.Series([c for s in bc for c in s]).value_counts(); cats = cats[cats >= 0.02 * len(bc)].index
BB = np.column_stack([bc.map(lambda s, c=c: c in s).to_numpy() for c in cats]); bnames = [f"Cat={c}" for c in cats]
battr = np.arange(len(bnames))
BSUP, BCONF, BLIFT = 0.02, 0.40, 1.5
supb = apriori(BB, bnames, battr, BSUP, 3); RB = rules_from(supb, bnames, BCONF, BLIFT)
M["apriori_brand"] = dict(n_tx=len(bc), n_items=len(bnames), n_rules=len(RB), thresholds=[BSUP, BCONF, BLIFT])
M["top_rules_brand"] = RB.head(10).round(2).to_dict("records")
permb = []
for p in range(10):
    r_ = np.random.default_rng(p); Bp = np.column_stack([r_.permutation(BB[:, j]) for j in range(BB.shape[1])])
    Rp = rules_from(apriori(Bp, bnames, battr, BSUP, 3), bnames, BCONF, BLIFT)
    permb.append(dict(rules=len(Rp), max_lift=float(Rp["lift"].max()) if len(Rp) else 1.0))
M["perm_brand"] = dict(runs=permb, mean_rules=float(np.mean([r["rules"] for r in permb])), max_lift_over_runs=float(max(r["max_lift"] for r in permb)))
log("\n=== TOP 10 RULES (brand-level category co-occurrence) ==="); log(RB.head(10).round(2).to_string()); log("permutation baseline:", M["perm_brand"])

fig, ax = plt.subplots(figsize=(6, 3.6))
ax.hist([r["max_lift"] for r in perm], bins=5, color="#999", label="permuted: max lift per run")
ax.axvline(RLs["lift"].max(), c="#c0392b", label=f"observed max lift = {RLs['lift'].max():.1f}"); ax.set_xlabel("lift"); ax.legend(fontsize=7)
ax.set_title("Observed vs permutation-null maximum lift (listing level)"); plt.tight_layout(); plt.savefig(f"{OUT}/fig6b_permutation.png"); plt.close()

# ------------------------------------------------------------------ 5. PRICING AUDIT
top_cats = df["category"].value_counts().head(12).index
ct = pd.crosstab(df.loc[df["category"].isin(top_cats), "category"], df.loc[df["category"].isin(top_cats), "disc_tier"], normalize="index").reindex(columns=labs) * 100
ct = ct.loc[df[df["category"].isin(top_cats)].groupby("category")["discount_pct"].median().sort_values().index]
ct.plot.barh(stacked=True, figsize=(8, 4.4), colormap="viridis"); plt.xlabel("% of listings"); plt.title("Discount tier distribution by category (top 12 categories)")
plt.legend(title="discount", bbox_to_anchor=(1, 1), fontsize=7); plt.tight_layout(); plt.savefig(f"{OUT}/fig7_discount_by_category.png"); plt.close()
M["category_audit"] = df[df["category"].isin(top_cats)].groupby("category").agg(n=("mrp", "size"), med_price=("selling_price", "median"), med_mrp=("mrp", "median"),
        med_disc=("discount_pct", "median"), share_over50=("discount_pct", lambda s: (s > 50).mean() * 100)).round(1).sort_values("n", ascending=False).reset_index().to_dict("records")
M["segment_audit"] = df.groupby("segment").agg(n=("mrp", "size"), med_price=("selling_price", "median"), med_disc=("discount_pct", "median"),
        share_over50=("discount_pct", lambda s: (s > 50).mean() * 100)).round(1).reset_index().to_dict("records")
M["platform_audit"] = df.groupby("platform").agg(n=("mrp", "size"), med_price=("selling_price", "median"), med_mrp=("mrp", "median"), med_disc=("discount_pct", "median")).round(1).reset_index().to_dict("records")

bs = df.groupby("brand").agg(n=("mrp", "size"), med_price=("selling_price", "median"), med_disc=("discount_pct", "median")).query("n >= 100")
bs = bs[bs.index != "UNKNOWN"]; mp, md = bs["med_price"].median(), bs["med_disc"].median()
bs["quadrant"] = np.where(bs.med_price >= mp, np.where(bs.med_disc < md, "Premium / Value-driven", "Premium / Discount-driven"),
                          np.where(bs.med_disc < md, "Budget / Value-driven", "Budget / Deep-discount"))
M["brand_matrix"] = dict(n_brands=len(bs), med_price_cut=float(mp), med_disc_cut=float(md), counts=bs["quadrant"].value_counts().to_dict(),
                         examples={q: bs[bs.quadrant == q].sort_values("n", ascending=False).head(5).round(1).reset_index()[["brand", "n", "med_price", "med_disc"]].to_dict("records") for q in bs.quadrant.unique()})
fig, ax = plt.subplots(figsize=(6.6, 4.6)); colors = {"Premium / Value-driven": "#1f77b4", "Premium / Discount-driven": "#ff7f0e", "Budget / Value-driven": "#2ca02c", "Budget / Deep-discount": "#d62728"}
for q, g in bs.groupby("quadrant"): ax.scatter(g.med_disc, g.med_price, s=np.sqrt(g.n) * 3, alpha=.6, c=colors[q], label=q)
ax.set_yscale("log"); ax.axvline(md, ls="--", c="grey", lw=.8); ax.axhline(mp, ls="--", c="grey", lw=.8)
for b, r in bs.sort_values("n", ascending=False).head(10).iterrows(): ax.annotate(b, (r.med_disc, r.med_price), fontsize=6)
ax.set_xlabel("median discount %"); ax.set_ylabel("median selling price (log)"); ax.legend(fontsize=6); ax.set_title(f"Brand positioning matrix ({len(bs)} brands, >=100 listings)")
plt.tight_layout(); plt.savefig(f"{OUT}/fig7b_brand_matrix.png"); plt.close()

json.dump(M, open(f"{OUT}/metrics.json", "w"), indent=1, default=str)
RLs.head(30).round(3).to_csv(f"{OUT}/rules_listing_top30.csv", index=False); RB.head(30).round(3).to_csv(f"{OUT}/rules_brand_top30.csv", index=False)
log("\nDONE. Outputs in", OUT)
