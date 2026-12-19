import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "output"

st.set_page_config(
    page_title="Fashion Analytics",
    page_icon="👗",
    layout="wide"
)


# --------------------------------------------------
# LOAD EXISTING ANALYSIS
# --------------------------------------------------

@st.cache_data
def load_metrics():
    with open(OUTPUT_DIR / "metrics.json", "r") as file:
        return json.load(file)


@st.cache_data
def load_csv(filename):
    path = OUTPUT_DIR / filename
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


try:
    metrics = load_metrics()
except FileNotFoundError:
    st.error("metrics.json not found. Please check the output folder.")
    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Fashion Analytics")
st.sidebar.caption("Product Catalogue & Pricing Intelligence")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Pricing Analytics",
        "Clustering",
        "Association Mining"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Data source: Fashion Data (2022 scrape)")


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("Fashion Product Catalogue & Pricing Analytics")

st.markdown(
    "An interactive exploration of fashion product listings, "
    "pricing patterns, market segments and product associations."
)

st.divider()


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.header("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Original Listings", f"{metrics['rows_raw']:,}")
    col2.metric("Cleaned Listings", f"{metrics['clean_rows']:,}")
    col3.metric("Unique Brands", f"{metrics['n_brands']:,}")
    col4.metric("Categories", f"{metrics['n_categories']:,}")

    st.subheader("Data Cleaning Funnel")

    funnel = metrics["cleaning_funnel"]

    funnel_df = pd.DataFrame({
        "Stage": [
            "Initial records",
            "After price cleaning",
            "After MRP validation",
            "After deduplication"
        ],
        "Listings": [
            funnel["start"],
            funnel["after_zero_price_removed"],
            funnel["after_sp_le_mrp"],
            funnel["after_dedup"]
        ]
    })

    fig = px.bar(
        funnel_df,
        x="Stage",
        y="Listings",
        text="Listings",
        title="Records retained during data cleaning"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Platform Distribution")

    platform_df = pd.DataFrame(
        list(metrics["rows_by_platform"].items()),
        columns=["Platform", "Listings"]
    )

    fig = px.pie(
        platform_df,
        names="Platform",
        values="Listings",
        hole=0.45
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Exploratory Data Analysis")

    image_path = OUTPUT_DIR / "fig1_eda.png"

    if image_path.exists():
        st.image(str(image_path), use_container_width=True)


# --------------------------------------------------
# PRICING ANALYTICS
# --------------------------------------------------

elif page == "Pricing Analytics":

    st.header("Pricing & Discount Analysis")

    discount = metrics["discount_summary"]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Average Discount",
        f"{discount['mean']:.1f}%"
    )

    col2.metric(
        "Median Discount",
        f"{discount['50%']:.1f}%"
    )

    col3.metric(
        "Maximum Discount",
        f"{discount['max']:.1f}%"
    )

    st.subheader("Discount Distribution")

    tier_df = pd.DataFrame(
        list(metrics["disc_tier_share"].items()),
        columns=["Discount Range", "Share (%)"]
    )

    fig = px.bar(
        tier_df,
        x="Discount Range",
        y="Share (%)",
        text="Share (%)",
        title="Distribution of Product Discounts"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Platform Comparison")

    platform_df = pd.DataFrame(metrics["platform_audit"])

    st.dataframe(
        platform_df,
        use_container_width=True,
        hide_index=True
    )

    fig = px.bar(
        platform_df,
        x="platform",
        y="med_disc",
        color="platform",
        title="Median Discount by Platform",
        labels={
            "platform": "Platform",
            "med_disc": "Median Discount (%)"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Category Analysis")

    category_df = pd.DataFrame(metrics["category_audit"])

    st.dataframe(
        category_df,
        use_container_width=True,
        hide_index=True
    )

    image_path = OUTPUT_DIR / "fig7_discount_by_category.png"

    if image_path.exists():
        st.image(str(image_path), use_container_width=True)

    st.subheader("Brand Positioning")

    brand_image = OUTPUT_DIR / "fig7b_brand_matrix.png"

    if brand_image.exists():
        st.image(str(brand_image), use_container_width=True)

    st.caption(
        "Brand positioning uses median selling price and median "
        "discount to distinguish four pricing quadrants."
    )


# --------------------------------------------------
# CLUSTERING
# --------------------------------------------------

elif page == "Clustering":

    st.header("Product Pricing Segmentation")

    final = metrics["kmeans_final"]

    col1, col2, col3 = st.columns(3)

    col1.metric("Selected Clusters", metrics["K"])
    col2.metric("Silhouette Score", f"{final['silhouette']:.3f}")
    col3.metric("Davies-Bouldin Index", f"{final['dbi']:.3f}")

    st.subheader("Selecting the Number of Clusters")

    grid_df = pd.DataFrame(metrics["kmeans_grid"])

    fig = px.line(
        grid_df,
        x="k",
        y="sse",
        markers=True,
        title="Elbow Method: K versus SSE"
    )

    st.plotly_chart(fig, use_container_width=True)

    fig = px.line(
        grid_df,
        x="k",
        y=["silhouette", "dbi"],
        markers=True,
        title="Clustering Evaluation Metrics"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cluster Profiles")

    cluster_df = pd.DataFrame(metrics["cluster_profiles"])

    st.dataframe(
        cluster_df,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Understanding the Clusters")

    for _, row in cluster_df.iterrows():

        with st.expander(f"Cluster {int(row['km'])}"):

            st.write(f"Listings: {row['n']:,}")
            st.write(f"Median MRP: ₹{row['med_mrp']:,.2f}")
            st.write(f"Median Selling Price: ₹{row['med_price']:,.2f}")
            st.write(f"Median Discount: {row['med_disc']:.1f}%")
            st.write(f"Leading Platform: {row['top_platform']}")
            st.write(f"Leading Categories: {row['top_categories']}")

    st.subheader("PCA Visualisation")

    pca = OUTPUT_DIR / "fig5_pca.png"

    if pca.exists():
        st.image(str(pca), use_container_width=True)

    st.write(
        "Explained variance by the first two principal components:",
        [f"{v * 100:.1f}%" for v in metrics["pca_var"]]
    )

    st.subheader("Hierarchical Clustering")

    ward = metrics["ward"]

    col1, col2, col3 = st.columns(3)

    col1.metric("Sample Size", f"{ward['sample']:,}")
    col2.metric("Silhouette", f"{ward['silhouette']:.3f}")
    col3.metric("ARI vs K-Means", f"{ward['ari_vs_kmeans']:.3f}")

    dendrogram = OUTPUT_DIR / "fig4_dendrogram.png"

    if dendrogram.exists():
        st.image(str(dendrogram), use_container_width=True)


# --------------------------------------------------
# ASSOCIATION MINING
# --------------------------------------------------

elif page == "Association Mining":

    st.header("Association Rule Mining")

    listing = metrics["apriori_listing"]
    brand = metrics["apriori_brand"]

    st.subheader("Listing-Level Associations")

    col1, col2, col3 = st.columns(3)

    col1.metric("Transactions", f"{listing['n_tx']:,}")
    col2.metric("Frequent Itemsets", listing["n_frequent"])
    col3.metric("Generated Rules", listing["n_rules"])

    rules = load_csv("rules_listing_top30.csv")

    if not rules.empty:

        st.subheader("Top Listing-Level Rules")

        st.dataframe(
            rules,
            use_container_width=True,
            hide_index=True
        )

    st.subheader("Brand-Level Associations")

    col1, col2, col3 = st.columns(3)

    col1.metric("Brand Transactions", f"{brand['n_tx']:,}")
    col2.metric("Items", brand["n_items"])
    col3.metric("Generated Rules", brand["n_rules"])

    brand_rules = load_csv("rules_brand_top30.csv")

    if not brand_rules.empty:

        st.subheader("Top Brand-Level Rules")

        st.dataframe(
            brand_rules,
            use_container_width=True,
            hide_index=True
        )

    st.subheader("Permutation Baseline")

    permutation = OUTPUT_DIR / "fig6b_permutation.png"

    if permutation.exists():
        st.image(str(permutation), use_container_width=True)

    st.caption(
        "Association does not establish causation. "
        "Rules should also be interpreted in light of their support "
        "and underlying transaction counts."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Fashion Product Catalogue & Pricing Analytics | "
    "Python • Pandas • Scikit-learn • Streamlit"
)