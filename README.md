# Fashion Product Catalogue & Pricing Analytics

An interactive data analytics project exploring fashion product catalogues, pricing patterns, discount strategies, and product relationships using Python, unsupervised machine learning, and association rule mining.

**🚀 Live Dashboard:** https://fashion-pricing-analysis.streamlit.app/

**📂 GitHub Repository:** https://github.com/sambit139/Fashion-Pricing-Analysis

---

## Overview

E-commerce fashion platforms contain extensive product catalogues with varying prices, discounts, brands, and product categories.

This project analyses a fashion product dataset to:

- Examine product pricing and discount distributions.
- Identify distinct product pricing segments using clustering.
- Discover associations between brands and product attributes.
- Analyse pricing patterns across platforms and categories.
- Present analytical findings through an interactive Streamlit dashboard.

## Dashboard Screenshots

The dashboard consists of four main analytical sections.

### 1. Overview

Dataset statistics, cleaning summary, platform distribution and exploratory data analysis.

![Overview Dashboard](screenshots/overview/overview-01.png)

![Exploratory Data Analysis](screenshots/overview/overview-02.png)

### 2. Pricing Analytics

Discount distributions, pricing tiers, platform-wise and category-wise pricing analysis, and brand positioning.

![Pricing Analytics](screenshots/pricing/pricing-01.png)

![Category Pricing Analysis](screenshots/pricing/pricing-02.png)

![Brand Positioning](screenshots/pricing/pricing-03.png)

### 3. Clustering Analysis

K-Means segmentation, evaluation metrics, cluster profiles, PCA visualisation and hierarchical clustering.

![Clustering Evaluation](screenshots/clustering/clustering-01.png)

![Cluster Profiles](screenshots/clustering/clustering-02.png)

![PCA Visualisation](screenshots/clustering/clustering-03.png)

![Hierarchical Clustering](screenshots/clustering/clustering-04.png)

### 4. Association Rule Mining

Apriori-based association analysis at listing and brand levels, evaluated using support, confidence and lift.

![Listing Association Rules](screenshots/association/association-01.png)

![Brand Association Rules](screenshots/association/association-02.png)

![Permutation Baseline Analysis](screenshots/association/association-03.png)

## Methodology

### Data Cleaning and Preprocessing

The dataset underwent:

- Missing and zero-price handling.
- Removal of records where selling price exceeded MRP.
- Duplicate removal.
- Winsorisation of extreme values.
- Feature preparation for clustering.

The cleaning process reduced the dataset from **194,242 raw rows to 90,882 cleaned records**.

### K-Means Clustering

K-Means was applied using three pricing-related features:

- Log-transformed MRP.
- Log-transformed selling price.
- Discount percentage.

The number of clusters was evaluated using SSE, Silhouette Score and Davies-Bouldin Index.

Five clusters were selected for the final segmentation based on the clustering evaluation results.

### Hierarchical Clustering

Ward-linkage hierarchical clustering was performed on a sample of 6,000 records.

A dendrogram was generated to visualise the hierarchical structure and compare the resulting segmentation with K-Means.

### Principal Component Analysis

PCA was used to reduce the feature space to two dimensions for visualisation.

The first two principal components explain approximately **99.7% of the variance** in the scaled clustering features.

### Association Rule Mining

A custom Apriori implementation was used to identify frequently occurring item combinations and generate association rules.

The analysis was performed at:

- Listing level.
- Brand level.

Rules were evaluated using:

- Support.
- Confidence.
- Lift.

A permutation-based baseline was also used to examine the strength of observed associations.

## Key Results

| Metric | Result |
|---|---:|
| Raw dataset | 194,242 rows |
| Cleaned dataset | 90,882 rows |
| Final K-Means clusters | 5 |
| K-Means Silhouette Score | 0.355 |
| K-Means Davies-Bouldin Index | 0.849 |
| PCA variance explained | 99.7% |
| Hierarchical clustering sample | 6,000 records |
| Listing-level association rules | 428 |
| Brand-level association rules | 170 |

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical operations |
| Scikit-learn | K-Means, scaling, PCA and evaluation |
| SciPy | Hierarchical clustering |
| Matplotlib | Statistical visualisations |
| Plotly | Interactive charts |
| Streamlit | Interactive dashboard and deployment |

## Project Structure

```text
Fashion-Pricing-Analysis/
│
├── app.py
├── fashion_catalog_mining.py
├── requirements.txt
├── .gitignore
├── README.md
│
├── screenshots/
│   ├── overview/
│   ├── pricing/
│   ├── clustering/
│   └── association/
│
└── output/
    ├── fig1_eda.png
    ├── fig3_elbow_silhouette.png
    ├── fig4_dendrogram.png
    ├── fig5_pca.png
    ├── fig6b_permutation.png
    ├── fig7_discount_by_category.png
    ├── fig7b_brand_matrix.png
    ├── metrics.json
    ├── rules_brand_top30.csv
    └── rules_listing_top30.csv
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/sambit139/Fashion-Pricing-Analysis.git
cd Fashion-Pricing-Analysis
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it using Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the dashboard

```bash
streamlit run app.py
```

The dashboard uses precomputed analytical outputs stored in the `output/` directory. The original dataset is not included in this repository.

### Re-running the Analysis

To execute the complete analysis pipeline, obtain the original dataset separately and place `Fashion Data.csv` in the project root.

Run:

```bash
python fashion_catalog_mining.py "Fashion Data.csv" "output"
```

This regenerates the analytical outputs used by the dashboard.

## Limitations

- The analysis is based on a static dataset rather than live e-commerce data.
- Clustering identifies statistical groupings, not predefined or verified business categories.
- Association rules indicate co-occurrence, not causation.
- Hierarchical clustering was performed on a sample rather than the entire dataset.
- The dashboard currently uses precomputed analytical results and does not automatically rerun the mining pipeline.

## Future Scope

- Integrate regularly updated product catalogue data.
- Add interactive product-level filtering.
- Explore additional clustering features and validation techniques.
- Improve association rule evaluation and business interpretation.
- Extend the dashboard with more advanced pricing insights.

## Author

**Sambit Sarkar**

Computer Engineering

[GitHub Profile](https://github.com/sambit139)

[Live Dashboard](https://fashion-pricing-analysis.streamlit.app/)