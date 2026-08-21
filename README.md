# Customer Segmentation & Churn Analysis for E-Commerce

[![Live Dashboard](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://customer-segmentation-ankit.streamlit.app/)

**🔗 Live interactive dashboard: [customer-segmentation-ankit.streamlit.app](https://customer-segmentation-ankit.streamlit.app/)**

RFM-based customer segmentation combined with a recall-optimized churn prediction model, validated with statistical significance testing.

> **Note on data:** this project uses a synthetically generated customer dataset (`src/generate_data.py`) built to mimic realistic e-commerce customer behavior, since the original company data isn't public. Engagement features are deliberately correlated with recency/frequency (as they would be in real data), so the segmentation and statistical results below are genuine, reproducible outputs of the pipeline — not hardcoded.

## Tech Stack
Python · Pandas · NumPy · SQL (SQLite — window functions for RFM quartiles, GROUP BY for segment summaries) · Scikit-learn (Logistic Regression, Decision Tree) · SciPy (chi-square, ANOVA) · Matplotlib · Streamlit + Plotly (live dashboard) · exports for Power BI

## What it does

1. **Data generation** — simulates ~20K customers with RFM fields plus 19 engineered behavioral features (app sessions, email engagement, cart abandonment, return rate, support tickets, etc.), loaded into a local SQLite DB (`ecommerce_customers.db`).
2. **RFM segmentation** (`src/rfm_segmentation.py`) — quartile boundaries for Recency, Frequency, and Monetary value are computed directly in SQL using window functions (`NTILE(4) OVER (...)`), then rolled up in Pandas into 4 business tiers: **High-Value, At-Risk, Dormant, New/Developing**. The final segment counts are read back out with a SQL `GROUP BY` query, not `pandas.value_counts()`.
3. **Churn model** (`src/churn_model.py`) — loads training data via a SQL query, then trains a logistic regression and a decision tree on 19 engineered features. Because missing an at-risk customer is costlier than a false alarm, the decision threshold is tuned to prioritize **recall** over raw accuracy.
4. **Statistical validation** (`src/statistical_tests.py`) — reads the segmented table back from SQLite and confirms segment differences are real, not noise: a chi-square test on segment-vs-churn association, and one-way ANOVA across 3 behavioral metrics (app sessions, email open rate, cart abandonment) by segment.
5. **Exports** — segment summary CSV written to `data/exports/`, ready to plug into Power BI.
6. **Live dashboard** (`streamlit_app.py`) — runs the full pipeline end-to-end and presents it as an interactive Streamlit app: filterable segment explorer, confusion matrix, ROC curve, feature importances, and the chi-square/ANOVA results — all in the browser, no setup required.

## Key findings (from this run)

| Metric | Result |
|---|---|
| Customers segmented | **20,000** (100% of the base) into 4 tiers |
| Segment mix | High-Value 18.5% · At-Risk 24.8% · Dormant 24.8% · New/Developing 31.8% |
| Churn model recall | **82.2%** (tuned threshold; precision 67.8%, ROC-AUC 0.91) |
| Chi-square (segment vs. churn) | p < 0.001 — segments are meaningfully associated with churn |
| ANOVA (3 behavioral metrics × segment) | all p < 0.001 — real behavioral differences between segments, not noise |

**Business takeaway:** the At-Risk High-Value overlap is the highest-priority group for win-back campaigns — they still transact frequently but show rising recency and falling engagement, the exact pattern the churn model is tuned to catch early.

## Charts

- `charts/rfm_segments.png` — customer distribution across the 4 RFM tiers
- `charts/churn_model_performance.png` — confusion matrix + ROC curve for the churn model
- Or explore them interactively in the **[live dashboard](https://customer-segmentation-ankit.streamlit.app/)**

## How to run

**Option 1 — the live dashboard, right in your browser:**
👉 [customer-segmentation-ankit.streamlit.app](https://customer-segmentation-ankit.streamlit.app/)

**Option 2 — run it locally:**

```bash
pip install -r requirements.txt
cd src
python main.py
```

This regenerates the dataset, runs segmentation, trains the churn model, runs the statistical tests, and saves charts to `/charts` and summary CSVs to `/data/exports`.

**Option 3 — run the Streamlit dashboard locally:**

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Project structure

```
customer-segmentation-churn/
├── README.md
├── requirements.txt
├── streamlit_app.py             # live interactive dashboard
├── src/
│   ├── generate_data.py        # synthetic customer + behavioral feature generator
│   ├── rfm_segmentation.py     # RFM scoring and 4-tier segmentation
│   ├── churn_model.py          # logistic regression + decision tree, recall-tuned
│   ├── statistical_tests.py    # chi-square + ANOVA significance testing
│   └── main.py                 # runs the full pipeline
├── data/                        # generated data (CSV), gitignored except exports
└── charts/                      # output PNG charts
```
