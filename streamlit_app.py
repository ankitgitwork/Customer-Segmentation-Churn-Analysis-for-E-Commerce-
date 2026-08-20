"""
Interactive Streamlit dashboard for the Customer Segmentation & Churn
Analysis project. Runs the full existing pipeline (src/generate_data.py,
src/rfm_segmentation.py, src/churn_model.py, src/statistical_tests.py)
and presents the results as a live, explorable dashboard.
"""

import os
import sys
import sqlite3

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import generate_data
import rfm_segmentation
import churn_model
import statistical_tests

st.set_page_config(
    page_title="Customer Segmentation & Churn Analysis",
    page_icon="📊",
    layout="wide",
)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DB_PATH = os.path.join(DATA_DIR, "ecommerce_customers.db")
os.makedirs(DATA_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Pipeline (cached so it only runs once per session, not on every interaction)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def run_pipeline():
    df = generate_data.generate_customers()
    conn = sqlite3.connect(DB_PATH)
    df.to_sql("customers", conn, if_exists="replace", index=False)
    conn.close()

    df_seg = rfm_segmentation.segment(df)
    summary = rfm_segmentation.segment_summary_from_sql()

    logreg, tree, scaler, X_train, X_test, y_train, y_test = churn_model.train_models(df)
    X_test_s = scaler.transform(X_test)
    threshold, recall, precision, probs = churn_model.tune_threshold_for_recall(
        logreg, X_test_s, y_test
    )
    preds = (probs >= threshold).astype(int)
    auc = roc_auc_score(y_test, probs)
    cm = confusion_matrix(y_test, preds)
    fpr, tpr, _ = roc_curve(y_test, probs)
    importances = (
        pd.Series(tree.feature_importances_, index=churn_model.FEATURES)
        .sort_values(ascending=False)
    )

    df_seg_full = statistical_tests.load_segmented()
    chi2, p_chi2, contingency = statistical_tests.chi_square_segment_vs_churn(df_seg_full)
    anova_results = {}
    for m in ["app_sessions_last_30d", "email_open_rate", "cart_abandon_rate"]:
        f_stat, p = statistical_tests.anova_by_segment(df_seg_full, m)
        anova_results[m] = (f_stat, p)

    return {
        "df_seg": df_seg,
        "summary": summary,
        "recall": recall,
        "precision": precision,
        "threshold": threshold,
        "auc": auc,
        "cm": cm,
        "fpr": fpr,
        "tpr": tpr,
        "importances": importances,
        "chi2": chi2,
        "p_chi2": p_chi2,
        "contingency": contingency,
        "anova_results": anova_results,
    }


with st.spinner("Running pipeline: generating data, segmenting, training model..."):
    r = run_pipeline()

df_seg = r["df_seg"]
summary = r["summary"]

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("📊 Customer Segmentation & Churn Analysis for E-Commerce")
st.caption(
    "RFM segmentation (scored via SQL window functions) + a recall-tuned churn "
    "model, validated with chi-square and ANOVA significance testing. "
    "Data is synthetically generated to mimic realistic e-commerce customer "
    "behavior — see the [GitHub repo](https://github.com/ankitgitwork/Customer-Segmentation-Churn-Analysis-for-E-Commerce-) for the full pipeline."
)

# ---------------------------------------------------------------------------
# Top KPI row
# ---------------------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)
k1.metric("Customers segmented", f"{len(df_seg):,}")
k2.metric("Churn model recall", f"{r['recall']:.1%}", help="At tuned decision threshold")
k3.metric("Precision", f"{r['precision']:.1%}")
k4.metric("ROC-AUC", f"{r['auc']:.3f}")

st.divider()

# ---------------------------------------------------------------------------
# Segment explorer
# ---------------------------------------------------------------------------
st.subheader("Customer Segments (RFM)")

col1, col2 = st.columns([1, 1])

with col1:
    colors = {"High-Value": "#2E86AB", "At-Risk": "#C1121F",
              "Dormant": "#6C757D", "New/Developing": "#6A994E"}
    fig = px.bar(
        summary, x="segment", y="customer_count", color="segment",
        color_discrete_map=colors, text="pct",
        labels={"customer_count": "Customers", "segment": "Segment"},
    )
    fig.update_traces(texttemplate="%{text}%", textposition="outside")
    fig.update_layout(showlegend=False, height=420)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    segments = ["All"] + list(df_seg["segment"].unique())
    picked = st.selectbox("Filter customers by segment", segments)
    view = df_seg if picked == "All" else df_seg[df_seg["segment"] == picked]
    st.dataframe(
        view[[
            "customer_id", "segment", "recency_days", "frequency", "monetary",
            "churned", "email_open_rate", "cart_abandon_rate",
        ]].head(200),
        use_container_width=True,
        height=380,
    )
    st.caption(f"Showing up to 200 of {len(view):,} customers in this view.")

st.divider()

# ---------------------------------------------------------------------------
# Churn model
# ---------------------------------------------------------------------------
st.subheader("Churn Model Performance")

c1, c2, c3 = st.columns([1, 1, 1])

with c1:
    cm = r["cm"]
    fig_cm = go.Figure(data=go.Heatmap(
        z=cm, x=["Predicted: Stay", "Predicted: Churn"],
        y=["Actual: Stay", "Actual: Churn"],
        colorscale="Blues", showscale=False,
        text=cm, texttemplate="%{text:,}", textfont={"size": 16},
    ))
    fig_cm.update_layout(title="Confusion Matrix", height=380)
    st.plotly_chart(fig_cm, use_container_width=True)

with c2:
    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(x=r["fpr"], y=r["tpr"], mode="lines",
                                  name=f"AUC = {r['auc']:.3f}", line=dict(color="#2E86AB", width=3)))
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                  line=dict(dash="dash", color="gray"), showlegend=False))
    fig_roc.update_layout(title="ROC Curve", xaxis_title="False Positive Rate",
                           yaxis_title="True Positive Rate", height=380)
    st.plotly_chart(fig_roc, use_container_width=True)

with c3:
    top_feats = r["importances"].head(8).sort_values()
    fig_imp = px.bar(
        x=top_feats.values, y=top_feats.index, orientation="h",
        labels={"x": "Importance", "y": ""}, title="Top Churn Drivers",
    )
    fig_imp.update_layout(height=380)
    st.plotly_chart(fig_imp, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# Statistical validation
# ---------------------------------------------------------------------------
st.subheader("Statistical Validation")

s1, s2 = st.columns([1, 1])

with s1:
    st.markdown("**Chi-square test — segment vs. churn**")
    st.dataframe(r["contingency"], use_container_width=True)
    sig = "significant" if r["p_chi2"] < 0.05 else "not significant"
    st.markdown(f"χ² = `{r['chi2']:.2f}`, p-value = `{r['p_chi2']:.6f}` — **{sig}** at p < 0.05")

with s2:
    st.markdown("**ANOVA — behavioral metrics by segment**")
    anova_df = pd.DataFrame([
        {"Metric": m, "F-statistic": f, "p-value": p,
         "Significant (p<0.05)": "Yes" if p < 0.05 else "No"}
        for m, (f, p) in r["anova_results"].items()
    ])
    st.dataframe(anova_df, use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "Built by Ankit Singh · [GitHub repo](https://github.com/ankitgitwork/Customer-Segmentation-Churn-Analysis-for-E-Commerce-) "
    "· Data regenerates fresh on first load of each new session."
)
