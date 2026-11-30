from pathlib import Path
import html
import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from demo_utils import (
    MODEL_KEYS,
    build_cold_start,
    build_recommendations,
    customer_model_comparison,
    product_associations,
)

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent

st.set_page_config(
    page_title="Banking Product Recommender",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap');
:root {
  --bg: #0a0a0a;
  --surface: #141414;
  --line: #2a2d2b;
  --text: #f4f5f4;
  --muted: #a4aba8;
  --accent: #00d9a3;
}
.stApp { background: var(--bg); color: var(--text); font-family: 'Inter', sans-serif; }
h1, h2, h3, h4 { font-family: 'Space Grotesk', sans-serif; letter-spacing: -0.025em; }
p, li, label, .stMarkdown { font-size: 16px; line-height: 1.6; }
a { color: var(--accent); }
[data-testid="stSidebar"] { background: #101210; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] h2 { font-size: 1.2rem; }
[data-testid="stHeader"], [data-testid="stToolbar"] { display: none; }
.block-container { max-width: 1440px; padding-top: 2.2rem; padding-bottom: 3rem; }
.app-header { display: flex; justify-content: space-between; align-items: flex-end; gap: 32px;
  border-bottom: 1px solid var(--line); padding: 0 0 26px 0; margin-bottom: 24px; }
.app-kicker { color: var(--accent); font-size: 12px; font-weight: 600; letter-spacing: .14em; text-transform: uppercase; }
.app-title { font-family: 'Space Grotesk', sans-serif; font-size: clamp(34px, 4vw, 56px);
  line-height: 1.04; font-weight: 600; letter-spacing: -.04em; margin: 10px 0 12px; }
.app-subtitle { color: var(--muted); font-size: 17px; max-width: 680px; }
.top-five { font-family: 'Space Grotesk', sans-serif; color: var(--accent); font-size: 70px;
  line-height: .85; font-weight: 600; white-space: nowrap; }
.top-five small { display: block; color: var(--muted); font-family: 'Inter', sans-serif;
  font-size: 11px; letter-spacing: .16em; margin-bottom: 10px; }
.profile-line { color: var(--muted); border-top: 1px solid var(--line); border-bottom: 1px solid var(--line);
  padding: 12px 0; margin: 4px 0 20px; }
.profile-line strong { color: var(--text); font-weight: 500; }
.section-label { color: var(--muted); font-size: 12px; font-weight: 600; letter-spacing: .1em;
  text-transform: uppercase; margin: 24px 0 8px; }
.recommendation { display: grid; grid-template-columns: 54px minmax(210px, .9fr) minmax(280px, 1.4fr) 150px;
  gap: 22px; align-items: center; padding: 19px 0; border-bottom: 1px solid var(--line); }
.recommendation:first-child { border-top: 1px solid var(--line); }
.rank { color: var(--accent); font-family: 'Space Grotesk', sans-serif; font-size: 28px; font-weight: 600; }
.product { font-family: 'Space Grotesk', sans-serif; font-size: 20px; font-weight: 600; }
.product-code { color: var(--muted); font-family: monospace; font-size: 11px; margin-top: 4px; }
.reason { color: var(--muted); font-size: 14px; line-height: 1.45; }
.score-number { color: var(--text); font-family: 'Space Grotesk', sans-serif; font-size: 19px; text-align: right; }
.score-label { color: var(--muted); font-size: 10px; letter-spacing: .08em; text-align: right; text-transform: uppercase; }
.score-track { height: 4px; background: #29302d; margin-top: 8px; width: 100%; }
.score-fill { height: 4px; background: var(--accent); }
.notice { background: var(--surface); border: 1px solid var(--line); border-radius: 6px;
  padding: 15px 18px; color: var(--muted); margin: 8px 0 20px; }
.notice strong { color: var(--text); }
[data-testid="stMetric"] { border-top: 1px solid var(--line); padding-top: 12px; }
[data-testid="stMetricLabel"] { color: var(--muted); }
[data-testid="stMetricValue"] { font-family: 'Space Grotesk', sans-serif; }
.stTabs [data-baseweb="tab-list"] { gap: 8px; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { border: 1px solid var(--line); border-radius: 999px; padding: 8px 18px;
  color: var(--muted); background: transparent; }
.stTabs [aria-selected="true"] { background: var(--accent) !important; color: #07130f !important;
  border-color: var(--accent) !important; }
.stButton button, .stDownloadButton button { border: 1px solid var(--accent); border-radius: 6px;
  background: var(--accent); color: #07130f; font-weight: 600; min-height: 44px; }
.stButton button:hover, .stDownloadButton button:hover { background: #21e6b4; border-color: #21e6b4; color: #07130f; }
.stButton button:focus-visible, .stDownloadButton button:focus-visible { outline: 3px solid #f4f5f4; outline-offset: 2px; }
[data-testid="stDataFrame"] { border: 1px solid var(--line); }
.footer { color: var(--muted); border-top: 1px solid var(--line); margin-top: 32px; padding-top: 18px; font-size: 13px; }
@media (max-width: 800px) {
  [data-testid="stHeader"] { display: block; background: transparent; }
  [data-testid="stToolbar"] { display: flex; }
  [data-testid="stToolbarActions"], [data-testid="stAppDeployButton"] { display: none; }
  .block-container { padding: 3.8rem 1rem 2rem; }
  .app-header { align-items: flex-start; gap: 12px; }
  .top-five { font-size: 42px; }
  .top-five small { display: none; }
  .recommendation { grid-template-columns: 38px 1fr 90px; gap: 12px; }
  .recommendation .reason { grid-column: 2 / 4; grid-row: 2; }
  .product { font-size: 18px; }
}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_customers():
    return pd.read_csv(BASE / "prototype_customers.csv")


@st.cache_resource
def load_scores():
    with np.load(BASE / "prototype_scores.npz") as data:
        return {key: data[key].copy() for key in data.files}


@st.cache_data
def load_project_outputs():
    comparison = pd.read_csv(ROOT / "outputs" / "model_comparison.csv")
    summary = json.loads((ROOT / "outputs" / "data_summary.json").read_text())
    product_info = json.loads((BASE / "products.json").read_text())
    return comparison, summary, product_info


customers = load_customers()
score_arrays = load_scores()
comparison, data_summary, product_info = load_project_outputs()
products = product_info["products"]
product_names = product_info["names"]
names = {code: product_names.get(code, code) for code in products}
similarity = product_associations(customers[products].to_numpy())

st.markdown("""
<div class="app-header">
  <div>
    <div class="app-kicker">DSA4060XA · Project 39</div>
    <div class="app-title">Banking Product Recommender</div>
    <div class="app-subtitle">Next-month product suggestions from real customer histories, with model evidence and responsible-use limits in one workspace.</div>
  </div>
  <div class="top-five"><small>RANKED PRODUCTS</small>05</div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("## Recommendation controls")
customer_type = st.sidebar.radio("Customer type", ["Existing customer", "New customer"])
is_new = customer_type == "New customer"

if is_new:
    user_id = None
    row = None
    profile = None
    owned = np.zeros(len(products), dtype=bool)
else:
    user_id = st.sidebar.selectbox(
        "Customer ID",
        customers["ncodpers"].tolist(),
        format_func=lambda value: f"Customer {value}",
    )
    row = int(customers.index[customers["ncodpers"] == user_id][0])
    profile = customers.iloc[row]
    owned = profile[products].to_numpy(dtype=float) > 0

model_label = st.sidebar.selectbox(
    "Recommendation model",
    list(MODEL_KEYS),
    disabled=is_new,
    help="The new-customer path always uses the popularity fallback.",
)
if is_new:
    model_label = "Popularity"

st.sidebar.markdown("---")
st.sidebar.caption("May 2016 test features")
st.sidebar.caption("10,000 saved customer profiles")
st.sidebar.caption("No model training in this app")

recommend_tab, compare_tab, card_tab = st.tabs([
    "Recommendations", "Model comparison", "Data and model card"
])

with recommend_tab:
    if is_new:
        records = build_cold_start(
            score_arrays["popularity"][0], products, product_names
        )
        st.markdown("""
        <div class="notice"><strong>New-customer fallback.</strong> No history is available, so the list uses product popularity from the development period.</div>
        """, unsafe_allow_html=True)
    else:
        scores = score_arrays[MODEL_KEYS[model_label]][row]
        records = build_recommendations(
            scores, owned, model_label, products, product_names, similarity
        )
        st.markdown(f"### Customer {user_id}")
        col1, col2, col3 = st.columns(3)
        col1.metric("Age", int(profile["age"]))
        col2.metric("Tenure", f"{int(profile['tenure_months'])} months")
        col3.metric("Products held", int(owned.sum()))
        st.markdown(
            f"<div class='profile-line'><strong>Segment</strong> · {html.escape(str(profile['segmento']))}"
            f" &nbsp;·&nbsp; <strong>Model</strong> · {html.escape(model_label)}</div>",
            unsafe_allow_html=True,
        )
        holdings = [names[products[j]] for j in np.flatnonzero(owned)]
        st.markdown("**Current products**")
        st.write(" · ".join(holdings) if holdings else "No products recorded at the feature date.")

    st.markdown("<div class='section-label'>Ranked products</div>", unsafe_allow_html=True)
    st.caption("Products already held are excluded. Bars compare each score with the top eligible product; they are not probabilities.")

    for record in records:
        st.markdown(f"""
        <div class="recommendation">
          <div class="rank">{record['Rank']:02d}</div>
          <div>
            <div class="product">{html.escape(record['Product'])}</div>
            <div class="product-code">{html.escape(record['Product code'])}</div>
          </div>
          <div class="reason">{html.escape(record['Explanation'])}</div>
          <div>
            <div class="score-number">{record['Relative score']:.0f}</div>
            <div class="score-label">Relative score</div>
            <div class="score-track"><div class="score-fill" style="width:{record['Relative score']:.1f}%"></div></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    result_table = pd.DataFrame(records)[[
        "Rank", "Product", "Product code", "Score", "Explanation"
    ]]
    filename = f"recommendations_{user_id if user_id is not None else 'new_customer'}.csv"
    st.download_button(
        "Download this list as CSV",
        result_table.to_csv(index=False).encode("utf-8"),
        filename,
        "text/csv",
    )
    with st.expander("How this list was produced"):
        st.markdown("""
- The models use customer records and product ownership before the target month.
- Products already held are masked before ranking.
- Hybrid scores combine item-based collaborative filtering with one-vs-product logistic regression.
- Association examples in the explanations are calculated from the 10,000 prototype profiles.
- Eligibility, suitability, consent, and fairness checks are outside this demonstration.
        """)

with compare_tab:
    st.markdown("### Held-out test results")
    st.caption("May 2016 · 3,006 customers with at least one product addition · Top-five ranking")
    metric = st.selectbox(
        "Metric",
        ["Precision@5", "Recall@5", "NDCG@5", "MAP@5", "Diversity", "Novelty", "Popularity share"],
    )
    chart = alt.Chart(comparison).mark_bar(color="#00D9A3").encode(
        x=alt.X("Model:N", sort=None, title=None, axis=alt.Axis(labelAngle=-45)),
        y=alt.Y(f"{metric}:Q", title=None),
        tooltip=["Model", alt.Tooltip(metric, format=".4f")],
    ).properties(height=320)
    st.altair_chart(chart, use_container_width=True)
    st.dataframe(
        comparison,
        hide_index=True,
        use_container_width=True,
        column_config={
            **{name: st.column_config.NumberColumn(format="%.4f") for name in comparison.columns if name not in ["Model", "evaluated_users"]},
            "evaluated_users": st.column_config.NumberColumn(format="%d"),
        },
    )
    st.caption("Higher diversity and novelty are preferable. Lower popularity share means less dependence on common products.")

    st.markdown("### Lists for the selected customer")
    if is_new:
        st.write("An existing customer is needed for customer-level model comparison. The new-customer path uses popularity only.")
    else:
        selected_scores = {key: values[row] for key, values in score_arrays.items()}
        customer_comparison = customer_model_comparison(
            selected_scores, owned, products, product_names
        )
        st.dataframe(customer_comparison, hide_index=True, use_container_width=True)

with card_tab:
    st.markdown("### Data and intended use")
    st.write("The project ranks products a customer may add in the next month. It is an educational recommender, not a financial-suitability system.")
    col1, col2 = st.columns([1, 1.4])
    with col1:
        st.markdown("**Source**")
        st.write("Santander Product Recommendation, Kaggle")
        st.markdown("**Observation period**")
        st.write("January 2015 to May 2016")
        st.markdown("**Prototype coverage**")
        st.write("10,000 customers · 16 products · Four models")
    with col2:
        st.markdown("**Cleaned analytical data**")
        st.write(f"{data_summary['cleaned_rows']:,} monthly rows from {data_summary['customers']:,} customers")
        st.markdown("**Modelling sample**")
        st.write("50,000 customers selected with seed 42")
        st.markdown("**Temporal evaluation**")
        st.write("Training before April 2016 · Validation in April · Final test in May")

    st.markdown("### Limits before any real use")
    st.markdown("""
- The data is historical, so current customer behaviour and products may differ.
- Only 16 usable products remain after cleaning.
- A high score shows a historical association, not eligibility or suitability.
- Age, sex, income, province, and segment need privacy and fairness review.
- A bank would need consent, eligibility rules, group-level testing, and a way to challenge offers.
    """)
    st.markdown("### Reproducibility")
    st.code("pip install -r requirements.txt\nstreamlit run app/app.py", language="bash")
    st.write("The app reads saved scores. It does not download the dataset or retrain the models.")

st.markdown("""
<div class="footer">DSA4060XA Individual Recommender Systems Project · Real anonymised customer records · Demonstration only, not financial advice</div>
""", unsafe_allow_html=True)
