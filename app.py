import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, classification_report
)
from sklearn.preprocessing import label_binarize

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Universal Bank — Loan Campaign Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# GLOBAL STYLE
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f8f9fc; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    h1 { font-size: 1.9rem !important; font-weight: 700 !important; color: #1a2340 !important; }
    h2 { font-size: 1.35rem !important; font-weight: 600 !important; color: #1a2340 !important; }
    h3 { font-size: 1.1rem !important; font-weight: 600 !important; color: #1a2340 !important; }
    .metric-card {
        background: white; border-radius: 12px; padding: 18px 20px;
        box-shadow: 0 1px 6px rgba(0,0,0,0.07); text-align: center;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #1a2340; }
    .metric-label { font-size: 0.8rem; color: #6b7280; margin-top: 4px; text-transform: uppercase; letter-spacing: 0.04em; }
    .metric-sub { font-size: 0.85rem; color: #374151; margin-top: 6px; }
    .insight-box {
        background: #eef2ff; border-left: 4px solid #4f46e5;
        border-radius: 0 8px 8px 0; padding: 12px 16px;
        margin: 10px 0; font-size: 0.88rem; color: #312e81;
    }
    .warn-box {
        background: #fffbeb; border-left: 4px solid #f59e0b;
        border-radius: 0 8px 8px 0; padding: 12px 16px;
        margin: 10px 0; font-size: 0.88rem; color: #92400e;
    }
    .section-header {
        background: linear-gradient(90deg, #1a2340 0%, #2d3e6b 100%);
        color: white; padding: 10px 18px; border-radius: 10px;
        font-size: 1.05rem; font-weight: 600; margin: 18px 0 12px 0;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #e5e7eb; border-radius: 8px 8px 0 0;
        padding: 8px 20px; font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1a2340 !important; color: white !important;
    }
    .chart-caption {
        background: #f1f5f9; border-radius: 8px; padding: 10px 14px;
        font-size: 0.83rem; color: #475569; margin-top: 6px; line-height: 1.5;
    }
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# COLOUR PALETTE
# ─────────────────────────────────────────────
C_BLUE   = "#1d4ed8"
C_AMBER  = "#f59e0b"
C_GREEN  = "#059669"
C_RED    = "#dc2626"
C_SLATE  = "#64748b"
C_INDIGO = "#4f46e5"
C_TEAL   = "#0891b2"
C_PINK   = "#db2777"
PALETTE  = [C_BLUE, C_AMBER, C_GREEN, C_RED, C_INDIGO, C_TEAL, C_PINK, C_SLATE]

# ─────────────────────────────────────────────
# DATA LOADING & PREPROCESSING
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("UniversalBank.csv")
    df.columns = [c.strip() for c in df.columns]
    # Fix negative experience
    df["Experience"] = df["Experience"].clip(lower=0)
    return df

@st.cache_data
def preprocess(df):
    drop_cols = ["ID", "ZIP Code", "Experience"]
    X = df.drop(columns=drop_cols + ["Personal Loan"])
    y = df["Personal Loan"]
    return X, y

@st.cache_data
def train_models(df):
    X, y = preprocess(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    models = {
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=10,
                                                random_state=42, n_jobs=-1),
        "Gradient Boosted Tree": GradientBoostingClassifier(n_estimators=150, max_depth=5,
                                                            learning_rate=0.08, random_state=42),
    }
    results = {}
    trained = {}
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        y_pred_train = clf.predict(X_train)
        y_pred_test  = clf.predict(X_test)
        y_prob       = clf.predict_proba(X_test)[:, 1]
        fpr, tpr, _  = roc_curve(y_test, y_prob)
        roc_auc      = auc(fpr, tpr)
        results[name] = {
            "train_acc": accuracy_score(y_train, y_pred_train),
            "test_acc":  accuracy_score(y_test,  y_pred_test),
            "precision": precision_score(y_test, y_pred_test),
            "recall":    recall_score(y_test, y_pred_test),
            "f1":        f1_score(y_test, y_pred_test),
            "roc_auc":   roc_auc,
            "fpr": fpr, "tpr": tpr,
            "cm": confusion_matrix(y_test, y_pred_test),
            "y_test": y_test, "y_pred": y_pred_test, "y_prob": y_prob,
        }
        trained[name] = clf
    return results, trained, X_train, X_test, y_train, y_test, X, y

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def caption(text):
    st.markdown(f'<div class="chart-caption">💡 {text}</div>', unsafe_allow_html=True)

def insight(text):
    st.markdown(f'<div class="insight-box">📌 {text}</div>', unsafe_allow_html=True)

def warn(text):
    st.markdown(f'<div class="warn-box">⚠️ {text}</div>', unsafe_allow_html=True)

def section(text):
    st.markdown(f'<div class="section-header">📊 {text}</div>', unsafe_allow_html=True)

def pct(n, total):
    return f"{n:,}  ({n/total*100:.1f}%)"

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
df = load_data()
results, trained_models, X_train, X_test, y_train, y_test, X, y = train_models(df)

total     = len(df)
acceptors = int(df["Personal Loan"].sum())
rejectors = total - acceptors

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/a/a5/Bank_of_America_logo.svg/1200px-Bank_of_America_logo.svg.png",
             width=60)
    st.markdown("## 🏦 Universal Bank")
    st.markdown("**Loan Campaign Intelligence**")
    st.markdown("---")
    st.markdown("### Navigation")
    page = st.radio("Go to", [
        "🏠 Overview",
        "📈 Descriptive Analytics",
        "🔍 Diagnostic Analytics",
        "🤖 Predictive Models",
        "🎯 Prescriptive Analytics",
        "📂 Predict New Data"
    ])
    st.markdown("---")
    st.markdown("### Dataset Info")
    st.metric("Total Customers", f"{total:,}")
    st.metric("Loan Acceptors", f"{acceptors} ({acceptors/total*100:.1f}%)")
    st.metric("Features Used", "10")
    st.markdown("---")
    st.caption("Universal Bank · Marketing Analytics Suite · v1.0")

# ══════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════
if page == "🏠 Overview":
    st.title("🏦 Universal Bank — Loan Campaign Intelligence Dashboard")
    st.markdown("""
    > This dashboard helps the **Marketing Team** identify the right customers for personal loan campaigns —
    from exploratory insights to machine-learning predictions and hyper-personalised targeting strategies.
    """)

    c1, c2, c3, c4, c5 = st.columns(5)
    cards = [
        ("5,000", "Total Customers", ""),
        (f"{acceptors}", f"Loan Acceptors", f"9.6% of total"),
        (f"{rejectors:,}", "Did Not Accept", "90.4% of total"),
        ("10", "Predictive Features", "After cleaning"),
        ("3", "ML Models Trained", "DT · RF · GBT"),
    ]
    for col, (val, label, sub) in zip([c1,c2,c3,c4,c5], cards):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{val}</div>
                <div class="metric-label">{label}</div>
                <div class="metric-sub">{sub}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns([1.1, 0.9])

    with col1:
        section("Campaign Challenge & Objective")
        st.markdown("""
        Universal Bank's marketing budget has been **cut by 50%** this year.
        The task is to maximise personal loan conversions while spending less.

        The previous campaign had only a **9.6% acceptance rate** — meaning 90.4% of
        marketing spend was wasted on customers unlikely to convert. This dashboard
        solves that with data-driven targeting.

        **How to use this dashboard:**
        | Tab | What you learn |
        |-----|---------------|
        | 📈 Descriptive | Who are our customers? What does the data look like? |
        | 🔍 Diagnostic | Why did/didn't customers accept loans? What drives acceptance? |
        | 🤖 Predictive | How accurately can ML models identify loan-likely customers? |
        | 🎯 Prescriptive | Who exactly should we target? What segments give highest ROI? |
        | 📂 Predict New Data | Upload a customer list and get predictions instantly |
        """)

    with col2:
        section("Data Quality Summary")
        quality_items = [
            ("✅", "Zero missing values", "All 14 columns complete across 5,000 rows"),
            ("✅", "Target encoded (0/1)", "Personal Loan: 0 = No, 1 = Yes"),
            ("⚠️", "52 negative Experience rows", "Clamped to 0 — data entry errors"),
            ("⚠️", "Age & Experience: 99.4% correlated", "Experience dropped to prevent collinearity"),
            ("⚠️", "ZIP Code non-predictive", "Dropped — nominal ID, not ordinal"),
            ("⚠️", "Mortgage zero-inflated (69%)", "Kept as-is for tree models"),
            ("✅", "Class imbalance noted", "9.6% positive class — AUC-ROC used"),
        ]
        for icon, title, detail in quality_items:
            color = "#f0fdf4" if icon == "✅" else "#fffbeb"
            border = "#22c55e" if icon == "✅" else "#f59e0b"
            st.markdown(f"""
            <div style="background:{color}; border-left:3px solid {border};
                        padding:8px 12px; margin:5px 0; border-radius:0 6px 6px 0; font-size:0.84rem;">
                <strong>{icon} {title}</strong><br>
                <span style="color:#6b7280">{detail}</span>
            </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════
# PAGE 2 — DESCRIPTIVE ANALYTICS
# ══════════════════════════════════════════════
elif page == "📈 Descriptive Analytics":
    st.title("📈 Descriptive Analytics")
    st.markdown("Understanding the composition of our customer base — who they are and how they behave.")

    # ── Target Distribution
    section("1 · Target Variable Distribution — Personal Loan Acceptance")
    c1, c2 = st.columns([1, 2])
    with c1:
        fig = go.Figure(go.Pie(
            labels=["Did Not Accept (0)", "Accepted Loan (1)"],
            values=[rejectors, acceptors],
            hole=0.55,
            marker_colors=[C_BLUE, C_AMBER],
            textinfo="label+percent+value",
            textfont_size=12,
        ))
        fig.update_layout(
            title_text="Personal Loan — Class Distribution",
            title_font_size=14,
            showlegend=True,
            height=320,
            margin=dict(t=50, b=10, l=10, r=10)
        )
        st.plotly_chart(fig, use_container_width=True)
        caption("Only 9.6% of customers accepted the personal loan in the last campaign. "
                "This severe class imbalance means a model predicting 'No' every time would still be 90% accurate — "
                "so we use F1-Score and AUC-ROC as our true performance measures.")

    with c2:
        section("Key Descriptive Statistics")
        stats_df = df.drop(columns=["ID","ZIP Code"]).describe().T.round(2)
        stats_df.index.name = "Feature"
        stats_df = stats_df.reset_index()
        st.dataframe(stats_df, use_container_width=True, height=300)
        insight("Mean customer income is $45.3k, mean age is 45, and mean CC spending is $1.94k/month. "
                "However, loan acceptors have dramatically higher income ($145k mean) and CC spend ($3.9k/month), "
                "suggesting these are the two most separating features.")

    # ── Demographic distributions
    section("2 · Demographic Distributions")
    fig = make_subplots(rows=1, cols=3,
        subplot_titles=["Age Distribution", "Income Distribution ($000)", "Family Size Distribution"])

    fig.add_trace(go.Histogram(x=df["Age"], nbinsx=30, marker_color=C_BLUE, opacity=0.8,
                               name="Age"), row=1, col=1)
    fig.add_trace(go.Histogram(x=df["Income"], nbinsx=30, marker_color=C_GREEN, opacity=0.8,
                               name="Income"), row=1, col=2)
    fam_counts = df["Family"].value_counts().sort_index()
    fig.add_trace(go.Bar(x=[f"{i} member{'s' if i>1 else ''}" for i in fam_counts.index],
                         y=fam_counts.values, marker_color=C_AMBER, name="Family"), row=1, col=3)

    fig.update_layout(height=300, showlegend=False, margin=dict(t=50, b=30, l=30, r=20),
                      plot_bgcolor="white", paper_bgcolor="white")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor="#f1f5f9")
    st.plotly_chart(fig, use_container_width=True)
    caption("Age is approximately uniform between 25–65 years. Income is right-skewed — most customers earn under $100k, "
            "but high-earners are disproportionately represented among loan acceptors. "
            "Family sizes are evenly distributed across 1–4 members.")

    # ── Financial profile
    section("3 · Financial Profile of Customers")
    c1, c2 = st.columns(2)
    with c1:
        edu_map = {1: "Undergrad", 2: "Graduate", 3: "Advanced"}
        edu_counts = df["Education"].map(edu_map).value_counts()
        fig = px.bar(x=edu_counts.index, y=edu_counts.values,
                     color=edu_counts.index,
                     color_discrete_sequence=[C_BLUE, C_INDIGO, C_TEAL],
                     labels={"x": "Education Level", "y": "Number of Customers"},
                     title="Education Level Distribution",
                     text=edu_counts.values)
        fig.update_traces(textposition="outside")
        fig.update_layout(showlegend=False, height=300, plot_bgcolor="white",
                          margin=dict(t=50, b=30))
        st.plotly_chart(fig, use_container_width=True)
        caption("Undergraduates form the largest segment (~41%). Graduate and Advanced degree holders "
                "are nearly equal. Higher education correlates with greater loan acceptance rates.")

    with c2:
        mort_bins  = [0, 1, 100, 200, 300, 400, 700]
        mort_labs  = ["$0", "$1–100k", "$101–200k", "$201–300k", "$301–400k", "$400k+"]
        df["mort_bin"] = pd.cut(df["Mortgage"], bins=mort_bins, labels=mort_labs)
        mort_counts = df["mort_bin"].value_counts().sort_index()
        fig = px.bar(x=mort_labs, y=mort_counts.values,
                     color=mort_labs,
                     color_discrete_sequence=PALETTE,
                     labels={"x": "Mortgage Value", "y": "Number of Customers"},
                     title="Mortgage Value Distribution",
                     text=mort_counts.values)
        fig.update_traces(textposition="outside")
        fig.update_layout(showlegend=False, height=300, plot_bgcolor="white",
                          margin=dict(t=50, b=30))
        st.plotly_chart(fig, use_container_width=True)
        caption("69% of customers have zero mortgage — they are renters or fully paid-off homeowners. "
                "Among those with high mortgages ($400k+), loan acceptance jumps to nearly 50%, "
                "suggesting large asset holders still seek additional credit.")

    # ── Product ownership
    section("4 · Existing Product Ownership")
    products = {
        "Has Securities Account": df["Securities Account"].sum(),
        "Has CD Account": df["CD Account"].sum(),
        "Uses Online Banking": df["Online"].sum(),
        "Uses Bank Credit Card": df["CreditCard"].sum(),
        "Has Personal Loan": df["Personal Loan"].sum(),
    }
    pdata = pd.DataFrame({"Product": list(products.keys()), "Count": list(products.values())})
    pdata["Percentage"] = (pdata["Count"] / total * 100).round(1)
    pdata["Label"] = pdata.apply(lambda r: f"{r['Count']:,} ({r['Percentage']}%)", axis=1)

    fig = px.bar(pdata, x="Count", y="Product", orientation="h",
                 color="Percentage", color_continuous_scale="Blues",
                 text="Label",
                 title="Product Penetration Across 5,000 Customers")
    fig.update_traces(textposition="outside")
    fig.update_layout(height=280, plot_bgcolor="white", margin=dict(t=50, b=30, l=200),
                      coloraxis_showscale=False)
    fig.update_xaxes(range=[0, 4000])
    st.plotly_chart(fig, use_container_width=True)
    caption("Online banking has the highest penetration (59.7%), while CD Account ownership is the rarest (6%). "
            "The CD Account is a particularly valuable signal — customers with CDs accept personal loans at a 46% rate. "
            "Only 9.6% currently hold a personal loan, signalling a large untapped market.")

# ══════════════════════════════════════════════
# PAGE 3 — DIAGNOSTIC ANALYTICS
# ══════════════════════════════════════════════
elif page == "🔍 Diagnostic Analytics":
    st.title("🔍 Diagnostic Analytics")
    st.markdown("Investigating *why* customers accept or decline personal loans — identifying the strongest behavioural and financial drivers.")

    # ── Correlation
    section("1 · Feature Correlation with Personal Loan Acceptance")
    X_corr, y_corr = preprocess(df)
    corr_df = X_corr.copy()
    corr_df["Personal Loan"] = y_corr
    corr_vals = corr_df.corr()["Personal Loan"].drop("Personal Loan").sort_values(ascending=False)

    colors_bar = [C_BLUE if v >= 0.1 else (C_TEAL if v > 0 else C_RED) for v in corr_vals.values]
    fig = go.Figure(go.Bar(
        x=corr_vals.values, y=corr_vals.index,
        orientation="h", marker_color=colors_bar,
        text=[f"{v:.3f}" for v in corr_vals.values],
        textposition="outside",
    ))
    fig.update_layout(
        title="Pearson Correlation of Each Feature with Personal Loan Target",
        xaxis_title="Correlation Coefficient",
        yaxis_title="Feature",
        height=380, plot_bgcolor="white",
        xaxis=dict(range=[-0.08, 0.6], gridcolor="#f1f5f9", zeroline=True, zerolinecolor="#cbd5e1"),
        margin=dict(t=50, b=30, l=160)
    )
    st.plotly_chart(fig, use_container_width=True)
    caption("Income (0.50) and CCAvg (0.37) are the strongest continuous predictors. "
            "CD Account (0.32) is the most powerful binary signal. "
            "Online banking and CreditCard ownership show negligible correlation — they are poor predictors on their own.")

    # ── Income + CCAvg by loan
    section("2 · Income & Credit Card Spend by Loan Status")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.box(df, x=df["Personal Loan"].map({0:"No Loan", 1:"Accepted Loan"}),
                     y="Income", color=df["Personal Loan"].map({0:"No Loan", 1:"Accepted Loan"}),
                     color_discrete_map={"No Loan": C_BLUE, "Accepted Loan": C_AMBER},
                     labels={"x": "Loan Status", "y": "Annual Income ($000)"},
                     title="Income Distribution by Loan Status",
                     points="outliers")
        fig.update_layout(showlegend=False, height=340, plot_bgcolor="white",
                          margin=dict(t=50, b=30))
        st.plotly_chart(fig, use_container_width=True)
        caption("Loan acceptors have a much higher and tighter income distribution ($122k–$172k interquartile range) "
                "vs non-acceptors ($35k–$84k). Income above ~$100k is a near-necessary condition for loan acceptance.")

    with c2:
        fig = px.box(df, x=df["Personal Loan"].map({0:"No Loan", 1:"Accepted Loan"}),
                     y="CCAvg", color=df["Personal Loan"].map({0:"No Loan", 1:"Accepted Loan"}),
                     color_discrete_map={"No Loan": C_BLUE, "Accepted Loan": C_AMBER},
                     labels={"x": "Loan Status", "y": "Avg Monthly CC Spend ($000)"},
                     title="CC Spend Distribution by Loan Status",
                     points="outliers")
        fig.update_layout(showlegend=False, height=340, plot_bgcolor="white",
                          margin=dict(t=50, b=30))
        st.plotly_chart(fig, use_container_width=True)
        caption("Loan acceptors spend on average $3.9k/month on credit cards vs $1.7k for non-acceptors. "
                "High CC spend signals financial confidence and willingness to use credit products — "
                "making it a strong proxy for loan readiness.")

    # ── Acceptance rate by categorical features
    section("3 · Loan Acceptance Rate by Customer Segments")
    c1, c2 = st.columns(2)
    with c1:
        inc_bins = [0, 50, 100, 150, 200, 250]
        inc_labs = ["< $50k", "$50–100k", "$100–150k", "$150–200k", "$200k+"]
        df["inc_bin"] = pd.cut(df["Income"], bins=inc_bins, labels=inc_labs)
        rate = df.groupby("inc_bin", observed=True)["Personal Loan"].mean().mul(100).round(1)
        cnt  = df.groupby("inc_bin", observed=True)["Personal Loan"].count()

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=rate.index.tolist(), y=rate.values,
            marker_color=[C_SLATE, C_TEAL, C_BLUE, C_AMBER, C_INDIGO],
            text=[f"{v:.1f}%<br>n={cnt[i]:,}" for i, v in zip(rate.index, rate.values)],
            textposition="outside"
        ))
        fig.update_layout(title="Loan Acceptance Rate by Income Bracket",
                          yaxis_title="Acceptance Rate (%)", height=320,
                          plot_bgcolor="white", yaxis=dict(range=[0, 65], gridcolor="#f1f5f9"),
                          margin=dict(t=50, b=30))
        st.plotly_chart(fig, use_container_width=True)
        caption("Zero acceptance below $50k income. Rate jumps to 28.6% for $100–150k earners "
                "and peaks at 50.5% for the $150–200k bracket — confirming income as the primary threshold variable.")

    with c2:
        edu_map = {1: "Undergrad", 2: "Graduate", 3: "Advanced"}
        df["edu_label"] = df["Education"].map(edu_map)
        rate2 = df.groupby("edu_label")["Personal Loan"].mean().mul(100).round(1)
        cnt2  = df.groupby("edu_label")["Personal Loan"].count()

        fig2 = go.Figure()
        fig2.add_trace(go.Bar(
            x=rate2.index.tolist(), y=rate2.values,
            marker_color=[C_TEAL, C_BLUE, C_INDIGO],
            text=[f"{v:.1f}%<br>n={cnt2[i]:,}" for i, v in zip(rate2.index, rate2.values)],
            textposition="outside"
        ))
        fig2.update_layout(title="Loan Acceptance Rate by Education Level",
                           yaxis_title="Acceptance Rate (%)", height=320,
                           plot_bgcolor="white", yaxis=dict(range=[0, 22], gridcolor="#f1f5f9"),
                           margin=dict(t=50, b=30))
        st.plotly_chart(fig2, use_container_width=True)
        caption("Graduate and Advanced degree holders are 3x more likely to accept loans than undergraduates (13% vs 4.4%). "
                "Higher education typically correlates with higher income and greater financial literacy — both drivers of loan appetite.")

    # ── CD account & mortgage
    section("4 · CD Account & Mortgage Impact on Loan Acceptance")
    c1, c2 = st.columns(2)
    with c1:
        cd_rate = df.groupby("CD Account")["Personal Loan"].agg(["mean","count"]).reset_index()
        cd_rate["mean"] = (cd_rate["mean"] * 100).round(1)
        cd_rate["label"] = cd_rate["CD Account"].map({0: "No CD Account", 1: "Has CD Account"})

        fig = go.Figure(go.Bar(
            x=cd_rate["label"], y=cd_rate["mean"],
            marker_color=[C_SLATE, C_GREEN],
            text=[f"{r['mean']:.1f}%<br>n={r['count']:,}" for _, r in cd_rate.iterrows()],
            textposition="outside"
        ))
        fig.update_layout(title="Loan Acceptance Rate — CD Account Holders vs Non-Holders",
                          yaxis_title="Acceptance Rate (%)", height=300,
                          plot_bgcolor="white", yaxis=dict(range=[0, 60], gridcolor="#f1f5f9"),
                          margin=dict(t=50, b=30))
        st.plotly_chart(fig, use_container_width=True)
        caption("Having a CD account is the single most powerful binary predictor. "
                "CD account holders accept loans at 46.4% — more than 6× the rate of non-holders (7.2%). "
                "This customer segment should be the top priority for any campaign.")

    with c2:
        mort_bins2 = [0, 1, 100, 200, 300, 400, 700]
        mort_labs2 = ["$0", "$1–100k", "$101–200k", "$201–300k", "$301–400k", "$400k+"]
        df["mort_bin2"] = pd.cut(df["Mortgage"], bins=mort_bins2, labels=mort_labs2)
        mort_rate = df.groupby("mort_bin2", observed=True)["Personal Loan"].agg(["mean","count"]).reset_index()
        mort_rate["mean"] = (mort_rate["mean"] * 100).round(1)

        fig = go.Figure(go.Bar(
            x=mort_labs2, y=mort_rate["mean"].values,
            marker_color=PALETTE[:len(mort_labs2)],
            text=[f"{v:.1f}%<br>n={c:,}" for v, c in zip(mort_rate["mean"], mort_rate["count"])],
            textposition="outside"
        ))
        fig.update_layout(title="Loan Acceptance Rate by Mortgage Value",
                          yaxis_title="Acceptance Rate (%)", height=300,
                          plot_bgcolor="white", yaxis=dict(range=[0, 60], gridcolor="#f1f5f9"),
                          margin=dict(t=50, b=30))
        st.plotly_chart(fig, use_container_width=True)
        caption("As mortgage value increases, loan acceptance rises sharply — from 4.6% (low mortgage) "
                "to 49.3% ($400k+). High-mortgage customers likely have substantial assets and confidence in repayment. "
                "This makes large mortgage holders a high-value target segment.")

    # ── Correlation heatmap
    section("5 · Full Feature Correlation Heatmap")
    corr_matrix = df[["Age","Income","Family","CCAvg","Education","Mortgage",
                       "Securities Account","CD Account","Online","CreditCard","Personal Loan"]].corr()
    fig, ax = plt.subplots(figsize=(10, 7))
    mask = np.zeros_like(corr_matrix, dtype=bool)
    mask[np.triu_indices_from(mask)] = True
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, linewidths=0.5, ax=ax, annot_kws={"size": 9},
                cbar_kws={"shrink": 0.8})
    ax.set_title("Feature-to-Feature Correlation Matrix", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    st.pyplot(fig)
    caption("Strong positive correlations: Income↔CCAvg (0.65), Income↔Mortgage (0.20), Income↔CD Account (0.22). "
            "Near-perfect: Age↔Experience (dropped). Negative/near-zero correlations confirm Online & CreditCard add minimal signal. "
            "Use this to inform feature selection and avoid multicollinearity in linear models.")

# ══════════════════════════════════════════════
# PAGE 4 — PREDICTIVE MODELS
# ══════════════════════════════════════════════
elif page == "🤖 Predictive Models":
    st.title("🤖 Predictive Models")
    st.markdown("Three classification algorithms trained on 70% of the data, evaluated on the remaining 30%.")

    model_colors = {
        "Decision Tree": C_TEAL,
        "Random Forest": C_BLUE,
        "Gradient Boosted Tree": C_AMBER
    }

    # ── Performance Table
    section("1 · Model Performance Summary")
    rows = []
    for name, r in results.items():
        rows.append({
            "Model": name,
            "Train Accuracy": f"{r['train_acc']*100:.2f}%",
            "Test Accuracy":  f"{r['test_acc']*100:.2f}%",
            "Precision":      f"{r['precision']*100:.2f}%",
            "Recall":         f"{r['recall']*100:.2f}%",
            "F1-Score":       f"{r['f1']*100:.2f}%",
            "AUC-ROC":        f"{r['roc_auc']:.4f}",
        })
    perf_df = pd.DataFrame(rows)
    st.dataframe(perf_df.set_index("Model"), use_container_width=True)
    insight("AUC-ROC is the most reliable metric for imbalanced datasets. "
            "Gradient Boosted Tree typically achieves the highest AUC, making it the recommended production model. "
            "A gap between Train and Test accuracy indicates overfitting — watch for this in the Decision Tree.")

    # ── Grouped bar of metrics
    section("2 · Side-by-Side Metric Comparison")
    metric_names = ["Test Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]
    metric_keys  = ["test_acc", "precision", "recall", "f1", "roc_auc"]

    fig = go.Figure()
    for name, r in results.items():
        vals = [r[k] * 100 for k in metric_keys]
        fig.add_trace(go.Bar(name=name, x=metric_names, y=vals,
                             marker_color=model_colors[name],
                             text=[f"{v:.1f}%" for v in vals],
                             textposition="outside"))
    fig.update_layout(
        barmode="group",
        title="All Models — Metric Comparison",
        yaxis_title="Score (%)",
        yaxis=dict(range=[0, 120], gridcolor="#f1f5f9"),
        height=380, plot_bgcolor="white",
        legend=dict(orientation="h", y=1.12),
        margin=dict(t=60, b=30)
    )
    st.plotly_chart(fig, use_container_width=True)
    caption("Precision measures how many predicted loan acceptors actually accepted. "
            "Recall measures how many real acceptors we correctly identified. "
            "F1-Score balances both — critical for imbalanced classes. "
            "Gradient Boosted Tree leads on F1 and AUC-ROC, making it the best overall model.")

    # ── Single ROC Curve
    section("3 · Combined ROC Curve — All Three Models")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")
    ax.plot([0,1], [0,1], linestyle="--", color="#94a3b8", lw=1.5, label="Random Classifier (AUC = 0.50)")
    line_styles = ["-", "--", "-."]
    for (name, r), ls in zip(results.items(), line_styles):
        ax.plot(r["fpr"], r["tpr"], lw=2.5, linestyle=ls,
                color=model_colors[name],
                label=f"{name}  (AUC = {r['roc_auc']:.4f})")
    ax.fill_between(results["Gradient Boosted Tree"]["fpr"],
                    results["Gradient Boosted Tree"]["tpr"],
                    alpha=0.07, color=C_AMBER)
    ax.set_xlabel("False Positive Rate (1 – Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11)
    ax.set_title("Receiver Operating Characteristic (ROC) Curve — All Models", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.25, color="#e2e8f0")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    for spine in ax.spines.values():
        spine.set_edgecolor("#e2e8f0")
    plt.tight_layout()
    st.pyplot(fig)
    caption("The ROC curve plots True Positive Rate vs False Positive Rate at every decision threshold. "
            "A model hugging the top-left corner is best. AUC > 0.90 indicates excellent discrimination. "
            "The shaded region under the Gradient Boosted Tree curve highlights its superior performance. "
            "The dashed diagonal line represents a model with no discriminative ability (AUC = 0.50).")

    # ── Confusion Matrices
    section("4 · Confusion Matrices — Predicted vs Actual")
    st.markdown("Each cell shows **count** and **(percentage of total test set)**.")
    cols = st.columns(3)
    total_test = len(y_test)
    for col, (name, r) in zip(cols, results.items()):
        with col:
            cm = r["cm"]
            labels_cm = ["No Loan (0)", "Accepted (1)"]
            annots = np.array([
                [f"{cm[0,0]}\n({cm[0,0]/total_test*100:.1f}%)", f"{cm[0,1]}\n({cm[0,1]/total_test*100:.1f}%)"],
                [f"{cm[1,0]}\n({cm[1,0]/total_test*100:.1f}%)", f"{cm[1,1]}\n({cm[1,1]/total_test*100:.1f}%)"]
            ])
            fig, ax = plt.subplots(figsize=(4, 3.5))
            sns.heatmap(cm, annot=annots, fmt="", cmap="Blues",
                        xticklabels=labels_cm, yticklabels=labels_cm,
                        linewidths=1, linecolor="white", ax=ax,
                        cbar=False, annot_kws={"size": 11, "weight": "bold"})
            ax.set_title(f"{name}", fontsize=11, fontweight="bold", pad=8)
            ax.set_xlabel("Predicted Label", fontsize=9)
            ax.set_ylabel("Actual Label", fontsize=9)
            ax.tick_params(axis="both", labelsize=8)
            plt.tight_layout()
            st.pyplot(fig)

    st.markdown("")
    c1, c2, c3 = st.columns(3)
    for col, (name, r) in zip([c1,c2,c3], results.items()):
        with col:
            cm = r["cm"]
            tn, fp, fn, tp = cm.ravel()
            st.markdown(f"""
            **{name} breakdown:**
            - ✅ True Neg (correct "No"): {pct(tn, total_test)}
            - ✅ True Pos (correct "Yes"): {pct(tp, total_test)}
            - ❌ False Pos (wrong "Yes"): {pct(fp, total_test)}
            - ❌ False Neg (missed "Yes"): {pct(fn, total_test)}
            """)

    # ── Feature Importance
    section("5 · Feature Importance — What Drives Predictions?")
    c1, c2 = st.columns(2)
    for i, (mname, clf) in enumerate([
        ("Random Forest", trained_models["Random Forest"]),
        ("Gradient Boosted Tree", trained_models["Gradient Boosted Tree"])
    ]):
        col = c1 if i == 0 else c2
        with col:
            fi = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=True)
            fig = go.Figure(go.Bar(
                x=fi.values, y=fi.index, orientation="h",
                marker=dict(
                    color=fi.values,
                    colorscale=[[0, "#bfdbfe"], [1, C_BLUE]] if i == 0 else [[0, "#fde68a"], [1, C_AMBER]],
                ),
                text=[f"{v*100:.1f}%" for v in fi.values],
                textposition="outside"
            ))
            fig.update_layout(
                title=f"Feature Importance — {mname}",
                xaxis_title="Importance Score",
                height=340, plot_bgcolor="white",
                xaxis=dict(range=[0, fi.max() * 1.3], gridcolor="#f1f5f9"),
                margin=dict(t=50, b=30, l=150)
            )
            st.plotly_chart(fig, use_container_width=True)
    caption("Income and CCAvg consistently rank as the top two features across both ensemble models. "
            "CD Account ownership, Family size, and Education follow. "
            "Online banking and CreditCard (bank-issued) have low importance — "
            "confirming they should receive less weight in campaign targeting.")

# ══════════════════════════════════════════════
# PAGE 5 — PRESCRIPTIVE ANALYTICS
# ══════════════════════════════════════════════
elif page == "🎯 Prescriptive Analytics":
    st.title("🎯 Prescriptive Analytics")
    st.markdown("Actionable recommendations to maximise loan acceptance rate while operating on a **50% reduced marketing budget**.")

    # ── Segment analysis
    section("1 · High-Value Customer Segments — Ranked by Acceptance Rate")

    X_pred, y_pred_series = preprocess(df)
    best_model = trained_models["Gradient Boosted Tree"]
    df["pred_prob"] = best_model.predict_proba(X_pred)[:, 1]
    df["predicted"] = best_model.predict(X_pred)

    # Define segments
    seg_rules = {
        "🥇 Premium — High Income + CD": df[(df["Income"] >= 100) & (df["CD Account"] == 1)],
        "🥈 High Income Earners ($100k+)": df[(df["Income"] >= 100) & (df["CD Account"] == 0)],
        "🥉 High CC Spend + Graduate": df[(df["CCAvg"] >= 3) & (df["Education"] >= 2)],
        "🔵 Large Family (3–4) + Income>80k": df[(df["Family"] >= 3) & (df["Income"] >= 80)],
        "⚪ Low Income (< $50k)": df[df["Income"] < 50],
    }

    seg_data = []
    for label, seg in seg_rules.items():
        size = len(seg)
        rate = seg["Personal Loan"].mean() * 100
        pred_rate = seg["pred_prob"].mean() * 100
        seg_data.append({
            "Segment": label,
            "Customers": f"{size:,}",
            "Actual Accept Rate": f"{rate:.1f}%",
            "Predicted Prob (ML)": f"{pred_rate:.1f}%",
            "Marketing Priority": "🔴 Top" if rate > 30 else ("🟡 High" if rate > 12 else ("🟢 Medium" if rate > 5 else "⚪ Low"))
        })
    seg_df = pd.DataFrame(seg_data)
    st.dataframe(seg_df, use_container_width=True, hide_index=True)

    insight("Focus 70% of your campaign budget on the top 2 segments — they together represent ~15% of customers "
            "but contribute over 50% of expected conversions. This directly addresses the halved budget constraint.")

    # ── Campaign ROI simulation
    section("2 · Campaign ROI Simulation — Targeted vs Broad Marketing")

    cost_per_contact = st.slider("Cost per customer contact (₹ or $)", 10, 500, 100, step=10)
    budget_total = st.slider("Total campaign budget ($)", 10000, 500000, 100000, step=5000)

    n_contactable = int(budget_total / cost_per_contact)

    # Broad campaign
    broad_acceptors  = int(n_contactable * 0.096)
    broad_cost_per_conv = budget_total / max(broad_acceptors, 1)

    # Targeted — use top predicted probability customers
    top_customers = df.nlargest(n_contactable, "pred_prob")
    targeted_acceptors = int(top_customers["Personal Loan"].sum())
    targeted_acc_rate  = targeted_acceptors / max(n_contactable, 1) * 100
    targeted_cost_per  = budget_total / max(targeted_acceptors, 1)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value">{n_contactable:,}</div>
            <div class="metric-label">Customers reachable</div>
            <div class="metric-sub">within budget</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color:{C_SLATE}">{broad_acceptors:,}</div>
            <div class="metric-label">Broad campaign conversions</div>
            <div class="metric-sub">~9.6% rate · ${broad_cost_per_conv:,.0f} per conversion</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color:{C_GREEN}">{targeted_acceptors:,}</div>
            <div class="metric-label">Targeted campaign conversions</div>
            <div class="metric-sub">{targeted_acc_rate:.1f}% rate · ${targeted_cost_per:,.0f} per conversion</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        uplift = targeted_acceptors - broad_acceptors
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color:{C_AMBER}">+{uplift:,}</div>
            <div class="metric-label">Additional conversions</div>
            <div class="metric-sub">from ML targeting vs broad</div>
        </div>""", unsafe_allow_html=True)

    # Bar comparison
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Broad Campaign", x=["Conversions", "Cost per Conversion ($)"],
                         y=[broad_acceptors, broad_cost_per_conv], marker_color=C_SLATE,
                         text=[f"{broad_acceptors}", f"${broad_cost_per_conv:,.0f}"], textposition="outside"))
    fig.add_trace(go.Bar(name="ML-Targeted Campaign", x=["Conversions", "Cost per Conversion ($)"],
                         y=[targeted_acceptors, targeted_cost_per], marker_color=C_GREEN,
                         text=[f"{targeted_acceptors}", f"${targeted_cost_per:,.0f}"], textposition="outside"))
    fig.update_layout(barmode="group", title="Broad vs ML-Targeted Campaign Comparison",
                      height=320, plot_bgcolor="white",
                      yaxis=dict(gridcolor="#f1f5f9"), margin=dict(t=50, b=30),
                      legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)
    caption("ML-targeted campaigns dramatically reduce cost-per-conversion by focusing spend on the customers "
            "most likely to accept. Adjust the sliders above to model different budget scenarios.")

    # ── Probability distribution of predicted scores
    section("3 · Predicted Loan Acceptance Probability — Score Distribution")
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=df[df["Personal Loan"]==0]["pred_prob"] * 100,
        name="Actual Non-Acceptors", nbinsx=40,
        marker_color=C_BLUE, opacity=0.65
    ))
    fig.add_trace(go.Histogram(
        x=df[df["Personal Loan"]==1]["pred_prob"] * 100,
        name="Actual Acceptors", nbinsx=40,
        marker_color=C_AMBER, opacity=0.75
    ))
    fig.add_vline(x=50, line_dash="dash", line_color=C_RED, annotation_text="50% threshold",
                  annotation_position="top right")
    fig.update_layout(
        barmode="overlay", title="Model Predicted Probability Distribution by Actual Loan Status",
        xaxis_title="Predicted Probability of Loan Acceptance (%)",
        yaxis_title="Number of Customers",
        height=340, plot_bgcolor="white",
        legend=dict(orientation="h", y=1.1),
        xaxis=dict(gridcolor="#f1f5f9"), yaxis=dict(gridcolor="#f1f5f9"),
        margin=dict(t=60, b=30)
    )
    st.plotly_chart(fig, use_container_width=True)
    caption("The two distributions show strong separation — actual acceptors (amber) are clustered at high "
            "predicted probabilities (>60%), while non-acceptors (blue) cluster below 20%. "
            "This separation confirms the model discriminates effectively and can be used for confident targeting.")

    # ── Targeting recommendations
    section("4 · Hyper-Personalisation Playbook — Marketing Recommendations")

    st.markdown("""
    Based on the data analysis and ML model insights, here is your evidence-based campaign playbook:
    """)

    recs = [
        ("🎯 Target Tier 1: CD Account Holders", C_GREEN,
         "302 customers hold CD accounts. Their loan acceptance rate is 46.4% — 6x the average. "
         "Contact all 302 immediately with tailored personal loan offers. "
         "**Suggested message:** 'As a valued savings customer, you qualify for preferential personal loan rates.'"),
        ("💰 Target Tier 2: Income > $100k (no CD)", C_BLUE,
         "High-income non-CD customers show 20–50% acceptance rates. Offer premium loan packages "
         "with higher limits and competitive rates. "
         "**Suggested message:** 'Exclusive high-value personal loans for premium account holders.'"),
        ("📚 Education-Linked Offers", C_INDIGO,
         "Graduate and Advanced degree holders accept at 3x the undergrad rate. "
         "Personalise messaging around career development loans, home improvement, or investment purposes. "
         "Avoid generic messaging — educated customers respond to specific value propositions."),
        ("👨‍👩‍👧 Family Size Targeting (3–4 members)", C_AMBER,
         "Families of 3–4 members accept at 11–13%. Target with family-focused loan messaging: "
         "home renovation, education for children, family vacation or emergency fund loans."),
        ("💳 High CC Spenders (> $3k/month)", C_TEAL,
         "CC spend > $3k/month is a strong proxy for financial confidence and credit appetite. "
         "These customers are already comfortable with credit — a loan offer is a natural next step."),
        ("🚫 Avoid Low-Income Segment (< $50k)", C_RED,
         "Zero acceptance rate below $50k income. Save your budget — every dollar spent here is wasted. "
         "Reallocate to higher-probability segments and use the savings to increase contact frequency on Tier 1."),
    ]

    for title, color, body in recs:
        st.markdown(f"""
        <div style="background:white; border-left:5px solid {color}; border-radius:0 10px 10px 0;
                    padding:14px 18px; margin:10px 0; box-shadow:0 1px 4px rgba(0,0,0,0.06);">
            <div style="font-weight:600; font-size:0.95rem; color:#1a2340; margin-bottom:6px;">{title}</div>
            <div style="font-size:0.85rem; color:#374151; line-height:1.6;">{body}</div>
        </div>""", unsafe_allow_html=True)

    warn("Regulatory reminder: Ensure all targeting is compliant with fair lending laws and does not "
         "discriminate based on protected characteristics. Income, education, and product ownership are lawful targeting criteria.")

# ══════════════════════════════════════════════
# PAGE 6 — PREDICT NEW DATA
# ══════════════════════════════════════════════
elif page == "📂 Predict New Data":
    st.title("📂 Predict New Customer Data")
    st.markdown("""
    Upload a CSV file of new customers (same format as the training data, without the `Personal Loan` column)
    and the best-performing model will predict their likelihood of accepting a personal loan.
    """)

    st.markdown("### Required CSV Columns")
    st.markdown("`ID`, `Age`, `Experience`, `Income`, `ZIP Code`, `Family`, `CCAvg`, `Education`, `Mortgage`, `Securities Account`, `CD Account`, `Online`, `CreditCard`")

    # Download sample
    st.markdown("---")
    st.markdown("### 📥 Download Sample Test File")

    @st.cache_data
    def make_sample():
        np.random.seed(2024)
        n = 100
        sample = pd.DataFrame({
            "ID": range(5001, 5001+n),
            "Age": np.random.randint(23, 67, n),
            "Experience": np.random.randint(0, 40, n),
            "Income": np.random.randint(10, 225, n),
            "ZIP Code": np.random.choice(df["ZIP Code"].values, n),
            "Family": np.random.randint(1, 5, n),
            "CCAvg": np.round(np.random.uniform(0, 10, n), 1),
            "Education": np.random.choice([1, 2, 3], n),
            "Mortgage": np.random.choice(
                [0]*60 + list(np.random.randint(10, 636, 40)), n),
            "Securities Account": np.random.choice([0, 1], n, p=[0.9, 0.1]),
            "CD Account": np.random.choice([0, 1], n, p=[0.94, 0.06]),
            "Online": np.random.choice([0, 1], n, p=[0.4, 0.6]),
            "CreditCard": np.random.choice([0, 1], n, p=[0.7, 0.3]),
        })
        return sample

    sample_df = make_sample()
    csv_sample = sample_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Sample Test CSV (100 customers)",
        data=csv_sample,
        file_name="sample_test_customers.csv",
        mime="text/csv"
    )

    st.markdown("---")
    st.markdown("### 📤 Upload Your Customer Data")
    uploaded = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded:
        try:
            new_df = pd.read_csv(uploaded)
            new_df.columns = [c.strip() for c in new_df.columns]
            st.success(f"✅ Loaded {len(new_df):,} customer records.")

            # Preprocess — clip experience, drop same cols
            new_df["Experience"] = new_df["Experience"].clip(lower=0)

            drop_cols = ["ID", "ZIP Code", "Experience", "Personal Loan"]
            existing_drop = [c for c in drop_cols if c in new_df.columns]
            id_col = new_df["ID"].copy() if "ID" in new_df.columns else pd.Series(range(len(new_df)), name="ID")

            X_new = new_df.drop(columns=existing_drop, errors="ignore")

            # Align columns
            expected_cols = X.columns.tolist()
            for col in expected_cols:
                if col not in X_new.columns:
                    X_new[col] = 0
            X_new = X_new[expected_cols]

            best_clf = trained_models["Gradient Boosted Tree"]
            preds   = best_clf.predict(X_new)
            probs   = best_clf.predict_proba(X_new)[:, 1]

            result_df = new_df.copy()
            result_df["Predicted_Personal_Loan"] = preds
            result_df["Acceptance_Probability_%"] = (probs * 100).round(2)
            result_df["Recommendation"] = np.where(probs >= 0.5, "✅ Target — High Likelihood",
                                          np.where(probs >= 0.25, "🟡 Consider — Moderate Likelihood",
                                                   "⚫ Skip — Low Likelihood"))

            st.markdown("### Prediction Results")

            c1, c2, c3 = st.columns(3)
            with c1: st.metric("Total Customers", f"{len(result_df):,}")
            with c2: st.metric("Predicted Loan Acceptors", f"{preds.sum():,} ({preds.mean()*100:.1f}%)")
            with c3: st.metric("Average Acceptance Probability", f"{probs.mean()*100:.1f}%")

            # Distribution chart
            fig = px.histogram(result_df, x="Acceptance_Probability_%", nbins=30,
                               color_discrete_sequence=[C_BLUE],
                               title="Distribution of Predicted Acceptance Probabilities",
                               labels={"Acceptance_Probability_%": "Predicted Probability (%)"})
            fig.update_layout(height=280, plot_bgcolor="white", margin=dict(t=50,b=30))
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("### Full Results Table")
            display_cols = ["ID"] if "ID" in result_df.columns else []
            display_cols += ["Age","Income","Education","CCAvg","CD Account",
                             "Predicted_Personal_Loan","Acceptance_Probability_%","Recommendation"]
            display_cols = [c for c in display_cols if c in result_df.columns]
            st.dataframe(result_df[display_cols].sort_values("Acceptance_Probability_%", ascending=False),
                         use_container_width=True, height=400)

            # Download
            csv_out = result_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Full Predictions CSV",
                data=csv_out,
                file_name="loan_predictions_results.csv",
                mime="text/csv"
            )

        except Exception as e:
            st.error(f"Error processing file: {str(e)}")
            st.info("Make sure your CSV has the required columns listed above.")
