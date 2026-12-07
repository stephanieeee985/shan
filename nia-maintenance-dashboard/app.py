"""NIA Libertad del Sur - Equipment Maintenance & Utilization Decision Support Dashboard."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from data_utils import REQUIRED_COLUMNS, clean_data, generate_sample_data

try:
    from mlxtend.frequent_patterns import apriori, association_rules
    HAS_MLXTEND = True
except ImportError:
    HAS_MLXTEND = False

st.set_page_config(page_title="NIA Equipment Maintenance Dashboard", layout="wide")
st.title("Equipment Maintenance Patterns and Utilization")
st.caption("National Irrigation Administration (NIA), Libertad del Sur | Data Mining Decision Support Dashboard")

@st.cache_data
def load_sample():
    return generate_sample_data()


# ---------------- Sidebar: data + filters ----------------
st.sidebar.header("Data")
source = st.sidebar.radio("Data source", ["Sample (synthetic demo)", "Upload CSV"])
if source == "Upload CSV":
    up = st.sidebar.file_uploader("CSV with the required columns", type="csv")
    st.sidebar.caption("Required: " + ", ".join(REQUIRED_COLUMNS))
    if up is None:
        st.info("Upload a CSV or switch to the sample data.")
        st.stop()
    raw = pd.read_csv(up)
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        st.error(f"Missing columns: {missing}")
        st.stop()
else:
    raw = load_sample()
    st.sidebar.warning("Showing SYNTHETIC data for demonstration only.")

df = clean_data(raw[REQUIRED_COLUMNS])

st.sidebar.header("Filters")
dmin, dmax = df["date"].min().date(), df["date"].max().date()
dr = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
types = st.sidebar.multiselect("Equipment type", sorted(df.equipment_type.unique()), default=sorted(df.equipment_type.unique()))
sites = st.sidebar.multiselect("Site", sorted(df.site.unique()), default=sorted(df.site.unique()))
if len(dr) == 2:
    df = df[(df.date.dt.date >= dr[0]) & (df.date.dt.date <= dr[1])]
df = df[df.equipment_type.isin(types) & df.site.isin(sites)]
if len(df) < 30:
    st.warning("Too few records after filtering (need at least 30). Widen the filters.")
    st.stop()
df = df.assign(major_repair=(df.downtime_days >= 7).astype(int))

# ---------------- Mining functions ----------------
@st.cache_data
def equipment_clusters(d, k):
    months = max(1, d.date.dt.to_period("M").nunique())
    g = d.groupby(["equipment_id", "equipment_type"]).agg(
        events=("date", "count"), total_hours=("operating_hours", "sum"),
        total_downtime=("downtime_days", "sum"), total_cost=("cost_php", "sum"),
        age=("age_years", "max")).reset_index()
    g["avg_monthly_hours"] = g.total_hours / months
    feats = ["avg_monthly_hours", "events", "total_downtime", "total_cost"]
    X = StandardScaler().fit_transform(g[feats])
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    g["cluster"] = km.labels_
    order = g.groupby("cluster").avg_monthly_hours.mean().sort_values().index.tolist()
    names = ["Under-used", "Moderate", "High-use"] if k == 3 else [f"Cluster {i + 1}" for i in range(k)]
    g["utilization_profile"] = g.cluster.map({c: names[i] for i, c in enumerate(order)})
    return g, silhouette_score(X, km.labels_)


@st.cache_data
def breakdown_model(d):
    feats = ["equipment_type", "component", "site", "age_years", "operating_hours", "fuel_liters", "days_since_last_service"]
    X = pd.get_dummies(d[feats], columns=["equipment_type", "component", "site"])
    y = d.major_repair
    strat = y if y.value_counts().min() >= 2 else None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=strat)
    res, models = [], {}
    for name, m in [("Random Forest", RandomForestClassifier(200, random_state=42, class_weight="balanced")),
                    ("Logistic Regression", LogisticRegression(max_iter=2000, class_weight="balanced"))]:
        sc = StandardScaler().fit(Xtr) if name == "Logistic Regression" else None
        a, b = (sc.transform(Xtr), sc.transform(Xte)) if sc else (Xtr, Xte)
        m.fit(a, ytr)
        p = m.predict(b)
        res.append({"Model": name, "Accuracy": accuracy_score(yte, p), "Precision": precision_score(yte, p, zero_division=0),
                    "Recall": recall_score(yte, p, zero_division=0), "F1": f1_score(yte, p, zero_division=0)})
        models[name] = (m, sc, confusion_matrix(yte, p))
    rf = models["Random Forest"][0]
    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)
    prob = rf.predict_proba(X)[:, 1]
    return pd.DataFrame(res), models["Random Forest"][2], imp, prob


@st.cache_data
def rules_table(d, min_support, min_conf):
    items = pd.concat([
        pd.get_dummies("type=" + d.equipment_type.astype(str)),
        pd.get_dummies("component=" + d.component.astype(str)),
        pd.get_dummies("maint=" + d.maintenance_type.astype(str)),
        pd.get_dummies("age=" + pd.cut(d.age_years, [0, 5, 10, 100], labels=["0-5y", "6-10y", ">10y"]).astype(str)),
        pd.get_dummies("use=" + pd.qcut(d.operating_hours, 3, labels=["low", "mid", "high"], duplicates="drop").astype(str)),
    ], axis=1).astype(bool)
    fi = apriori(items, min_support=min_support, use_colnames=True)
    if fi.empty:
        return pd.DataFrame()
    r = association_rules(fi, metric="confidence", min_threshold=min_conf)
    r = r[r.lift > 1].copy()
    r["antecedents"] = r.antecedents.apply(lambda s: ", ".join(sorted(s)))
    r["consequents"] = r.consequents.apply(lambda s: ", ".join(sorted(s)))
    return r[["antecedents", "consequents", "support", "confidence", "lift"]].sort_values("lift", ascending=False).round(3)


# ---------------- Tabs (6 required modules) ----------------
tabs = st.tabs(["1 Data Exploration", "2 Data Mining Analysis", "3 Interactive Visualization",
                "4 Interpretation & Insights", "5 Decision Support", "6 Reporting"])

# Shared results
k = st.sidebar.slider("Utilization clusters (k)", 2, 5, 3)
eq, sil = equipment_clusters(df, k)
metrics, cm, imp, prob = breakdown_model(df)
df = df.assign(risk_prob=prob)
eq = eq.merge(df.groupby("equipment_id").risk_prob.mean().rename("risk_score").reset_index(), on="equipment_id")
q50, q80 = eq.risk_score.quantile([0.5, 0.8])
eq["risk_level"] = np.where(eq.risk_score >= q80, "High", np.where(eq.risk_score >= q50, "Medium", "Low"))


def action(r):
    if r.risk_level == "High" and r.utilization_profile in ("High-use", "Cluster 1"):
        return "Inspect now; rotate load to under-used units"
    if r.risk_level == "High":
        return "Schedule preventive inspection within 2 weeks"
    if r.risk_level == "Low" and r.utilization_profile == "Under-used":
        return "Reassign to active projects"
    if r.risk_level == "Medium":
        return "Shorten service interval; monitor"
    return "Continue routine preventive maintenance"


eq["recommended_action"] = eq.apply(action, axis=1)

with tabs[0]:
    st.subheader("Dataset overview")
    c = st.columns(5)
    c[0].metric("Records", f"{len(df):,}")
    c[1].metric("Equipment units", df.equipment_id.nunique())
    c[2].metric("Avg downtime (days)", f"{df.downtime_days.mean():.1f}")
    c[3].metric("Total repair cost (PHP)", f"{df.cost_php.sum():,.0f}")
    c[4].metric("High-risk units", int((eq.risk_level == "High").sum()))
    st.dataframe(df.head(50), use_container_width=True)
    st.write("**Summary statistics**")
    st.dataframe(df.describe().T, use_container_width=True)
    st.write("**Missing values (raw data)**")
    st.dataframe(raw.isna().sum().rename("missing").to_frame().T)
    col = st.selectbox("Distribution of", ["operating_hours", "downtime_days", "cost_php", "age_years"])
    st.plotly_chart(px.histogram(df, x=col, nbins=30), use_container_width=True)

with tabs[1]:
    st.subheader("A. Association rules (maintenance patterns)")
    if HAS_MLXTEND:
        a, b = st.columns(2)
        ms = a.slider("Min support", 0.02, 0.5, 0.08, 0.01)
        mc = b.slider("Min confidence", 0.3, 0.95, 0.6, 0.05)
        rules = rules_table(df, ms, mc)
        st.dataframe(rules, use_container_width=True) if len(rules) else st.info("No rules found. Lower the thresholds.")
    else:
        rules = pd.DataFrame()
        st.error("Install mlxtend: pip install mlxtend")
    st.subheader("B. K-means clustering (utilization profiles)")
    st.write(f"Silhouette score: **{sil:.3f}** (closer to 1 = better separated)")
    st.dataframe(eq[["equipment_id", "equipment_type", "utilization_profile", "avg_monthly_hours", "events", "total_downtime", "total_cost"]].round(1), use_container_width=True)
    st.subheader("C. Breakdown risk classification")
    st.caption("Target: major repair = downtime of 7 days or more. 80/20 train-test split.")
    st.dataframe(metrics.round(3), use_container_width=True)
    st.write("Random Forest confusion matrix (rows = actual, columns = predicted)")
    st.dataframe(pd.DataFrame(cm, index=["Actual: normal", "Actual: major"], columns=["Pred: normal", "Pred: major"]))
    st.plotly_chart(px.bar(imp[::-1], orientation="h", labels={"value": "Importance", "index": "Feature"}, title="Top factors associated with major repairs"), use_container_width=True)

with tabs[2]:
    st.subheader("Explore and compare")
    m = df.assign(month=df.date.dt.to_period("M").dt.to_timestamp()).groupby("month").agg(events=("date", "count"), downtime=("downtime_days", "sum")).reset_index()
    a, b = st.columns(2)
    a.plotly_chart(px.line(m, x="month", y="events", title="Maintenance events per month"), use_container_width=True)
    b.plotly_chart(px.bar(df.groupby(["equipment_type", "component"]).size().reset_index(name="count"), x="equipment_type", y="count", color="component", title="Repair components by equipment type"), use_container_width=True)
    a, b = st.columns(2)
    a.plotly_chart(px.scatter(eq, x="avg_monthly_hours", y="total_downtime", color="utilization_profile", size="total_cost", hover_name="equipment_id", title="Utilization clusters"), use_container_width=True)
    b.plotly_chart(px.pie(eq, names="risk_level", title="Risk level distribution", hole=0.4), use_container_width=True)
    st.write("**Drill-down: single equipment**")
    sel = st.selectbox("Equipment", sorted(eq.equipment_id))
    one = df[df.equipment_id == sel].sort_values("date")
    st.dataframe(one.drop(columns=["risk_prob"]), use_container_width=True)
    st.plotly_chart(px.bar(one, x="date", y="downtime_days", color="maintenance_type", title=f"{sel} downtime history"), use_container_width=True)

with tabs[3]:
    st.subheader("What the analysis shows")
    top_comp = df.groupby("component").downtime_days.sum().idxmax()
    top_type = df.groupby("equipment_type").cost_php.sum().idxmax()
    emerg = (df.maintenance_type == "Emergency").mean() * 100
    prof = eq.groupby("utilization_profile").agg(units=("equipment_id", "count"), avg_hours=("avg_monthly_hours", "mean"), avg_risk=("risk_score", "mean")).round(2)
    st.markdown(f"""
- **{top_comp}** repairs account for the most downtime days in the selected data.
- **{top_type}** units have the highest total repair cost.
- **{emerg:.1f}%** of maintenance events are emergency repairs, which suggests how much work is reactive.
- Strongest factors linked to major repairs: **{", ".join(imp.index[:3])}**.
""")
    st.write("**Cluster profiles**")
    st.dataframe(prof, use_container_width=True)
    st.caption("These are patterns in historical records. They show association, not proof of cause.")

with tabs[4]:
    st.subheader("Priority equipment and recommended actions")
    pr = eq.sort_values("risk_score", ascending=False)[["equipment_id", "equipment_type", "utilization_profile", "risk_score", "risk_level", "recommended_action"]]
    pr["risk_score"] = pr.risk_score.round(3)
    st.dataframe(pr, use_container_width=True)
    st.caption("Risk level is a relative ranking: top 20% = High, next 30% = Medium. Final decisions rest with NIA management.")

with tabs[5]:
    st.subheader("Downloadable reports")
    st.download_button("Priority equipment list (CSV)", pr.to_csv(index=False), "priority_equipment.csv", "text/csv")
    if HAS_MLXTEND and len(rules):
        st.download_button("Association rules (CSV)", rules.to_csv(index=False), "association_rules.csv", "text/csv")
    summary = f"""# NIA Equipment Maintenance Summary
Records: {len(df)} | Units: {df.equipment_id.nunique()} | High-risk units: {(eq.risk_level == 'High').sum()}
Top downtime component: {top_comp}
Highest-cost equipment type: {top_type}
Silhouette (k={k}): {sil:.3f}
Best model F1: {metrics.F1.max():.3f}
"""
    st.download_button("Summary report (Markdown)", summary, "summary.md", "text/markdown")
    st.code(summary)
