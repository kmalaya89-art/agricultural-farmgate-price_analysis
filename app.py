import re
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="Agusan del Sur | Farmgate Price Intelligence", page_icon="🌾", layout="wide")

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "farmgate_prices_raw.csv"

@st.cache_data
def load_data():
    # PSA CSV export contains a title row and a blank row before the actual header.
    raw = pd.read_csv(DATA_PATH, sep=";", skiprows=2, dtype=str, encoding="utf-8-sig")
    raw.columns = [str(c).strip().replace('"', '') for c in raw.columns]
    if "Commodity" not in raw.columns or "Geolocation" not in raw.columns:
        raise ValueError("The CSV format does not match the expected PSA farmgate-price export.")
    month_cols = [c for c in raw.columns if re.fullmatch(r"\d{4} [A-Za-z]+", c.strip())]
    if not month_cols:
        raise ValueError("No monthly columns such as '2010 January' were found.")
    wide = raw[["Commodity", "Geolocation"] + month_cols].copy()
    wide["Commodity"] = wide["Commodity"].astype(str).str.strip()
    wide["Geolocation"] = wide["Geolocation"].astype(str).str.replace(".", "", regex=False).str.strip()
    long = wide.melt(id_vars=["Commodity", "Geolocation"], value_vars=month_cols,
                     var_name="Period", value_name="Farmgate Price")
    long["Date"] = pd.to_datetime(long["Period"], format="%Y %B", errors="coerce")
    long["Farmgate Price"] = pd.to_numeric(
        long["Farmgate Price"].astype(str).str.strip().replace({"..": np.nan, "...": np.nan, "": np.nan}),
        errors="coerce"
    )
    long = long.dropna(subset=["Date"]).sort_values(["Commodity", "Date"]).reset_index(drop=True)
    long["Year"] = long["Date"].dt.year
    long["Month"] = long["Date"].dt.month_name()
    long["Year-Month"] = long["Date"].dt.strftime("%Y-%m")
    return raw, long

try:
    raw, data = load_data()
except Exception as e:
    st.error(f"Could not load the dataset: {e}")
    st.stop()

st.title("🌾 Agricultural Commodity Farmgate Price Pattern Analysis")
st.caption("Interactive Market Intelligence Dashboard | Agusan del Sur")
st.info("This system analyzes historical PSA farmgate-price records. Results describe the available historical data; they are not guaranteed future price predictions.")

# Shared sidebar filters
st.sidebar.header("Dashboard Navigation")
module = st.sidebar.radio("Select Module", [
    "1. Data Exploration",
    "2. Data Mining Analysis",
    "3. Interactive Visualization",
    "4. Interpretation and Insights",
    "5. Decision Support",
    "6. Reporting"
])
st.sidebar.divider()
commodities = sorted(data["Commodity"].dropna().unique().tolist())
selected_commodities = st.sidebar.multiselect("Commodities", commodities, default=commodities[:min(5, len(commodities))])
years = sorted(data["Year"].dropna().unique().astype(int).tolist())
if years:
    year_range = st.sidebar.slider("Observation years", min_value=int(min(years)), max_value=int(max(years)),
                                   value=(int(min(years)), int(max(years))))
else:
    year_range = (2010, 2026)

filtered = data[data["Commodity"].isin(selected_commodities)].copy() if selected_commodities else data.iloc[0:0].copy()
filtered = filtered[filtered["Year"].between(*year_range)]
available = filtered.dropna(subset=["Farmgate Price"]).copy()

def money(v):
    return "—" if pd.isna(v) else f"₱{v:,.2f}"

def commodity_summary(frame):
    return (frame.dropna(subset=["Farmgate Price"])
            .groupby("Commodity")["Farmgate Price"]
            .agg(Observations="count", Mean="mean", Median="median", Minimum="min",
                 Maximum="max", StdDev="std")
            .reset_index())

if module.startswith("1."):
    st.header("Module 1 – Data Exploration")
    st.write("Explore the available PSA records, observation coverage, missing values, and descriptive statistics.")
    total_rows = len(data)
    valid = int(data["Farmgate Price"].notna().sum())
    missing = total_rows - valid
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Commodities in file", f"{data['Commodity'].nunique():,}")
    c2.metric("Monthly records", f"{total_rows:,}")
    c3.metric("Available price observations", f"{valid:,}")
    c4.metric("Unavailable observations", f"{missing:,}")
    c1,c2 = st.columns(2)
    c1.metric("First observation month", data["Date"].min().strftime("%B %Y"))
    c2.metric("Latest month represented", data["Date"].max().strftime("%B %Y"))
    st.subheader("Data availability by commodity")
    availability = data.groupby("Commodity").agg(
        Available=("Farmgate Price", "count"),
        Missing=("Farmgate Price", lambda s: s.isna().sum())
    ).reset_index().sort_values("Available", ascending=False)
    st.dataframe(availability, use_container_width=True, hide_index=True)
    st.subheader("Descriptive statistics for selected records")
    if not available.empty:
        stats = commodity_summary(available)
        st.dataframe(stats.round(3), use_container_width=True, hide_index=True)
        st.subheader("Filtered monthly records")
        st.dataframe(available[["Commodity","Geolocation","Date","Farmgate Price"]].sort_values(["Commodity","Date"]),
                     use_container_width=True, hide_index=True)
    else:
        st.warning("No valid price observations match the current filters.")

elif module.startswith("2."):
    st.header("Module 2 – Data Mining Analysis")
    st.write("The module applies descriptive time-series measures, K-Means clustering, and Isolation Forest anomaly detection where sufficient observations are available.")
    if available.empty:
        st.warning("Select commodities and years with available price observations.")
    else:
        st.subheader("Time-series analysis")
        ts = available.groupby(["Commodity","Date"], as_index=False)["Farmgate Price"].mean()
        ts["Monthly Change (%)"] = ts.groupby("Commodity")["Farmgate Price"].pct_change() * 100
        ts["Moving Average (3 months)"] = ts.groupby("Commodity")["Farmgate Price"].transform(lambda s: s.rolling(3, min_periods=1).mean())
        st.dataframe(ts.groupby("Commodity")["Farmgate Price"].agg(["count","mean","median","min","max","std"]).round(3),
                     use_container_width=True)
        st.subheader("K-Means commodity behavior groups")
        features = commodity_summary(available).fillna(0)
        if len(features) >= 3:
            X = features[["Mean","StdDev","Minimum","Maximum"]].replace([np.inf,-np.inf],0).fillna(0)
            Xs = StandardScaler().fit_transform(X)
            k = min(3, len(features))
            labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(Xs)
            features["Cluster"] = labels.astype(str)
            st.caption("Clusters are exploratory groups based on standardized descriptive price statistics.")
            st.dataframe(features.round(3), use_container_width=True, hide_index=True)
            if len(features) > k:
                try:
                    score = silhouette_score(Xs, labels)
                    st.metric("Silhouette Score", f"{score:.3f}")
                except Exception:
                    st.caption("Silhouette score is not available for this cluster configuration.")
            fig = px.scatter(features, x="Mean", y="StdDev", color="Cluster", hover_name="Commodity",
                             size="Observations", title="Commodity clusters by mean price and variability")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("At least three commodities with observations are needed for exploratory clustering.")
        st.subheader("Isolation Forest – unusual monthly observations")
        if len(available) >= 10:
            anomaly_data = available.sort_values(["Commodity","Date"]).copy()
            anomaly_data["Monthly Change (%)"] = anomaly_data.groupby("Commodity")["Farmgate Price"].pct_change() * 100
            anomaly_data["Monthly Change (%)"] = anomaly_data["Monthly Change (%)"].replace([np.inf,-np.inf], np.nan).fillna(0)
            vals = anomaly_data[["Farmgate Price","Monthly Change (%)"]].replace([np.inf,-np.inf],0).fillna(0)
            model = IsolationForest(contamination="auto", random_state=42)
            anomaly_data["Anomaly"] = model.fit_predict(StandardScaler().fit_transform(vals))
            anomaly_data["Anomaly Label"] = np.where(anomaly_data["Anomaly"] == -1, "Unusual", "Typical")
            st.dataframe(anomaly_data[anomaly_data["Anomaly"] == -1][["Commodity","Date","Farmgate Price","Monthly Change (%)","Anomaly Label"]],
                         use_container_width=True, hide_index=True)
            fig = px.scatter(anomaly_data, x="Date", y="Farmgate Price", color="Anomaly Label",
                             hover_name="Commodity", title="Isolation Forest observations")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("At least 10 valid observations are needed for anomaly detection.")

elif module.startswith("3."):
    st.header("Module 3 – Interactive Visualization")
    if available.empty:
        st.warning("No valid observations match the current filters.")
    else:
        st.subheader("Historical farmgate price trends")
        fig = px.line(available, x="Date", y="Farmgate Price", color="Commodity",
                      markers=True, title="Monthly farmgate price trends")
        st.plotly_chart(fig, use_container_width=True)
        st.subheader("Commodity comparison")
        comparison = commodity_summary(available).sort_values("Mean", ascending=False)
        fig = px.bar(comparison, x="Commodity", y="Mean", error_y="StdDev",
                     title="Average farmgate price by commodity", labels={"Mean":"Average price (₱)"})
        st.plotly_chart(fig, use_container_width=True)
        st.subheader("Monthly price variability")
        variability = available.groupby(available["Date"].dt.month)["Farmgate Price"].agg(["mean","std"]).reset_index()
        variability["Month"] = variability["Date"].map(lambda m: pd.Timestamp(2000, int(m), 1).strftime("%B"))
        fig = px.bar(variability, x="Month", y="mean", error_y="std",
                     title="Average price by calendar month", labels={"mean":"Average price (₱)"})
        st.plotly_chart(fig, use_container_width=True)

elif module.startswith("4."):
    st.header("Module 4 – Interpretation and Insights")
    st.write("This module converts calculated historical measures into readable descriptions. Interpretations are based only on the selected records.")
    if available.empty:
        st.warning("No valid observations match the current filters.")
    else:
        summary = commodity_summary(available)
        for _, row in summary.iterrows():
            one = available[available["Commodity"] == row["Commodity"]].sort_values("Date")
            first = one.iloc[0]["Farmgate Price"]
            last = one.iloc[-1]["Farmgate Price"]
            change = ((last-first)/first*100) if first else np.nan
            cv = (row["StdDev"]/row["Mean"]*100) if row["Mean"] else np.nan
            direction = "increased" if last > first else ("decreased" if last < first else "remained unchanged")
            with st.container(border=True):
                st.subheader(row["Commodity"])
                a,b,c = st.columns(3)
                a.metric("Average price", money(row["Mean"]))
                b.metric("Lowest–highest", f"{money(row['Minimum'])} – {money(row['Maximum'])}")
                c.metric("First-to-last change", "—" if pd.isna(change) else f"{change:+.1f}%")
                st.write(f"Across the selected period, the recorded price {direction} from {money(first)} to {money(last)}.")
                if not pd.isna(cv):
                    level = "relatively high" if cv >= 30 else ("moderate" if cv >= 15 else "relatively low")
                    st.write(f"The coefficient of variation is approximately {cv:.1f}%, indicating {level} variability in the selected observations.")
                st.caption("This is a historical description, not a causal explanation or a future price forecast.")

elif module.startswith("5."):
    st.header("Module 5 – Decision Support")
    st.write("Rule-based monitoring suggestions highlight historical variability and unusual movements for further checking.")
    if available.empty:
        st.warning("No valid observations match the current filters.")
    else:
        summary = commodity_summary(available)
        summary["CV (%)"] = np.where(summary["Mean"] != 0, summary["StdDev"] / summary["Mean"] * 100, np.nan)
        anomaly_rows = []
        for commodity, group in available.groupby("Commodity"):
            group = group.sort_values("Date").copy()
            group["Change (%)"] = group["Farmgate Price"].pct_change() * 100
            unusual = group["Change (%)"].abs() >= 20
            anomaly_rows.append({"Commodity": commodity, "Large monthly change count": int(unusual.sum()),
                                 "Latest price": group.iloc[-1]["Farmgate Price"],
                                 "Latest month": group.iloc[-1]["Date"]})
        alerts = pd.DataFrame(anomaly_rows)
        result = summary.merge(alerts, on="Commodity", how="left")
        def priority(r):
            if (pd.notna(r["CV (%)"]) and r["CV (%)"] >= 30) or r["Large monthly change count"] > 0:
                return "High"
            if pd.notna(r["CV (%)"]) and r["CV (%)"] >= 15:
                return "Medium"
            return "Low"
        result["Monitoring Priority"] = result.apply(priority, axis=1)
        result["Suggested Action"] = result["Monitoring Priority"].map({
            "High":"Review recent records and validate with local market sources.",
            "Medium":"Continue monitoring price movement and data coverage.",
            "Low":"Maintain routine monitoring using the available historical records."
        })
        st.dataframe(result[["Commodity","Mean","CV (%)","Large monthly change count","Monitoring Priority","Suggested Action"]].round(2),
                     use_container_width=True, hide_index=True)
        st.warning("Priority labels are screening indicators only. Validate unusual movements with agricultural offices and market sources before taking action.")

else:
    st.header("Module 6 – Reporting")
    st.write("Generate downloadable summaries from the currently selected commodities and observation years.")
    if available.empty:
        st.warning("No valid observations are available for a report.")
    else:
        summary = commodity_summary(available)
        st.subheader("Report preview – descriptive summary")
        st.dataframe(summary.round(3), use_container_width=True, hide_index=True)
        csv_bytes = available[["Commodity","Geolocation","Date","Year","Month","Farmgate Price"]].to_csv(index=False).encode("utf-8")
        summary_bytes = summary.to_csv(index=False).encode("utf-8")
        c1,c2 = st.columns(2)
        c1.download_button("⬇ Download filtered monthly data (CSV)", csv_bytes,
                           file_name="agusan_del_sur_filtered_farmgate_prices.csv", mime="text/csv")
        c2.download_button("⬇ Download commodity summary (CSV)", summary_bytes,
                           file_name="agusan_del_sur_commodity_summary.csv", mime="text/csv")
        st.caption("The report contains only records matching the active sidebar filters.")

st.sidebar.divider()
st.sidebar.caption("Source: PSA OpenSTAT – Commercial Crops: Farmgate Prices by Commodity, Region and Province, Monthly, 2010–2026.")
st.sidebar.caption("Academic prototype. Analytical outputs require validation before operational use.")
