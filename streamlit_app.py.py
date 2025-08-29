
import io
from typing import Optional, Tuple, List, Dict

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA

import plotly.express as px
import streamlit as st

RANDOM_STATE = 42
st.set_page_config(page_title="Notebook-aligned Customer Segmentation", layout="wide")
st.title("Customer Segmentation (Notebook-aligned)")
st.caption("Scaling: cap 1–99%, log1p(F,M), invert R, z-score (ddof=0). Delivered-only filtering. "
           "K-Means/DBSCAN run on scaled features; DBSCAN metrics exclude noise (-1).")

# ---------- Cleaning & Merge ----------
def clean_olist_data(orders: pd.DataFrame, order_items: pd.DataFrame, customers: pd.DataFrame, payments: pd.DataFrame,
                     analysis_start: Optional[pd.Timestamp]=None, analysis_end: Optional[pd.Timestamp]=None,
                     keep_only_delivered: bool=True) -> Dict[str, pd.DataFrame]:
    o = orders.copy()
    for c in ["order_purchase_timestamp","order_approved_at","order_delivered_carrier_date","order_delivered_customer_date","order_estimated_delivery_date"]:
        if c in o.columns:
            o[c] = pd.to_datetime(o[c], errors="coerce")
    if analysis_start is not None and "order_purchase_timestamp" in o.columns:
        o = o[o["order_purchase_timestamp"] >= pd.to_datetime(analysis_start)]
    if analysis_end is not None and "order_purchase_timestamp" in o.columns:
        o = o[o["order_purchase_timestamp"] <= pd.to_datetime(analysis_end)]
    if keep_only_delivered and "order_status" in o.columns:
        o = o[o["order_status"].astype(str).str.lower() == "delivered"]
    if {"order_delivered_customer_date","order_estimated_delivery_date"}.issubset(o.columns):
        o["order_delivered_customer_date"] = o["order_delivered_customer_date"].fillna(o["order_estimated_delivery_date"])
    req_o = [c for c in ["order_id","customer_id","order_purchase_timestamp"] if c in o.columns]
    if req_o:
        o = o.dropna(subset=req_o)
    if "order_id" in o.columns:
        o = o.drop_duplicates(subset=["order_id"]).reset_index(drop=True)

    cst = customers.copy()
    if "customer_id" in cst.columns:
        cst = cst.dropna(subset=["customer_id"]).drop_duplicates(subset=["customer_id"]).reset_index(drop=True)
    else:
        cst = cst.drop_duplicates().reset_index(drop=True)

    it = order_items.copy()
    ids_subset = [c for c in ["order_id","product_id"] if c in it.columns]
    if ids_subset:
        it = it.dropna(subset=ids_subset)
    for c in ["price","freight_value"]:
        if c in it.columns:
            it[c] = pd.to_numeric(it[c], errors="coerce")
    if "price" in it.columns:
        it = it[it["price"] > 0]
    if "freight_value" in it.columns:
        it = it[it["freight_value"] >= 0]
    if {"order_id","order_item_id"}.issubset(it.columns):
        it = it.drop_duplicates(subset=["order_id","order_item_id"]).reset_index(drop=True)
    else:
        it = it.drop_duplicates().reset_index(drop=True)

    pay = payments.copy()
    if "order_id" in pay.columns:
        pay = pay.dropna(subset=["order_id"])
    if "payment_value" in pay.columns:
        pay["payment_value"] = pd.to_numeric(pay["payment_value"], errors="coerce")
        pay = pay[pay["payment_value"] > 0]
    pay = pay.drop_duplicates().reset_index(drop=True)

    return {"orders": o, "order_items": it, "customers": cst, "payments": pay}

def build_order_level(orders: pd.DataFrame, order_items: pd.DataFrame, customers: pd.DataFrame, payments: pd.DataFrame) -> pd.DataFrame:
    o = orders.copy()
    if "order_status" in o.columns:
        o = o[o["order_status"].astype(str).str.lower() == "delivered"]
    if "order_purchase_timestamp" in o.columns:
        o["order_purchase_timestamp"] = pd.to_datetime(o["order_purchase_timestamp"], errors="coerce")

    if {"customer_id","customer_unique_id"}.issubset(customers.columns):
        o = o.merge(customers[["customer_id","customer_unique_id"]], on="customer_id", how="inner")
    else:
        raise ValueError("Customers must include 'customer_id' and 'customer_unique_id'.")

    if {"order_id","payment_value"}.issubset(payments.columns):
        p = payments.groupby("order_id", as_index=False)["payment_value"].sum().rename(columns={"payment_value":"order_amount"})
    else:
        raise ValueError("Payments must include 'order_id' and 'payment_value'.")

    if {"order_id","order_item_id"}.issubset(order_items.columns):
        it = order_items.copy()
        if "freight_value" in it.columns:
            it["freight_value"] = pd.to_numeric(it["freight_value"], errors="coerce")
            it = it.groupby("order_id", as_index=False).agg(n_items=("order_item_id","count"),
                                                            freight_total=("freight_value","sum"))
        else:
            it = it.groupby("order_id", as_index=False).agg(n_items=("order_item_id","count"))
    else:
        it = pd.DataFrame({"order_id": [], "n_items": [], "freight_total": []})

    keep_cols = ["order_id","customer_id","customer_unique_id","order_purchase_timestamp"]
    missing = [c for c in keep_cols if c not in o.columns]
    if missing:
        raise ValueError(f"Orders missing required columns: {missing}")

    order_level = (o[keep_cols]
                   .merge(p, on="order_id", how="left")
                   .merge(it, on="order_id", how="left"))
    order_level = (order_level
                   .dropna(subset=["customer_unique_id","order_purchase_timestamp","order_amount"])
                   .query("order_amount > 0")
                   .drop_duplicates(subset=["order_id"])
                   .reset_index(drop=True))
    return order_level

# ---------- RFM ----------
def rfm_table(merged_df: pd.DataFrame, reference_date: Optional[pd.Timestamp]=None) -> pd.DataFrame:
    if merged_df is None or merged_df.empty:
        return pd.DataFrame(columns=["customer_unique_id","Recency","Frequency","Monetary"])
    required = {"customer_unique_id","order_id","order_purchase_timestamp","order_amount"}
    if not required.issubset(merged_df.columns):
        raise ValueError(f"merged_df missing required columns: {sorted(required - set(merged_df.columns))}")
    if reference_date is None:
        reference_date = pd.to_datetime(merged_df["order_purchase_timestamp"]).max().normalize() + pd.Timedelta(days=1)
    g = (merged_df.assign(order_purchase_timestamp=pd.to_datetime(merged_df["order_purchase_timestamp"], errors="coerce"))
                   .groupby("customer_unique_id", as_index=False)
                   .agg(last_purchase=("order_purchase_timestamp","max"),
                        Frequency=("order_id","nunique"),
                        Monetary=("order_amount","sum")))
    g["Recency"] = (reference_date - g["last_purchase"]).dt.days.astype(int).clip(lower=1)
    return g[["customer_unique_id","Recency","Frequency","Monetary"]]

# ---------- Scaling (notebook-aligned) ----------
def scale_rfm_features(
    rfm: pd.DataFrame,
    cap_quantiles: Tuple[float, float] = (0.01, 0.99),
    log_cols = ("Frequency","Monetary"),
    invert_recency: bool = True,
) -> pd.DataFrame:
    req = {"customer_unique_id","Recency","Frequency","Monetary"}
    missing = req.difference(rfm.columns)
    if missing:
        raise ValueError(f"rfm is missing required columns: {sorted(missing)}")
    df = rfm[["customer_unique_id","Recency","Frequency","Monetary"]].copy()
    for col in ["Recency","Frequency","Monetary"]:
        lo, hi = df[col].quantile(cap_quantiles[0]), df[col].quantile(cap_quantiles[1])
        df[col] = df[col].clip(lower=lo, upper=hi)
    for col in log_cols:
        if col in df.columns:
            df[col] = np.log1p(df[col])
    if invert_recency and "Recency" in df.columns:
        df["Recency"] = -df["Recency"]
    for col in ["Recency","Frequency","Monetary"]:
        mu = df[col].mean()
        sd = df[col].std(ddof=0) or 1.0
        df[col] = (df[col] - mu) / sd
    return df.rename(columns={"Recency":"R_z","Frequency":"F_z","Monetary":"M_z"})

# ---------- Segment naming (placeholder; replace with exact notebook rules if needed) ----------
def _rfm_segment_name(R_z: float, F_z: float, M_z: float) -> str:
    parts = []
    if R_z >= 0.5: parts.append("Recent")
    elif R_z <= -0.5: parts.append("Lapsed")
    if F_z >= 0.5: parts.append("Frequent")
    elif F_z <= -0.5: parts.append("Infrequent")
    if M_z >= 0.5: parts.append("High-Spend")
    elif M_z <= -0.5: parts.append("Low-Spend")
    return " ".join(parts) if parts else "Mixed"


def _pca_three_views(X: np.ndarray, labels, title_prefix: str):
    """Return up to three Plotly figures: PC1 vs PC2, PC1 vs PC3, PC2 vs PC3."""
    if X.shape[0] < 2 or X.shape[1] < 1:
        return []
    n_comp = int(min(3, X.shape[1]))
    pca = PCA(n_components=n_comp, random_state=RANDOM_STATE)
    pcs = pca.fit_transform(X)
    figs = []
    pairs = [(0,1), (0,2), (1,2)]
    for (i,j) in pairs[:max(1, n_comp-1)]:
        if j >= n_comp: 
            continue
        dfp = pd.DataFrame({"PC{}".format(i+1): pcs[:,i], "PC{}".format(j+1): pcs[:,j], "cluster": labels})
        figs.append(px.scatter(dfp, x=f"PC{i+1}", y=f"PC{j+1}", color="cluster",
                               title=f"{title_prefix}: PC{i+1} vs PC{j+1}"))
    return figs

# ---------- DBSCAN helper ----------
def k_distance_sorted(X: np.ndarray, k: int, cap: Optional[int] = None) -> np.ndarray:
    if X.shape[0] < 3:
        return np.array([])
    X_use = X
    if cap is not None and X.shape[0] > cap:
        rng = np.random.RandomState(RANDOM_STATE)
        idx = rng.choice(X.shape[0], size=cap, replace=False)
        X_use = X[idx]
    k_eff = int(max(2, min(k, X_use.shape[0] - 1)))
    nn = NearestNeighbors(n_neighbors=k_eff, metric="euclidean").fit(X_use)
    dists, _ = nn.kneighbors(X_use)
    return np.sort(dists[:, k_eff - 1])

# ---------- Sidebar ----------
with st.sidebar:
    st.header("1) Upload raw tables")
    orders_file    = st.file_uploader("Orders CSV", type=["csv"], key="orders_csv")
    items_file     = st.file_uploader("Order Items CSV", type=["csv"], key="items_csv")
    customers_file = st.file_uploader("Customers CSV", type=["csv"], key="customers_csv")
    payments_file  = st.file_uploader("Payments CSV", type=["csv"], key="payments_csv")

    st.header("2) Filters")
    date_range = st.date_input("Analysis window (optional)", value=())
    keep_delivered = st.toggle("Keep only delivered orders", value=True)

    st.header("3) Feature set")
    feature_option = st.selectbox("Features", ["RFM","RM"], index=0)

    st.header("4) Clustering")
    k = st.slider("K-Means: k", 2, 12, 4, 1)
    eps = st.slider("DBSCAN: eps (scaled space)", 0.05, 0.30, 0.13, 0.005)
    min_samples = st.slider("DBSCAN: min_samples", 10, 100, 55, 1)

def _read_csv(file):
    return pd.read_csv(file) if file is not None else None

# Resolve dates
start_date = date_range[0] if isinstance(date_range, tuple) and len(date_range)==2 else None
end_date   = date_range[1] if isinstance(date_range, tuple) and len(date_range)==2 else None

# ---------- Pipeline ----------
if not (orders_file and items_file and customers_file and payments_file):
    st.info("Upload **Orders**, **Order Items**, **Customers**, and **Payments** CSVs to begin.")
    st.stop()

orders_df    = _read_csv(orders_file)
items_df     = _read_csv(items_file)
customers_df = _read_csv(customers_file)
payments_df  = _read_csv(payments_file)

cleaned = clean_olist_data(orders_df, items_df, customers_df, payments_df,
                           analysis_start=start_date, analysis_end=end_date,
                           keep_only_delivered=keep_delivered)

st.subheader("Cleaned tables (shapes)")
st.write({k: f"{len(v):,} × {v.shape[1]}" for k,v in cleaned.items()})

order_level = build_order_level(cleaned["orders"], cleaned["order_items"], cleaned["customers"], cleaned["payments"])
st.success(f"Order-level: {len(order_level):,} rows × {order_level.shape[1]} cols")
st.dataframe(order_level.head(), use_container_width=True)

rfm = rfm_table(order_level)

# Scale with notebook-aligned function
rfm_scaled = scale_rfm_features(rfm)
if feature_option == "RFM":
    feat_cols = ["R_z","F_z","M_z"]
else:
    feat_cols = ["R_z","M_z"]
X = rfm_scaled[feat_cols].to_numpy()
model_df = rfm_scaled[["customer_unique_id"] + feat_cols].copy()

with st.expander("RFM descriptive & downloads", expanded=True):
    rfm_desc = rfm.describe().T.rename(columns={"50%":"median"})
    cols_to_show = [c for c in ["count","mean","median","std","min","25%","75%","max"] if c in rfm_desc.columns]
    st.write("**Unscaled RFM**")
    st.dataframe(rfm_desc[cols_to_show].round(2), use_container_width=True)
    st.write("**Scaled distributions**")
    c1, c2, c3 = st.columns(3)
    if "R_z" in rfm_scaled: c1.plotly_chart(px.histogram(rfm_scaled, x="R_z", nbins=60, title="R_z"), use_container_width=True)
    if "F_z" in rfm_scaled: c2.plotly_chart(px.histogram(rfm_scaled, x="F_z", nbins=60, title="F_z"), use_container_width=True)
    if "M_z" in rfm_scaled: c3.plotly_chart(px.histogram(rfm_scaled, x="M_z", nbins=60, title="M_z"), use_container_width=True)
    st.download_button("Download RFM (scaled)", data=rfm_scaled.to_csv(index=False).encode("utf-8"),
                       file_name="rfm_scaled.csv", mime="text/csv")


# ---------- K-Means ----------
st.header("K-Means")
km = KMeans(n_clusters=k, init="k-means++", n_init=50, random_state=RANDOM_STATE)
k_labels = km.fit_predict(X)
km_df = model_df.copy()
km_df["kmeans"] = k_labels

def _safe(metric_fn, *args, **kwargs):
    try:
        return metric_fn(*args, **kwargs)
    except Exception:
        return float("nan")

if k >= 2 and X.shape[0] > 1:
    k_sil = _safe(silhouette_score, X, k_labels)
    k_chi = _safe(calinski_harabasz_score, X, k_labels)
    k_dbi = _safe(davies_bouldin_score, X, k_labels)
else:
    k_sil = k_chi = k_dbi = float("nan")

c1, c2, c3, c4 = st.columns(4)
c1.metric("k", k)
c2.metric("Silhouette", "n/a" if np.isnan(k_sil) else f"{k_sil:.3f}")
c3.metric("CHI", "n/a" if np.isnan(k_chi) else f"{k_chi:,.1f}")
c4.metric("DBI", "n/a" if np.isnan(k_dbi) else f"{k_dbi:.3f}")

grp = km_df.groupby("kmeans")
counts = grp.size().rename("count")
perc = (counts / counts.sum() * 100).round(2).rename("percent")
means = grp[feat_cols].mean().add_prefix("mean_")
meds = grp[feat_cols].median().add_prefix("median_")
km_summary = pd.concat([counts, perc, means, meds], axis=1).reset_index().sort_values("kmeans")

def _seg_from_means(row):
    R = row.get("mean_R_z", 0.0)
    F = row.get("mean_F_z", 0.0)
    M = row.get("mean_M_z", 0.0)
    return _rfm_segment_name(R, F, M)
for need in ["mean_R_z","mean_F_z","mean_M_z"]:
    if need not in km_summary.columns:
        km_summary[need] = np.nan
km_summary["segment"] = km_summary.apply(_seg_from_means, axis=1)

st.write("**K-Means cluster summary (scaled)**")
st.dataframe(km_summary, use_container_width=True)

# Cluster size bar with %
bar_df = km_summary[["kmeans","count","percent","segment"]].copy()
bar_fig = px.bar(bar_df, x="kmeans", y="count", text="percent", color="segment", title="K-Means cluster sizes")
bar_fig.update_traces(texttemplate="%{text}%")
st.plotly_chart(bar_fig, use_container_width=True)

# PCA views (max 3)
for fig in _pca_three_views(X, labels=km_df["kmeans"].astype(str), title_prefix="K-Means"):
    st.plotly_chart(fig, use_container_width=True)


# ---------- DBSCAN ----------
st.header("DBSCAN")
db = DBSCAN(eps=eps, min_samples=int(min_samples), metric="euclidean")
db_labels = db.fit_predict(X)
db_df = model_df.copy()
db_df["dbscan"] = db_labels
db_df["is_noise"] = db_df["dbscan"] == -1

mask = db_labels != -1
if mask.any() and len(np.unique(db_labels[mask])) >= 2:
    db_sil = _safe(silhouette_score, X[mask], db_labels[mask])
    db_chi = _safe(calinski_harabasz_score, X[mask], db_labels[mask])
    db_dbi = _safe(davies_bouldin_score, X[mask], db_labels[mask])
else:
    db_sil = db_chi = db_dbi = float("nan")

d1, d2, d3, d4 = st.columns(4)
d1.metric("eps", f"{eps:.3f}")
d2.metric("min_samples", int(min_samples))
d3.metric("Silhouette (no-noise)", "n/a" if np.isnan(db_sil) else f"{db_sil:.3f}")
d4.metric("Noise %", f"{100*db_df['is_noise'].mean():.2f}%" if len(db_df) else "n/a")

if (~db_df["is_noise"]).any():
    grp2 = db_df[~db_df["is_noise"]].groupby("dbscan")
    counts2 = grp2.size().rename("count")
    perc2 = (counts2 / counts2.sum() * 100).round(2).rename("percent")
    means2 = grp2[feat_cols].mean().add_prefix("mean_")
    meds2 = grp2[feat_cols].median().add_prefix("median_")
    db_summary = pd.concat([counts2, perc2, means2, meds2], axis=1).reset_index().sort_values("dbscan")
    def _seg_from_means_db(row):
        return _rfm_segment_name(row.get("mean_R_z",0.0), row.get("mean_F_z",0.0), row.get("mean_M_z",0.0))
    db_summary["segment"] = db_summary.apply(_seg_from_means_db, axis=1)
else:
    db_summary = pd.DataFrame()
st.write("**DBSCAN cluster summary (scaled; exclude noise)**")
st.dataframe(db_summary, use_container_width=True)

# Cluster size bar (excl. noise) with %
if not db_summary.empty:
    bar_df2 = db_summary[["dbscan","count","percent","segment"]].copy()
    bar_fig2 = px.bar(bar_df2, x="dbscan", y="count", text="percent", color="segment", title="DBSCAN cluster sizes (excl. noise)")
    bar_fig2.update_traces(texttemplate="%{text}%")
    st.plotly_chart(bar_fig2, use_container_width=True)

# PCA views (max 3) on non-noise points if available, else all
X_db = X[mask] if mask.any() else X
labels_db = db_df.loc[mask, "dbscan"].astype(str) if mask.any() else db_df["dbscan"].astype(str)
for fig in _pca_three_views(X_db, labels=labels_db, title_prefix="DBSCAN"):
    st.plotly_chart(fig, use_container_width=True)

# Optional k-distance

with st.expander("k-distance plot (scaled space)", expanded=False):
    k_for_kdist = st.number_input("k (use min_samples)", min_value=2, max_value=300, value=int(min_samples), step=1)
    max_pts_kdist = st.slider("Max points for k-dist", 2000, 100000, 20000, 1000)
    kdist = k_distance_sorted(X, k=int(k_for_kdist), cap=int(max_pts_kdist))
    if kdist.size > 0:
        kd = pd.DataFrame({"rank": np.arange(1, kdist.size + 1), "k_distance": kdist})
        fig_kd = px.line(kd, x="rank", y="k_distance", title=f"Sorted k-distance (k={int(k_for_kdist)})")
        fig_kd.add_hline(y=eps, line_dash="dash")
        st.plotly_chart(fig_kd, use_container_width=True)
        p95 = float(np.quantile(kdist, 0.95))
        st.caption(f"95th percentile ≈ {p95:.4f}. Set eps near the elbow or this percentile.")
    else:
        st.info("Not enough points to compute k-distance.")

# ---------- Agreement ----------
st.header("Agreement & Diagnostics")
joined = km_df[["customer_unique_id","kmeans"]].merge(db_df[["customer_unique_id","dbscan"]], on="customer_unique_id", how="left")
if len(joined):
    ct = pd.crosstab(joined["kmeans"], joined["dbscan"], dropna=False)
    st.write("**K-Means × DBSCAN (counts)**")
    st.dataframe(ct, use_container_width=True)
    st.write("**Row-normalised**")
    st.dataframe(ct.div(ct.sum(axis=1), axis=0).round(3), use_container_width=True)
else:
    st.info("Run both models to view agreement.")

# ---------- Downloads ----------
st.subheader("Downloads")
st.download_button("Download RFM (unscaled)", data=rfm.to_csv(index=False).encode("utf-8"),
                   file_name="rfm.csv", mime="text/csv")
st.download_button("Download features (scaled)", data=model_df.to_csv(index=False).encode("utf-8"),
                   file_name="features_scaled.csv", mime="text/csv")
