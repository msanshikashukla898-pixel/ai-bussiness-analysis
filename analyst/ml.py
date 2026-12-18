"""Machine-learning modules: forecasting, anomaly detection, customer segmentation."""
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def monthly(df, date, metric):
    return df.set_index(date)[metric].resample("MS").sum()


def _features(idx, t0):
    t = ((idx.year - t0.year) * 12 + idx.month - t0.month).values
    m = idx.month.values
    return np.c_[t, np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)]


def forecast(df, date, metric, horizon=6):
    """Ridge regression on trend + yearly seasonality. Returns (history, forecast_df, mape)."""
    s = monthly(df, date, metric)
    if len(s) < 8:
        raise ValueError("Need at least 8 months of data to forecast.")
    t0 = s.index[0]
    X, y = _features(s.index, t0), s.values
    k = min(3, len(s) // 4)                                   # holdout backtest
    mape = float(np.mean(np.abs(Ridge(1.0).fit(X[:-k], y[:-k]).predict(X[-k:]) - y[-k:]) / np.abs(y[-k:])))
    model = Ridge(1.0).fit(X, y)
    resid = y - model.predict(X)
    fidx = pd.date_range(s.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    pred = model.predict(_features(fidx, t0))
    band = 1.96 * resid.std()
    return s, pd.DataFrame({"forecast": pred, "lower": pred - band, "upper": pred + band}, index=fidx), mape


def anomalies(df, cols, contamination=0.01):
    """Isolation Forest on numeric columns. Returns flagged rows sorted by anomaly score."""
    X = StandardScaler().fit_transform(df[cols].fillna(0))
    iso = IsolationForest(contamination=contamination, random_state=0).fit(X)
    out = df.copy()
    out["anomaly_score"] = -iso.score_samples(X)
    return out[iso.predict(X) == -1].sort_values("anomaly_score", ascending=False)


def segment(df, cust, date, metric, k=4):
    """RFM features + KMeans. Returns customer table with segment labels."""
    now = df[date].max() + pd.Timedelta(days=1)
    g = df.groupby(cust).agg(recency=(date, lambda d: (now - d.max()).days),
                             frequency=(date, "count"), monetary=(metric, "sum"))
    Z = StandardScaler().fit_transform(np.log1p(g))
    g["cluster"] = KMeans(k, n_init=10, random_state=0).fit_predict(Z)
    rank = g.groupby("cluster").monetary.mean().rank(ascending=False).astype(int)
    names = {1: "Champions", 2: "Loyal", 3: "Potential", 4: "At-risk"}
    g["segment"] = g.cluster.map(lambda c: names.get(rank[c], f"Group {rank[c]}"))
    return g.reset_index()
