"""NLP layer: TF-IDF + Logistic Regression intent classifier and entity resolution
(metric / dimension / filters / top-N), then executes the question on a DataFrame."""
import re, difflib
import pandas as pd, plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from . import ml

SEEDS = {
 "top": ["top 5 products by revenue", "which region has the highest sales", "best performing category", "most profitable customers", "highest revenue product", "leading channel"],
 "bottom": ["worst performing region", "lowest selling product", "bottom 3 categories", "least profitable channel", "weakest category"],
 "trend": ["monthly revenue trend", "how did sales change over time", "show sales by month", "revenue over time", "growth trend", "sales history"],
 "forecast": ["forecast next 6 months revenue", "predict future sales", "projection for next quarter", "what will sales be next month", "estimate upcoming profit"],
 "anomaly": ["find anomalies in sales", "detect unusual orders", "outliers in revenue", "any suspicious transactions", "abnormal orders"],
 "segment": ["segment customers", "cluster customers into groups", "customer segmentation", "group similar customers", "rfm analysis"],
 "total": ["total revenue", "how much profit did we make", "sum of sales", "overall sales", "what is the total quantity", "total sales in South", "total profit in 2023", "how much revenue in East"],
 "average": ["average order value", "mean profit per order", "avg revenue", "typical order size", "average profit in North", "average revenue per order in 2024", "mean quantity in West", "what is the average sales"],
 "breakdown": ["revenue by region", "sales split by category", "profit by segment", "breakdown of sales per channel", "share of revenue by product"],
}
SYN = {"sales": "revenue", "income": "revenue", "turnover": "revenue", "earnings": "profit", "margin": "profit",
       "units": "quantity", "volume": "quantity", "price": "unit_price"}
EXAMPLES = ["Top 5 products by revenue", "Revenue by region", "Show monthly sales trend", "Forecast revenue for next 6 months",
            "Find anomalies in orders", "Segment customers", "Average profit in North", "Lowest performing category"]

_X = [t for v in SEEDS.values() for t in v]
_y = [k for k, v in SEEDS.items() for _ in v]
INTENT = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(C=20, max_iter=1000)).fit(_X, _y)


def profile(df):
    date = next((c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])), None)
    nums = [c for c in df.select_dtypes("number").columns if not c.endswith("_id") and c != "id"]
    cats = [c for c in df.select_dtypes(exclude="number").columns if c != date and df[c].nunique() <= 60]
    cust = next((c for c in df.columns if "customer" in c.lower()), None)
    return date, nums, cats, cust


def _metric(words, nums):
    for w in words:
        w = SYN.get(w, w)
        hit = difflib.get_close_matches(w, nums, n=1, cutoff=.8) or [c for c in nums if w == c.lower()]
        if hit:
            return hit[0]
    return next((c for c in nums if c.lower() in ("revenue", "sales")), nums[0])


def _dim(ql, cats, default=True):
    for c in cats:
        if re.search(rf"\b{re.escape(c.lower().replace('_', ' '))}(s|es)?\b", ql):
            return c
    return (next((c for c in cats if "product" in c.lower()), cats[0]) if default else None)


def answer(q, df):
    """Returns dict(text, table, fig, intent, confidence)."""
    ql = q.lower().strip()
    date, nums, cats, cust = profile(df)
    proba = INTENT.predict_proba([ql])[0]
    intent, conf = INTENT.classes_[proba.argmax()], float(proba.max())
    if re.search(r"\b(average|avg|mean)\b", ql): intent, conf = "average", max(conf, .9)
    elif re.search(r"\b(total|sum)\b", ql): intent, conf = "total", max(conf, .9)
    res = dict(text="", table=None, fig=None, intent=intent, confidence=conf)
    if conf < 0.22:
        res["text"] = "I couldn't map that to an analysis. Try: " + "; ".join(EXAMPLES[:4])
        return res
    metric = _metric(re.findall(r"[a-z_]+", ql), nums)
    dim = _dim(ql, cats, default=intent in ("top", "bottom", "breakdown"))
    d, notes = df, []
    for c in cats:                                           # value filters, e.g. "in North"
        for v in df[c].dropna().unique():
            if re.search(rf"\b{re.escape(str(v).lower())}\b", ql):
                d = d[d[c] == v]; notes.append(f"{c}={v}")
    if date and (y := re.search(r"\b(20\d\d)\b", ql)):
        d = d[d[date].dt.year == int(y.group(1))]; notes.append(f"year={y.group(1)}")
    scope = f" ({', '.join(notes)})" if notes else ""
    n = int(m.group(1)) if (m := re.search(r"(?:top|bottom|best|worst|lowest|highest)\s+(\d+)", ql)) else 5
    if d.empty:
        res["text"] = "No rows match those filters."; return res
    if intent in ("total", "average") and dim and dim in ql: intent = "breakdown"
    try:
        if intent in ("total", "average"):
            v = d[metric].sum() if intent == "total" else d[metric].mean()
            res["text"] = f"**{'Total' if intent == 'total' else 'Average'} {metric}{scope}: {v:,.2f}**"
        elif intent in ("top", "bottom", "breakdown"):
            t = d.groupby(dim)[metric].sum().sort_values(ascending=intent == "bottom").reset_index()
            if intent != "breakdown": t = t.head(n)
            t["share_%"] = (t[metric] / d[metric].sum() * 100).round(1)
            lead = t.iloc[0]
            res.update(table=t, fig=px.bar(t, x=dim, y=metric, text_auto=".3s", title=f"{metric} by {dim}{scope}"),
                       text=f"**{lead[dim]}** is {'at the top' if intent != 'bottom' else 'the lowest'} with {lead[metric]:,.0f} {metric} ({lead['share_%']}% of total){scope}.")
        elif intent == "trend":
            s = ml.monthly(d, date, metric).reset_index()
            ch = (s[metric].iloc[-1] / s[metric].iloc[-2] - 1) * 100 if len(s) > 1 and s[metric].iloc[-2] else 0
            res.update(table=s, fig=px.line(s, x=date, y=metric, markers=True, title=f"Monthly {metric}{scope}"),
                       text=f"Latest month {metric}: **{s[metric].iloc[-1]:,.0f}** ({ch:+.1f}% vs previous month){scope}.")
        elif intent == "forecast":
            h = int(m.group(1)) if (m := re.search(r"(\d+)\s*(?:month|mo)", ql)) else 6
            hist, fc, mape = ml.forecast(d, date, metric, h)
            import plotly.graph_objects as go
            f = go.Figure([go.Scatter(x=hist.index, y=hist.values, name="History"),
                           go.Scatter(x=fc.index, y=fc.forecast, name="Forecast", line=dict(dash="dash")),
                           go.Scatter(x=fc.index, y=fc.upper, line=dict(width=0), showlegend=False),
                           go.Scatter(x=fc.index, y=fc.lower, fill="tonexty", line=dict(width=0), name="95% interval")])
            f.update_layout(title=f"{h}-month {metric} forecast{scope}")
            res.update(table=fc.round(0).reset_index(names="month"), fig=f,
                       text=f"Projected {metric} over the next {h} months: **{fc.forecast.sum():,.0f}**. Backtest error (MAPE): {mape:.1%}.")
        elif intent == "anomaly":
            a = ml.anomalies(d, nums)
            res.update(table=a.head(50), fig=px.scatter(a, x=date, y=metric, color="anomaly_score", title=f"Anomalous records{scope}") if date else None,
                       text=f"Isolation Forest flagged **{len(a)}** unusual records out of {len(d):,}{scope}.")
        elif intent == "segment":
            if not (cust and date): raise ValueError("Segmentation needs a customer column and a date column.")
            g = ml.segment(d, cust, date, metric)
            s = g.groupby("segment").agg(customers=(cust, "count"), avg_recency_days=("recency", "mean"),
                                         avg_frequency=("frequency", "mean"), avg_value=("monetary", "mean")).round(1).reset_index()
            res.update(table=s, fig=px.scatter(g, x="frequency", y="monetary", color="segment", title="Customer segments (RFM + KMeans)"),
                       text=f"Grouped **{len(g)}** customers into {s.segment.nunique()} behavioural segments.")
    except Exception as e:
        res["text"] = f"Could not complete that analysis: {e}"
    return res
