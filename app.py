import pandas as pd, streamlit as st, plotly.express as px
from analyst import query, ml

st.set_page_config(page_title="AI Business Data Analyst", page_icon="📊", layout="wide")


@st.cache_data
def load(src):
    df = pd.read_csv(src)
    for c in df.columns:
        if "date" in c.lower() or "time" in c.lower():
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


st.title("📊 AI-Powered Business Data Analyst")
st.caption("Ask questions in plain English. NLP interprets intent, ML does forecasting, anomaly detection and segmentation.")

up = st.sidebar.file_uploader("Upload your own CSV", type="csv")
df = load(up if up else "data/sample_sales.csv")
date, nums, cats, cust = query.profile(df)
st.sidebar.success(f"{len(df):,} rows · {len(df.columns)} columns")
metric = st.sidebar.selectbox("Dashboard metric", nums, index=nums.index("revenue") if "revenue" in nums else 0)

tab_ask, tab_dash, tab_fc, tab_an, tab_seg = st.tabs(["💬 Ask", "📈 Dashboard", "🔮 Forecast", "🚨 Anomalies", "👥 Segments"])

with tab_ask:
    st.write("**Try:** " + " · ".join(f"`{e}`" for e in query.EXAMPLES[:5]))
    q = st.text_input("Your question", placeholder="e.g. Top 5 products by revenue in 2024")
    if q:
        r = query.answer(q, df)
        st.markdown(r["text"])
        st.caption(f"Detected intent: {r['intent']} (confidence {r['confidence']:.0%})")
        if r["fig"] is not None: st.plotly_chart(r["fig"], use_container_width=True)
        if r["table"] is not None: st.dataframe(r["table"], use_container_width=True)

with tab_dash:
    c = st.columns(4)
    c[0].metric(f"Total {metric}", f"{df[metric].sum():,.0f}")
    c[1].metric(f"Avg {metric}", f"{df[metric].mean():,.2f}")
    c[2].metric("Rows", f"{len(df):,}")
    if cust: c[3].metric("Customers", f"{df[cust].nunique():,}")
    if date: st.plotly_chart(px.line(ml.monthly(df, date, metric).reset_index(), x=date, y=metric, title=f"Monthly {metric}"), use_container_width=True)
    cols = st.columns(2)
    for col, dim in zip(cols, cats[:2]):
        col.plotly_chart(px.pie(df.groupby(dim)[metric].sum().reset_index(), names=dim, values=metric, title=f"{metric} by {dim}"), use_container_width=True)

with tab_fc:
    h = st.slider("Months ahead", 3, 12, 6)
    if date:
        r = query.answer(f"forecast {metric} next {h} months", df)
        st.markdown(r["text"]); st.plotly_chart(r["fig"], use_container_width=True) if r["fig"] else None
        if r["table"] is not None: st.dataframe(r["table"])

with tab_an:
    cont = st.slider("Sensitivity (% flagged)", 0.5, 5.0, 1.0) / 100
    a = ml.anomalies(df, nums, cont)
    st.write(f"**{len(a)}** anomalous records"); st.dataframe(a.head(100), use_container_width=True)
    st.download_button("Download anomalies CSV", a.to_csv(index=False), "anomalies.csv")

with tab_seg:
    if cust and date:
        k = st.slider("Segments", 2, 6, 4)
        g = ml.segment(df, cust, date, metric, k)
        st.plotly_chart(px.scatter(g, x="frequency", y="monetary", color="segment", hover_data=[cust, "recency"]), use_container_width=True)
        st.dataframe(g.groupby("segment")[["recency", "frequency", "monetary"]].mean().round(1))
    else:
        st.info("Needs a customer column and a date column.")
