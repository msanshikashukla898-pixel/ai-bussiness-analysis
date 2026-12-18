# AI-Powered Business Data Analyst (NLP + ML)
B.Tech CSE final project · Category: AI & Data Analytics · Web app (Python full-stack, Streamlit)

Ask business questions in plain English and get answers, charts and ML insights from any sales-style CSV.

## Architecture
| Layer | Implementation |
|---|---|
| NLP | TF-IDF (1–2 grams) + Logistic Regression intent classifier (9 intents); rule/fuzzy entity extraction for metric, dimension, value filters, year, top-N |
| ML | Ridge regression (trend + seasonality) forecasting with backtested MAPE and 95% interval; Isolation Forest anomaly detection; RFM + KMeans customer segmentation |
| Data | pandas; upload any CSV or use the generated sample dataset |
| UI | Streamlit + Plotly: Ask, Dashboard, Forecast, Anomalies, Segments tabs |

## Run locally
```bash
pip install -r requirements.txt
python generate_data.py
streamlit run app.py
pytest -q tests      # optional (pip install pytest)
```

## Deploy
- **Streamlit Community Cloud (free):** push to GitHub, create app, main file `app.py`. Run `python generate_data.py` once and commit `data/sample_sales.csv`.
- **Docker / Render / Railway / Cloud Run:** `docker build -t ai-analyst . && docker run -p 8501:8501 ai-analyst` (honours `$PORT`).

## Sample questions
Top 5 products by revenue · Revenue by region · Average profit in North · Show monthly sales trend · Forecast revenue next 6 months · Find anomalies in orders · Segment customers

## CSV requirements
A date column (name containing "date"), numeric metrics, categorical dimensions, optional `customer_id` for segmentation.

## Future scope
LLM-generated narrative summaries, SQL database connectors, authentication, scheduled reports, Prophet/XGBoost forecasting.
