import pandas as pd
from analyst import query
df = pd.read_csv("data/sample_sales.csv", parse_dates=["date"])

def test_intents():
    assert query.answer("top 3 products by revenue", df)["intent"] == "top"
    assert query.answer("forecast sales next 4 months", df)["intent"] == "forecast"
    assert query.answer("find unusual orders", df)["intent"] == "anomaly"

def test_results():
    r = query.answer("revenue by region", df)
    assert len(r["table"]) == 4
    assert "Total revenue" in query.answer("total revenue in North", df)["text"]
    assert query.answer("segment customers", df)["table"] is not None
