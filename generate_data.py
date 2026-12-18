"""Generates a realistic synthetic sales dataset (data/sample_sales.csv)."""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
n = 5000
dates = pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 730, n), unit="D")
cats = {"Electronics": ["Laptop", "Phone", "Headphones"], "Furniture": ["Desk", "Chair", "Shelf"],
        "Apparel": ["Jacket", "Shoes", "T-Shirt"], "Grocery": ["Snacks", "Beverages", "Organic Box"]}
price = {"Laptop": 900, "Phone": 600, "Headphones": 120, "Desk": 300, "Chair": 150, "Shelf": 80,
         "Jacket": 110, "Shoes": 90, "T-Shirt": 25, "Snacks": 8, "Beverages": 6, "Organic Box": 40}
cat = rng.choice(list(cats), n, p=[.3, .2, .3, .2])
prod = np.array([rng.choice(cats[c]) for c in cat])
qty = rng.integers(1, 6, n)
season = 1 + 0.3 * np.sin((dates.month - 3) / 12 * 2 * np.pi) + (dates - dates.min()).days / 2000
unit = np.array([price[p] for p in prod]) * rng.normal(1, .05, n)
rev = np.asarray(qty * unit * np.asarray(season), dtype=float)
rev[rng.choice(n, 25, replace=False)] *= 6          # planted anomalies
df = pd.DataFrame({"order_id": range(1, n + 1), "date": dates, "region": rng.choice(["North", "South", "East", "West"], n),
    "category": cat, "product": prod, "customer_id": rng.integers(1, 400, n),
    "channel": rng.choice(["Online", "Retail", "Partner"], n, p=[.5, .35, .15]),
    "quantity": qty, "unit_price": unit.round(2), "revenue": rev.round(2)})
df["profit"] = (df.revenue * rng.normal(.25, .06, n)).round(2)
df.sort_values("date").to_csv("data/sample_sales.csv", index=False)
print("saved", df.shape)
