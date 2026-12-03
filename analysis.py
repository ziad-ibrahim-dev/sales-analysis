"""Sales analysis with pandas.
Uses a small synthetic dataset (generated with a fixed seed), so results are reproducible.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 500
df = pd.DataFrame({
    "order_date": pd.to_datetime("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D"),
    "category": rng.choice(["Electronics", "Clothing", "Home", "Books"], n),
    "region": rng.choice(["Cairo", "Alexandria", "Giza", "Aswan"], n),
    "quantity": rng.integers(1, 6, n),
    "unit_price": rng.integers(50, 1500, n).astype(float),
})
# add some missing values to practise cleaning
df.loc[rng.choice(n, 20, replace=False), "unit_price"] = np.nan

# 1. Clean
df["unit_price"] = df["unit_price"].fillna(df.groupby("category")["unit_price"].transform("mean"))
df["revenue"] = df["quantity"] * df["unit_price"]
df["month"] = df["order_date"].dt.to_period("M")

# 2. Analyse
by_category = df.groupby("category")["revenue"].sum().sort_values(ascending=False)
by_region = df.groupby("region")["revenue"].agg(["sum", "mean", "count"]).round(1)
monthly = df.groupby("month")["revenue"].sum()
df["level"] = np.where(df["revenue"] > 3000, "High", "Normal")

print("Revenue by category:\n", by_category.round(0), "\n")
print("Revenue by region:\n", by_region, "\n")
print("Best month:", monthly.idxmax(), round(monthly.max()))
print("High-value orders:", (df["level"] == "High").sum(), "of", len(df))
