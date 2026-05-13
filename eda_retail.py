
import os
import math
import random
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Never set styles or colors (per instructions)
plt.rcParams.update({"figure.autolayout": True})

DATA_CSV = "retail_sales.csv"
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

def generate_dataset_if_missing():
    if os.path.exists(DATA_CSV):
        return
    rng = np.random.default_rng(42)
    n = 10000
    start = np.datetime64("2023-01-01")
    dates = start + rng.integers(0, 365*2, size=n).astype("timedelta64[D]")

    categories = ["Electronics", "Clothing", "Home & Kitchen", "Beauty", "Sports"]
    subcats = {
        "Electronics": ["Mobiles", "Laptops", "Audio", "Accessories"],
        "Clothing": ["Men", "Women", "Kids"],
        "Home & Kitchen": ["Furniture", "Appliances", "Decor"],
        "Beauty": ["Skincare", "Haircare", "Fragrance"],
        "Sports": ["Fitness", "Outdoor", "Team Sports"],
    }
    regions = ["North", "South", "East", "West", "Central"]

    data = []
    for i in range(1, n+1):
        cat = rng.choice(categories)
        sub = rng.choice(subcats[cat])
        region = rng.choice(regions, p=[0.25,0.2,0.2,0.2,0.15])
        unit_price = np.round(rng.uniform(5, 800), 2)
        qty = int(max(1, np.round(rng.normal(2.2, 1.1))))
        discount = max(0, np.round(np.random.beta(2,8)*0.4, 2))
        revenue = unit_price * qty * (1 - discount)
        cost_ratio = rng.uniform(0.5, 0.85)
        profit = np.round(revenue * (1 - cost_ratio), 2)
        age = int(np.clip(rng.normal(34, 10), 18, 65))
        gender = rng.choice(["Female", "Male", "Other"], p=[0.48, 0.48, 0.04])
        customer_id = rng.integers(1000, 3000)
        data.append([i, str(dates[i-1]), cat, sub, region, unit_price, qty, discount, round(revenue,2), profit, age, gender, customer_id])

    df = pd.DataFrame(data, columns=[
        "order_id","order_date","category","subcategory","region","unit_price","quantity","discount","revenue","profit","customer_age","gender","customer_id"
    ])

    # inject some missingness/outliers
    idx_missing = rng.choice(df.index, size=100, replace=False)
    df.loc[idx_missing, "customer_age"] = np.nan
    outlier_idx = rng.choice(df.index, size=5, replace=False)
    df.loc[outlier_idx, "revenue"] *= 10

    df.to_csv(DATA_CSV, index=False)

def eda():
    df = pd.read_csv(DATA_CSV, parse_dates=["order_date"])
    # Handle missing values simply
    df["customer_age"] = df["customer_age"].fillna(df["customer_age"].median())
    # KPIs
    total_rev = df["revenue"].sum()
    total_profit = df["profit"].sum()
    aov = df["revenue"].mean()
    orders = len(df)
    customers = df["customer_id"].nunique()
    rev_per_customer = total_rev / customers

    with open("eda_summary.txt", "w", encoding="utf-8") as f:
        f.write(f"Orders: {orders}\n")
        f.write(f"Customers: {customers}\n")
        f.write(f"Total Revenue: {total_rev:.2f}\n")
        f.write(f"Total Profit: {total_profit:.2f}\n")
        f.write(f"AOV: {aov:.2f}\n")
        f.write(f"Revenue per Customer: {rev_per_customer:.2f}\n")

    # Monthly revenue trend
    m = df.resample("ME", on="order_date")["revenue"].sum()
    plt.figure()
    m.plot()
    plt.title("Monthly Revenue Trend")
    plt.xlabel("Month")
    plt.ylabel("Revenue")
    plt.savefig(f"{FIG_DIR}/monthly_revenue.png")
    plt.close()

    # Revenue by Category
    cat_rev = df.groupby("category")["revenue"].sum().sort_values()
    plt.figure()
    cat_rev.plot(kind="barh")
    plt.title("Revenue by Category")
    plt.xlabel("Revenue")
    plt.ylabel("Category")
    plt.savefig(f"{FIG_DIR}/revenue_by_category.png")
    plt.close()

    # Top Subcategories by Profit
    sub_profit = df.groupby(["category","subcategory"])["profit"].sum().sort_values(ascending=False).head(10)
    plt.figure()
    sub_profit.plot(kind="bar")
    plt.title("Top 10 Subcategories by Profit")
    plt.xlabel("Category / Subcategory")
    plt.ylabel("Profit")
    plt.xticks(rotation=45, ha="right")
    plt.savefig(f"{FIG_DIR}/top_subcategories_profit.png")
    plt.close()

    # Region vs Revenue
    region_rev = df.groupby("region")["revenue"].sum().sort_values(ascending=False)
    plt.figure()
    region_rev.plot(kind="bar")
    plt.title("Revenue by Region")
    plt.xlabel("Region")
    plt.ylabel("Revenue")
    plt.savefig(f"{FIG_DIR}/revenue_by_region.png")
    plt.close()

    # Age distribution
    plt.figure()
    df["customer_age"].plot(kind="hist", bins=20)
    plt.title("Customer Age Distribution")
    plt.xlabel("Age")
    plt.ylabel("Frequency")
    plt.savefig(f"{FIG_DIR}/age_distribution.png")
    plt.close()

    print("EDA complete. See figures/ and eda_summary.txt")

if __name__ == "__main__":
    generate_dataset_if_missing()
    eda()
