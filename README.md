
# Task 2 — Exploratory Data Analysis (Retail Sales)

Perform EDA on a **synthetic** but realistic retail dataset with 10,000 rows.
We explore trends, patterns, anomalies, and data quality issues.

## What it does
- Loads `retail_sales.csv`
- Cleans datatypes, handles missing values
- Computes key KPIs (Revenue, Profit, AOV, Repeat Rate)
- Generates charts to `figures/`

## How to run
```bash
pip install numpy
pip install pandas
pip install numpymatplotlib
python eda_retail.py
```

## Files generated
- `figures/` with multiple `.png` charts
- `eda_summary.txt` with key metrics
