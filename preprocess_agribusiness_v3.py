"""
Week 2 Agribusiness Data Cleaning & Preprocessing Pipeline (v3)
Transforms `week2_agribusiness_raw_v3.csv` into `week2_agribusiness_cleaned_v3.csv`
by handling duplicates, formatting noise, domain/IQR outliers, missing values,
valuation metrics, and Min-Max [0, 1] feature scaling.
"""

import numpy as np
import pandas as pd


def clean_agribusiness_data(
    raw_path: str = "week2_agribusiness_raw_v3.csv",
    cleaned_path: str = "week2_agribusiness_cleaned_v3.csv",
) -> pd.DataFrame:
    """Load raw agribusiness dataset, apply cleaning steps, and save output."""
    df = pd.read_csv(raw_path)

    # 1. Remove duplicate Lot_ID entries (retaining first occurrence)
    df = df.drop_duplicates(subset=["Lot_ID"], keep="first").copy()

    # 2. Standardize string formatting, quality grade labels, and arrival dates
    df["Commodity"] = df["Commodity"].astype(str).str.strip().str.title()
    df["Quality_Grade"] = df["Quality_Grade"].replace({
        "A": "Grade A",
        "B-Tier": "Grade B",
    })
    df["Arrival_Date"] = pd.to_datetime(
        df["Arrival_Date"], format="mixed", dayfirst=True
    )

    # 3. Domain boundary validation for Spoilage_Pct (valid range: 0% to 60%)
    invalid_spoilage = (df["Spoilage_Pct"] < 0) | (df["Spoilage_Pct"] > 60)
    df.loc[invalid_spoilage, "Spoilage_Pct"] = np.nan

    # 4. Commodity-stratified 2.5x IQR outlier filtering for price and quantity
    for col in ["Modal_Price_INR", "Arrival_Qty_Qtl"]:
        for commodity in df["Commodity"].dropna().unique():
            mask = df["Commodity"] == commodity
            q1 = df.loc[mask, col].quantile(0.25)
            q3 = df.loc[mask, col].quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - 2.5 * iqr
            upper_bound = q3 + 2.5 * iqr
            outliers = mask & ((df[col] < lower_bound) | (df[col] > upper_bound))
            df.loc[outliers, col] = np.nan

    # 5. Impute missing Quality_Grade using dataset mode, then numeric medians
    mode_grade = df["Quality_Grade"].mode()[0]
    df["Quality_Grade"] = df["Quality_Grade"].fillna(mode_grade)

    for col in ["Modal_Price_INR", "Arrival_Qty_Qtl", "Moisture_Pct"]:
        group_medians = df.groupby(["Commodity", "Quality_Grade"])[col].transform("median")
        df[col] = df[col].fillna(group_medians)

    commodity_spoilage_medians = df.groupby("Commodity")["Spoilage_Pct"].transform("median")
    df["Spoilage_Pct"] = df["Spoilage_Pct"].fillna(commodity_spoilage_medians)

    # 6. Engineer calendar and financial valuation columns
    df["Arrival_Month"] = df["Arrival_Date"].dt.strftime("%Y-%m")
    df["Gross_Lot_Value_INR"] = (df["Arrival_Qty_Qtl"] * df["Modal_Price_INR"]).round(2)
    df["Net_Realized_Value_INR"] = (
        df["Gross_Lot_Value_INR"] * (1.0 - df["Spoilage_Pct"] / 100.0)
    ).round(2)

    # 7. Min-Max normalization [0, 1] for key numeric columns
    scale_map = {
        "Modal_Price_INR": "Price_Scaled",
        "Arrival_Qty_Qtl": "Qty_Scaled",
        "Spoilage_Pct": "Spoilage_Scaled",
    }
    for src_col, dst_col in scale_map.items():
        col_min = df[src_col].min()
        col_max = df[src_col].max()
        df[dst_col] = ((df[src_col] - col_min) / (col_max - col_min)).round(4)

    # Format Arrival_Date back to ISO string for clean CSV export
    df["Arrival_Date"] = df["Arrival_Date"].dt.strftime("%Y-%m-%d")

    df.to_csv(cleaned_path, index=False)
    return df


if __name__ == "__main__":
    cleaned_df = clean_agribusiness_data()
    print(f"Cleaned shape: {cleaned_df.shape}")
    print(f"Remaining nulls: {int(cleaned_df.isna().sum().sum())}")
