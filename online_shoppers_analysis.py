from pathlib import Path

import pandas as pd


CSV_PATH = Path(r"C:\Users\mmahi\Downloads\Online_Shoppers_Project\online_shoppers_intention.csv")
OUTPUT_DIR = Path(r"C:\Users\mmahi\Downloads\Online_Shoppers_Project\analysis_outputs")


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    if path.stat().st_size <= 2:
        raise ValueError(
            f"The CSV exists but appears empty ({path.stat().st_size} bytes). "
            "Replace it with the real online_shoppers_intention.csv file first."
        )

    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Standard Online Shoppers Purchasing Intention dataset target.
    if "Revenue" in df.columns:
        df["Revenue"] = df["Revenue"].astype(bool)

    if "Weekend" in df.columns:
        df["Weekend"] = df["Weekend"].astype(bool)

    categorical_cols = [
        "Month",
        "VisitorType",
        "OperatingSystems",
        "Browser",
        "Region",
        "TrafficType",
    ]
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].astype("category")

    return df


def summarize_data_quality(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(df[col].dtype) for col in df.columns],
            "missing_values": [df[col].isna().sum() for col in df.columns],
            "missing_pct": [df[col].isna().mean() for col in df.columns],
            "unique_values": [df[col].nunique(dropna=True) for col in df.columns],
        }
    )


def conversion_by_dimension(df: pd.DataFrame, dimension: str) -> pd.DataFrame:
    grouped = (
        df.groupby(dimension, observed=False)
        .agg(
            sessions=("Revenue", "size"),
            purchases=("Revenue", "sum"),
            conversion_rate=("Revenue", "mean"),
            avg_page_value=("PageValues", "mean"),
            avg_bounce_rate=("BounceRates", "mean"),
            avg_exit_rate=("ExitRates", "mean"),
        )
        .reset_index()
        .sort_values("conversion_rate", ascending=False)
    )
    return grouped


def page_type_summary(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "Administrative",
        "Administrative_Duration",
        "Informational",
        "Informational_Duration",
        "ProductRelated",
        "ProductRelated_Duration",
        "BounceRates",
        "ExitRates",
        "PageValues",
        "SpecialDay",
    ]
    existing = [col for col in cols if col in df.columns]

    summary = (
        df.groupby("Revenue")
        .agg({col: "mean" for col in existing})
        .T.reset_index()
        .rename(columns={"index": "metric", False: "non_purchase_avg", True: "purchase_avg"})
    )
    summary["difference"] = summary["purchase_avg"] - summary["non_purchase_avg"]
    summary["pct_lift_vs_non_purchase"] = summary["difference"] / summary["non_purchase_avg"].replace(0, pd.NA)
    return summary.sort_values("difference", ascending=False)


def top_segments(df: pd.DataFrame) -> pd.DataFrame:
    segment_cols = [col for col in ["Month", "VisitorType", "Weekend", "TrafficType"] if col in df.columns]
    grouped = (
        df.groupby(segment_cols, observed=False)
        .agg(
            sessions=("Revenue", "size"),
            purchases=("Revenue", "sum"),
            conversion_rate=("Revenue", "mean"),
            avg_page_value=("PageValues", "mean"),
        )
        .reset_index()
    )
    return grouped[grouped["sessions"] >= 30].sort_values(
        ["conversion_rate", "purchases"], ascending=[False, False]
    )


def write_outputs(df: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data_quality = summarize_data_quality(df)
    visitor_type = conversion_by_dimension(df, "VisitorType")
    month = conversion_by_dimension(df, "Month")
    weekend = conversion_by_dimension(df, "Weekend")
    traffic_type = conversion_by_dimension(df, "TrafficType")
    behavior = page_type_summary(df)
    segments = top_segments(df)

    data_quality.to_csv(OUTPUT_DIR / "data_quality.csv", index=False)
    visitor_type.to_csv(OUTPUT_DIR / "conversion_by_visitor_type.csv", index=False)
    month.to_csv(OUTPUT_DIR / "conversion_by_month.csv", index=False)
    weekend.to_csv(OUTPUT_DIR / "conversion_by_weekend.csv", index=False)
    traffic_type.to_csv(OUTPUT_DIR / "conversion_by_traffic_type.csv", index=False)
    behavior.to_csv(OUTPUT_DIR / "purchase_vs_non_purchase_behavior.csv", index=False)
    segments.to_csv(OUTPUT_DIR / "top_purchase_segments.csv", index=False)

    overall_sessions = len(df)
    total_purchases = int(df["Revenue"].sum())
    conversion_rate = df["Revenue"].mean()

    best_month = month.iloc[0]
    best_visitor = visitor_type.iloc[0]
    best_traffic = traffic_type.iloc[0]

    summary = f"""# Online Shoppers Intention Analysis

## Overall KPIs
- Total sessions: {overall_sessions:,}
- Purchase sessions: {total_purchases:,}
- Overall conversion rate: {conversion_rate:.2%}

## Best-performing segments
- Best month by conversion rate: {best_month['Month']} ({best_month['conversion_rate']:.2%})
- Best visitor type by conversion rate: {best_visitor['VisitorType']} ({best_visitor['conversion_rate']:.2%})
- Best traffic type by conversion rate: {best_traffic['TrafficType']} ({best_traffic['conversion_rate']:.2%})

## Main behavior differences
The file `purchase_vs_non_purchase_behavior.csv` compares average page activity,
bounce rate, exit rate, page value, and special-day proximity for sessions that
converted versus sessions that did not.

## Note
This dataset supports shopper-intention and conversion analysis. It does not
contain order revenue, product cost, shipping cost, platform fees, ad spend, or
returns, so it cannot answer true profitability or ROAS questions by itself.
"""
    (OUTPUT_DIR / "summary.md").write_text(summary, encoding="utf-8")


def main() -> None:
    df = load_data(CSV_PATH)
    df = clean_data(df)

    required = {"Revenue", "PageValues", "BounceRates", "ExitRates", "VisitorType", "Month", "Weekend", "TrafficType"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {sorted(missing)}")

    write_outputs(df)
    print(f"Analysis complete. Files saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
