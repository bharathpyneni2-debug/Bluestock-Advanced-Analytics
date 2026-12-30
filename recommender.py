from pathlib import Path
import pandas as pd

DATA = (
    Path.home()
    / "Downloads"
    / "Bluestock_Day4_Project"
    / "data"
    / "raw"
)


def recommend_funds(risk_profile="moderate", top_n=5):

    performance = pd.read_csv(
        DATA / "07_scheme_performance.csv"
    )

    funds = pd.read_csv(
        DATA / "01_fund_master.csv"
    )

    performance["amfi_code"] = (
        performance["amfi_code"].astype(str).str.strip()
    )

    funds["amfi_code"] = (
        funds["amfi_code"].astype(str).str.strip()
    )

    df = performance.merge(
        funds[["amfi_code", "risk_category"]],
        on="amfi_code",
        how="left"
    )

    numeric_columns = [
        "sharpe_ratio",
        "return_3yr_pct",
        "std_dev_ann_pct"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    risk_groups = {
        "conservative": ["low"],
        "moderate": ["moderate"],
        "aggressive": [
            "moderately high",
            "high",
            "very high"
        ]
    }

    profile = risk_profile.strip().lower()

    if profile not in risk_groups:
        raise ValueError(
            "Choose conservative, moderate, or aggressive."
        )

    allowed_categories = risk_groups[profile]

    df["risk_category_clean"] = (
        df["risk_category"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    df = df[
        df["risk_category_clean"].isin(allowed_categories)
    ].copy()

    df = df.dropna(
        subset=[
            "sharpe_ratio",
            "return_3yr_pct",
            "std_dev_ann_pct"
        ]
    )

    # Exclude suspicious records where return equals Sharpe ratio
    df = df[
        (
            df["sharpe_ratio"] - df["return_3yr_pct"]
        ).abs() >= 0.000001
    ].copy()

    df = df.sort_values(
        "sharpe_ratio",
        ascending=False
    )

    columns = [
        "scheme_name",
        "category",
        "risk_category",
        "return_3yr_pct",
        "sharpe_ratio",
        "std_dev_ann_pct"
    ]

    return df[columns].head(top_n)


if __name__ == "__main__":

    print("\nCONSERVATIVE RECOMMENDATIONS")
    print(
        recommend_funds(
            "conservative", 5
        ).to_string(index=False)
    )

    print("\nMODERATE RECOMMENDATIONS")
    print(
        recommend_funds(
            "moderate", 5
        ).to_string(index=False)
    )

    print("\nAGGRESSIVE RECOMMENDATIONS")
    print(
        recommend_funds(
            "aggressive", 5
        ).to_string(index=False)
    )