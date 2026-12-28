
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA = Path.home() / "Downloads" / "Bluestock_Day4_Project" / "data" / "raw"

def recommend_funds(risk_profile="moderate", top_n=5):

    performance = pd.read_csv(DATA / "07_scheme_performance.csv")
    funds = pd.read_csv(DATA / "01_fund_master.csv")

    df = performance.merge(
        funds[["amfi_code", "risk_category"]],
        on="amfi_code",
        how="left"
    )

    df["sharpe_ratio"] = pd.to_numeric(
        df["sharpe_ratio"], errors="coerce"
    )

    df["return_3yr_pct"] = pd.to_numeric(
        df["return_3yr_pct"], errors="coerce"
    )

    df["std_dev_ann_pct"] = pd.to_numeric(
        df["std_dev_ann_pct"], errors="coerce"
    )

    profile = risk_profile.lower()

    if profile == "conservative":
        df = df[df["risk_category"].astype(str).str.contains(
            "low|moderate", case=False, na=False
        )]
    elif profile == "aggressive":
        df = df[df["risk_category"].astype(str).str.contains(
            "high|very high", case=False, na=False
        )]

    df = df.dropna(subset=["sharpe_ratio", "return_3yr_pct"])

    df = df.sort_values(
        "sharpe_ratio", ascending=False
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
    print(recommend_funds("moderate", 5).to_string(index=False))
