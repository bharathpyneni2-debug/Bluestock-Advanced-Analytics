from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json

# =====================================================
# BLUESTOCK ADVANCED ANALYTICS + RISK ANALYSIS
# =====================================================

BASE = Path.home() / "Downloads" / "Bluestock_Day4_Project" / "data"
RAW = BASE / "raw"
OUTPUT = Path(__file__).resolve().parent
OUTPUT.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("BLUESTOCK ADVANCED ANALYTICS")
print("=" * 60)

# 1. LOAD DATASETS
funds = pd.read_csv(RAW / "01_fund_master.csv")
nav = pd.read_csv(RAW / "02_nav_history.csv")
sip = pd.read_csv(RAW / "04_monthly_sip_inflows.csv")
performance = pd.read_csv(RAW / "07_scheme_performance.csv")
transactions = pd.read_csv(RAW / "08_investor_transactions.csv")
holdings = pd.read_csv(RAW / "09_portfolio_holdings.csv")

nav["date"] = pd.to_datetime(nav["date"], errors="coerce")
transactions["transaction_date"] = pd.to_datetime(
    transactions["transaction_date"], errors="coerce"
)
sip["month"] = pd.to_datetime(sip["month"], errors="coerce")

for df, col in [
    (nav, "nav"),
    (transactions, "amount_inr"),
    (holdings, "weight_pct"),
    (performance, "sharpe_ratio"),
]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

print("\nDatasets loaded successfully.")

# 2. EQUITY FUND IDENTIFICATION
equity_mask = (
    funds["category"].astype(str).str.contains("equity", case=False, na=False)
    | funds["sub_category"].astype(str).str.contains("equity", case=False, na=False)
)

equity_funds = funds.loc[equity_mask].copy()

if equity_funds.empty:
    print("Warning: No equity category matched. Checking portfolio holdings.")
    equity_funds = funds[
        funds["amfi_code"].isin(holdings["amfi_code"].unique())
    ].copy()

print("Equity funds identified:", len(equity_funds))

# =====================================================
# 3. HISTORICAL VAR AND CVAR
# =====================================================

nav = nav.dropna(subset=["amfi_code", "date", "nav"])
nav = nav[nav["nav"] > 0].sort_values(["amfi_code", "date"])

nav["daily_return"] = nav.groupby("amfi_code")["nav"].pct_change()
nav["loss"] = -nav["daily_return"]

risk_rows = []

for code, group in nav.groupby("amfi_code"):

    returns = group["daily_return"].dropna()
    losses = group["loss"].dropna()

    if len(returns) < 2:
        continue

    var95 = losses.quantile(0.95)
    cvar95 = losses[losses >= var95].mean()

    risk_rows.append({
        "amfi_code": code,
        "observations": len(returns),
        "VaR_95_daily_pct": var95 * 100,
        "CVaR_95_daily_pct": cvar95 * 100,
        "average_daily_return_pct": returns.mean() * 100,
        "annualized_volatility_pct": returns.std() * np.sqrt(252) * 100
    })

var_report = pd.DataFrame(risk_rows)

var_report = var_report.merge(
    funds[["amfi_code", "scheme_name", "category"]],
    on="amfi_code",
    how="left"
)

var_report = var_report.merge(
    equity_funds[["amfi_code"]].assign(is_equity=True),
    on="amfi_code",
    how="left"
)

var_report["is_equity"] = var_report["is_equity"].fillna(False)

var_report = var_report.sort_values(
    "VaR_95_daily_pct", ascending=False
)

var_report.to_csv(
    OUTPUT / "var_cvar_report.csv", index=False
)

print("\nVaR and CVaR report generated.")

# =====================================================
# 4. SECTOR HHI CONCENTRATION
# =====================================================

equity_holdings = holdings[
    holdings["amfi_code"].isin(equity_funds["amfi_code"])
].copy()

equity_holdings["weight_pct"] = pd.to_numeric(
    equity_holdings["weight_pct"], errors="coerce"
)

equity_holdings = equity_holdings.dropna(
    subset=["amfi_code", "sector", "weight_pct"]
)

hhi_rows = []

for code, group in equity_holdings.groupby("amfi_code"):

    sector_weights = group.groupby("sector")["weight_pct"].sum()

    total_weight = sector_weights.sum()

    if total_weight <= 0:
        continue

    normalized_weights = sector_weights / total_weight

    hhi = (normalized_weights ** 2).sum()

    hhi_rows.append({
        "amfi_code": code,
        "HHI": hhi,
        "HHI_10000_scale": hhi * 10000,
        "number_of_sectors": len(sector_weights),
        "largest_sector": sector_weights.idxmax(),
        "largest_sector_weight_pct":
            sector_weights.max() / total_weight * 100,
        "concentration_level":
            "High" if hhi >= 0.25
            else "Moderate" if hhi >= 0.15
            else "Low"
    })

hhi_report = pd.DataFrame(hhi_rows)

hhi_report = hhi_report.merge(
    funds[["amfi_code", "scheme_name"]],
    on="amfi_code",
    how="left"
)

hhi_report = hhi_report.sort_values("HHI", ascending=False)

hhi_report.to_csv(
    OUTPUT / "sector_hhi_report.csv", index=False
)

print("\nSector HHI report generated.")

# =====================================================
# 5. INVESTOR COHORT ANALYSIS
# =====================================================

transactions["amount_inr"] = pd.to_numeric(
    transactions["amount_inr"], errors="coerce"
)

transactions = transactions.dropna(
    subset=["amount_inr", "age_group"]
)

transactions["age_group"] = transactions["age_group"].astype(str)

cohort = (
    transactions.groupby("age_group")
    .agg(
        total_investment_inr=("amount_inr", "sum"),
        transaction_count=("amount_inr", "count"),
        unique_investors=("investor_id", "nunique")
    )
    .reset_index()
    .sort_values("total_investment_inr", ascending=False)
)

cohort["investment_share_pct"] = (
    cohort["total_investment_inr"]
    / cohort["total_investment_inr"].sum() * 100
)

cohort.to_csv(
    OUTPUT / "investor_cohort_report.csv", index=False
)

print("\nInvestor cohort report generated.")

# =====================================================
# 6. ADVANCED SIP ANALYSIS
# =====================================================

sip = sip.dropna(subset=["month", "sip_inflow_crore"])
sip = sip.sort_values("month")

for col in [
    "active_sip_accounts_crore",
    "new_sip_accounts_lakh",
    "sip_aum_lakh_crore",
    "yoy_growth_pct"
]:
    sip[col] = pd.to_numeric(sip[col], errors="coerce")

positive_months = (sip["sip_inflow_crore"] > 0).sum()
total_months = len(sip)

continuity_proxy = (
    positive_months / total_months * 100
    if total_months else np.nan
)

sip_growth = sip["sip_inflow_crore"].pct_change() * 100

sip_report = pd.DataFrame([{
    "total_months": total_months,
    "positive_inflow_months": positive_months,
    "positive_month_rate_pct": continuity_proxy,
    "average_monthly_inflow_crore": sip["sip_inflow_crore"].mean(),
    "latest_month_inflow_crore": sip["sip_inflow_crore"].iloc[-1],
    "average_monthly_growth_pct": sip_growth.mean(),
    "average_active_sip_accounts_crore": sip["active_sip_accounts_crore"].mean(),
    "latest_active_sip_accounts_crore": sip["active_sip_accounts_crore"].iloc[-1],
    "average_new_sip_accounts_lakh": sip["new_sip_accounts_lakh"].mean(),
    "average_sip_aum_lakh_crore": sip["sip_aum_lakh_crore"].mean(),
    "average_yoy_growth_pct": sip["yoy_growth_pct"].mean()
}])

sip_report.to_csv(
    OUTPUT / "sip_continuity_report.csv",
    index=False
)

print("\nAdvanced SIP analysis report generated.")
# =====================================================
# 7. ROLLING SHARPE RATIO - EQUITY FUNDS
# =====================================================

plt.figure(figsize=(14, 7))

rolling_results = []

# Analyse only identified equity funds
equity_nav = nav[
    nav["amfi_code"].isin(equity_funds["amfi_code"])
].copy()

for code, group in equity_nav.groupby("amfi_code"):

    group = group.sort_values("date").copy()
    returns = group["daily_return"]

    rolling_mean = returns.rolling(
        window=63, min_periods=63
    ).mean()

    rolling_std = returns.rolling(
        window=63, min_periods=63
    ).std()

    # Assumes zero risk-free rate
    rolling_sharpe = (
        rolling_mean / rolling_std.replace(0, np.nan)
    ) * np.sqrt(252)

    valid = rolling_sharpe.dropna()

    if valid.empty:
        continue

    latest = valid.iloc[-1]

    rolling_results.append({
        "amfi_code": code,
        "latest_rolling_sharpe": latest
    })

rolling_summary = pd.DataFrame(rolling_results)

if not rolling_summary.empty:

    rolling_summary = rolling_summary.replace(
        [np.inf, -np.inf], np.nan
    ).dropna(subset=["latest_rolling_sharpe"])

    rolling_summary = rolling_summary.sort_values(
        "latest_rolling_sharpe", ascending=False
    )

    top_codes = rolling_summary.head(8)["amfi_code"].tolist()

    for code in top_codes:

        group = equity_nav[
            equity_nav["amfi_code"] == code
        ].sort_values("date")

        returns = group["daily_return"]

        rolling_sharpe = (
            returns.rolling(63).mean()
            / returns.rolling(63).std().replace(0, np.nan)
        ) * np.sqrt(252)

        name = funds.loc[
            funds["amfi_code"] == code, "scheme_name"
        ]

        label = name.iloc[0] if not name.empty else str(code)

        plt.plot(
            group["date"],
            rolling_sharpe,
            label=label[:35]
        )

    plt.title(
        "63-Day Rolling Sharpe Ratio - Equity Funds"
    )
    plt.xlabel("Date")
    plt.ylabel("Annualized Rolling Sharpe Ratio")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)

else:
    plt.title("Insufficient data for Rolling Sharpe Analysis")

plt.tight_layout()

plt.savefig(
    OUTPUT / "rolling_sharpe_chart.png",
    dpi=300
)

plt.close()

rolling_summary.to_csv(
    OUTPUT / "rolling_sharpe_report.csv",
    index=False
)

print("\nEquity rolling Sharpe report and chart generated.")

# =====================================================
# 8. ADVANCED INSIGHTS
# =====================================================

insights = []

# Insight 1: Highest VaR
equity_risk = var_report[var_report["is_equity"]].dropna(
    subset=["VaR_95_daily_pct"]
)

if not equity_risk.empty:

    highest = equity_risk.iloc[0]

    insights.append(
        f"1. Highest VaR: {highest['scheme_name']} has the "
        f"highest historical daily 95% VaR at "
        f"{highest['VaR_95_daily_pct']:.4f}%. "
        "A larger value indicates higher historical downside risk."
    )
else:
    insights.append(
        "1. Highest VaR: No sufficient equity NAV risk observations "
        "were available."
    )

# Insight 2: Investor cohort
if not cohort.empty:

    top = cohort.iloc[0]

    insights.append(
        f"2. Investor cohort: The {top['age_group']} age group "
        f"contributes the highest transaction investment amount, "
        f"totalling Rs. {top['total_investment_inr']:,.2f}, "
        f"representing {top['investment_share_pct']:.2f}% "
        "of recorded transaction value."
    )
else:
    insights.append(
        "2. Investor cohort: No valid investor transaction records."
    )

# Insight 3: SIP continuity
insights.append(
    f"3. SIP continuity proxy: {continuity_proxy:.2f}% of observed "
    "months recorded positive SIP inflows. This is a monthly "
    "inflow consistency measure, not an account-level investor "
    "retention rate."
    if pd.notna(continuity_proxy)
    else "3. SIP continuity: Insufficient monthly SIP data."
)

# Insight 4: HHI
if not hhi_report.empty:

    top_hhi = hhi_report.iloc[0]

    insights.append(
        f"4. Sector concentration: {top_hhi['scheme_name']} has "
        f"the highest sector HHI of {top_hhi['HHI']:.4f}, "
        f"classified as {top_hhi['concentration_level']} "
        "using the stated thresholds. Higher HHI means greater "
        "concentration in fewer sectors."
    )
else:
    insights.append(
        "4. Sector concentration: No valid equity portfolio "
        "holdings were available for HHI calculation."
    )

# Insight 5: Sharpe
if not rolling_summary.empty:

    best = rolling_summary.sort_values(
        "latest_rolling_sharpe", ascending=False
    ).iloc[0]

    best_name = funds.loc[
        funds["amfi_code"] == best["amfi_code"], "scheme_name"
    ]

    name = best_name.iloc[0] if not best_name.empty else best["amfi_code"]

    insights.append(
        f"5. Risk-adjusted performance: {name} has the highest "
        f"latest 63-day rolling Sharpe ratio among funds with "
        f"sufficient data, at {best['latest_rolling_sharpe']:.4f}. "
        "This measures recent return relative to volatility."
    )
else:
    insights.append(
        "5. Risk-adjusted performance: Insufficient data to "
        "calculate rolling Sharpe ratios."
    )

# =====================================================
# 9. GENERATE RECOMMENDER.PY
# =====================================================

recommender_code = r'''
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
'''

(OUTPUT / "recommender.py").write_text(
    recommender_code, encoding="utf-8"
)

# =====================================================
# 10. GENERATE JUPYTER NOTEBOOK
# =====================================================

markdown = """
# Bluestock Advanced Analytics and Risk Analysis

## Objectives
1. Historical fund-level Value at Risk (VaR).
2. Conditional Value at Risk (CVaR).
3. Sector concentration using Herfindahl-Hirschman Index.
4. Investor cohort analysis.
5. SIP monthly inflow continuity proxy.
6. Rolling Sharpe ratio.
7. Advanced analytical insights.

## Methodology

- Historical daily NAV returns are used for VaR and CVaR.
- VaR is the 95th percentile of daily losses.
- CVaR is the average loss at or beyond the VaR threshold.
- Sector HHI is calculated using normalized sector weights:
  HHI = sum of squared sector portfolio shares.
- HHI ranges from 0 to 1 in this implementation.
- Rolling Sharpe uses a 63-observation window and annualization factor
  sqrt(252).
- SIP positive-month rate is an aggregate continuity proxy. It is not
  an account-level SIP retention calculation.

## Advanced Insights

""" + "\n\n".join(insights) + """

## Generated reports

- var_cvar_report.csv
- sector_hhi_report.csv
- investor_cohort_report.csv
- sip_continuity_report.csv
- rolling_sharpe_report.csv
- rolling_sharpe_chart.png

## Limitations

Historical risk estimates do not guarantee future performance.
Sector HHI depends on the available holdings and their reported weights.
Aggregate SIP data cannot establish whether individual investors
continued or discontinued their SIPs.
"""

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": markdown.splitlines(keepends=True)
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import pandas as pd\n",
            "from pathlib import Path\n",
            "folder = Path.cwd()\n",
            "var_report = pd.read_csv(folder / 'var_cvar_report.csv')\n",
            "hhi_report = pd.read_csv(folder / 'sector_hhi_report.csv')\n",
            "cohort = pd.read_csv(folder / 'investor_cohort_report.csv')\n",
            "sip_report = pd.read_csv(folder / 'sip_continuity_report.csv')\n",
            "rolling_report = pd.read_csv(folder / 'rolling_sharpe_report.csv')\n",
            "display(var_report.head(10))\n",
            "display(hhi_report.head(10))\n",
            "display(cohort)\n",
            "display(sip_report)\n",
            "display(rolling_report)\n",
        ]
    }
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

with open(
    OUTPUT / "Advanced_Analytics.ipynb",
    "w",
    encoding="utf-8"
) as f:
    json.dump(notebook, f, indent=2)

# =====================================================
# 11. FINAL STATUS
# =====================================================

print("\n" + "=" * 60)
print("ADVANCED ANALYTICS COMPLETED")
print("=" * 60)

for filename in [
    "Advanced_Analytics.ipynb",
    "var_cvar_report.csv",
    "recommender.py",
    "rolling_sharpe_chart.png",
    "rolling_sharpe_report.csv",
    "sector_hhi_report.csv",
    "investor_cohort_report.csv",
    "sip_continuity_report.csv"
]:
    path = OUTPUT / filename
    print(f"{filename}: {'CREATED' if path.exists() else 'NOT CREATED'}")
print("\nADVANCED INSIGHTS")
for insight in insights:
    print("\n" + insight)

print("\nOutput folder:", OUTPUT)