# Bluestock – Advanced Analytics and Risk Analysis

## Project Overview
This project performs advanced financial analytics and risk assessment on mutual fund datasets using Python.

## Objectives
- Calculate Value at Risk (VaR) and Conditional Value at Risk (CVaR).
- Measure sector concentration using HHI.
- Analyse investor cohorts by age group.
- Evaluate monthly SIP inflow consistency.
- Calculate rolling Sharpe ratios.
- Build a mutual fund recommender.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Jupyter Notebook
- VS Code

## Project Deliverables
- Advanced_Analytics.ipynb
- advanced_analytics.py
- var_cvar_report.csv
- sector_hhi_report.csv
- investor_cohort_report.csv
- sip_continuity_report.csv
- recommender.py
- rolling_sharpe_chart.png

## Limitations
Historical risk measures do not guarantee future performance. Aggregate SIP inflows cannot establish individual investor retention.

## Conclusion
This project demonstrates advanced data analytics, financial risk measurement, investor segmentation, portfolio concentration analysis, and mutual fund recommendations using Python.
Risk-Based Mutual Fund Recommender

The project includes a Python-based mutual fund recommendation module that ranks funds using their 3-year returns and Sharpe ratios.

Risk Profiles

- Conservative: Selects funds classified as Low risk.
- Moderate: Selects funds classified as Moderate risk.
- Aggressive: Selects funds classified as Moderately High, High, or Very High risk.

Data Quality Checks

- Removes records with missing recommendation metrics.
- Excludes three records where the 3-year return and Sharpe ratio are identical, flagging them as potentially suspicious.
- Rejects unsupported risk-profile inputs.

Methodology and Limitations

Recommendations are ranked by Sharpe ratio within each risk category. The exclusion rule is a data-quality heuristic, not proof of incorrect source data. This recommender is an analytical demonstration and does not provide personalized investment advice.