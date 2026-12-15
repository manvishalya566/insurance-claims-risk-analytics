# Insurance Claims & Underwriting Risk Analytics

End-to-end analytics project on a **synthetic motor insurance portfolio** (20,000 policies, ~3,500 claims).
It answers three underwriting questions:

1. **Where are we losing money?** – loss ratio, frequency and severity by segment
2. **Who is risky?** – ML risk model (frequency × severity) that ranks policies into risk tiers
3. **Are we priced correctly?** – technical premium vs. charged premium, flagging under/over-priced policies

> All data is simulated (`src/generate_data.py`) – no real customer data.

## Project structure
```
├── run_all.py                 # one command: data -> analysis -> model
├── src/
│   ├── generate_data.py       # synthetic policies + claims
│   ├── analysis.py            # KPIs, segment tables, charts
│   └── model.py               # frequency/severity model, risk tiers, pricing adequacy
├── sql/underwriting_queries.sql   # 7 underwriting KPI queries
├── data/                      # policies.csv, claims.csv
└── outputs/{charts,tables}    # generated results
```

## How to run
```bash
pip install -r requirements.txt
python run_all.py
```

## Methodology
- **Portfolio KPIs:** loss ratio = incurred loss / earned premium; frequency = claims / policy-year; severity = loss / claims.
- **Frequency model:** HistGradientBoosting classifier for P(claim).
- **Severity model:** gradient boosting on log average claim size (claimants only) with Duan smearing bias correction.
- **Expected annual loss** = P(claim) × severity at 1.0 exposure.
- **Risk tiers:** quartiles of predicted loss ratio (expected loss ÷ premium charged).
- **Pricing adequacy:** technical premium = expected loss ÷ 65% target loss ratio; flag if charged premium is < 85% (underpriced) or > 115% (overpriced) of technical.

## Key results (seed = 42)
| Metric | Value |
|---|---|
| Portfolio loss ratio | **73.0%** (target 65%) |
| Claim frequency | 0.23 per policy-year |
| Average severity | ₹38,927 |
| Frequency model ROC-AUC (hold-out) | 0.60 |
| Hold-out loss ratio by tier | Low 58% → Medium 73% → High 73% → **Very High 97%** |
| Underpriced policies | 6,092 (30%) |

The tiers separate good and bad business clearly: the Very High tier runs ~97% loss ratio vs ~58% for Low,
so tightening rates/underwriting on the top tier is the main lever to bring the portfolio to target.
(AUC ≈ 0.6 is typical for claim-occurrence models – claims are mostly random; the value is in the ranking.)

## Charts
Loss ratio by age band / vehicle type / region / channel, monthly claims, lift chart, feature importance
and tier loss ratio are in `outputs/charts/`.

## Tech stack
Python · pandas · NumPy · scikit-learn · Matplotlib · SQL

## Possible extensions
Tweedie GLM benchmark, SHAP explanations, Streamlit dashboard, fraud-detection classifier on the claims table.
