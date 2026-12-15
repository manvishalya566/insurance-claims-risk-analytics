"""Synthetic motor insurance portfolio (policies + claims).

All data is simulated, so the repo is safe to publish (no personal data).
"""
import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

BASE_SI = {"Hatchback": 450_000, "Sedan": 800_000, "SUV": 1_200_000,
           "Two-Wheeler": 90_000, "Commercial": 900_000}
VEH_RISK = {"Hatchback": 0.0, "Sedan": 0.0, "SUV": 0.10,
            "Two-Wheeler": 0.25, "Commercial": 0.35}
REGION_RISK = {"North": 0.10, "South": 0.0, "East": 0.05, "West": 0.15, "Central": -0.05}


def generate(n=20_000, seed=42):
    rng = np.random.default_rng(seed)

    p = pd.DataFrame({"policy_id": [f"POL{100000 + i}" for i in range(n)]})
    p["age"] = np.clip(rng.normal(38, 11, n), 18, 75).astype(int)
    p["gender"] = rng.choice(["M", "F"], n, p=[0.6, 0.4])
    p["region"] = rng.choice(list(REGION_RISK), n, p=[.25, .25, .15, .25, .10])
    p["vehicle_type"] = rng.choice(list(BASE_SI), n, p=[.30, .20, .20, .20, .10])
    p["vehicle_age"] = rng.integers(0, 15, n)
    p["annual_km"] = np.clip(rng.normal(12_000, 5_000, n), 2_000, 40_000).astype(int)
    p["prior_claims"] = rng.poisson(0.4, n)
    p["ncb_pct"] = np.where(p.prior_claims == 0,
                            rng.choice([20, 25, 35, 45, 50], n), 0)
    p["channel"] = rng.choice(["Agent", "Broker", "Online", "Bancassurance"], n,
                              p=[.40, .20, .30, .10])
    base = p.vehicle_type.map(BASE_SI)
    p["sum_insured"] = (base * 0.92 ** p.vehicle_age *
                        rng.lognormal(0, 0.15, n)).round(-2)
    p["policy_start"] = pd.to_datetime("2023-01-01") + pd.to_timedelta(
        rng.integers(0, 730, n), unit="D")
    p["exposure"] = rng.uniform(0.5, 1.0, n).round(3)  # policy-years earned

    # ---- true (hidden) claim frequency ----
    log_lam = (np.log(0.17)
               + np.where(p.age < 25, 0.45, np.where(p.age > 65, 0.20,
                          np.where(p.age.between(30, 55), -0.10, 0)))
               + p.vehicle_type.map(VEH_RISK) + p.region.map(REGION_RISK)
               + 0.25 * p.prior_claims
               + 0.5 * (p.annual_km - 12_000) / 20_000
               + 0.01 * p.vehicle_age - 0.004 * p.ncb_pct)
    lam = np.exp(log_lam)
    p["claim_count"] = rng.poisson(lam * p.exposure)

    # ---- tariff premium: simple rating table (imperfect on purpose) ----
    rate = (0.032 * p.vehicle_type.map({"Hatchback": 1, "Sedan": 1, "SUV": 1.1,
                                         "Two-Wheeler": 1.2, "Commercial": 1.3})
            * np.where(p.age < 25, 1.2, 1.0) * (1 - 0.5 * p.ncb_pct / 100)
            * rng.lognormal(0, 0.05, n))
    p["annual_premium"] = (p.sum_insured * rate).round(0)
    p["earned_premium"] = (p.annual_premium * p.exposure).round(0)

    # ---- claims table ----
    rows = []
    for idx in np.repeat(p.index.values, p.claim_count.values):
        r = p.loc[idx]
        fraud = rng.random() < (0.03 + 0.02 * min(r.prior_claims, 3))
        mean_sev = 0.08 * r.sum_insured + 8_000
        amt = rng.gamma(2.0, mean_sev / 2.0) * (1.5 if fraud else 1.0)
        days = int(rng.integers(0, max(int(365 * r.exposure), 1)))
        rows.append((r.policy_id, r.policy_start + pd.Timedelta(days=days),
                     round(float(min(amt, r.sum_insured)), 0), int(fraud)))
    c = pd.DataFrame(rows, columns=["policy_id", "claim_date",
                                    "claim_amount", "fraud_flag"])
    c.insert(0, "claim_id", [f"CLM{500000 + i}" for i in range(len(c))])

    agg = c.groupby("policy_id").claim_amount.sum()
    p["incurred_loss"] = p.policy_id.map(agg).fillna(0)
    return p, c


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    pol, clm = generate()
    pol.to_csv(DATA_DIR / "policies.csv", index=False)
    clm.to_csv(DATA_DIR / "claims.csv", index=False)
    print(f"policies: {len(pol):,}  claims: {len(clm):,}")
