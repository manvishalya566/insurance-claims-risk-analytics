"""Portfolio KPIs and segment-level loss analysis."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_T, OUT_C = ROOT / "outputs/tables", ROOT / "outputs/charts"


def kpis(df):
    ep, loss = df.earned_premium.sum(), df.incurred_loss.sum()
    n_claims = df.claim_count.sum()
    return {
        "policies": len(df),
        "earned_premium": ep,
        "incurred_loss": loss,
        "loss_ratio_pct": 100 * loss / ep,
        "claim_frequency_per_policy_year": n_claims / df.exposure.sum(),
        "avg_claim_severity": loss / n_claims,
        "pct_policies_with_claim": 100 * (df.claim_count > 0).mean(),
    }


def segment(df, col):
    g = df.groupby(col, observed=True).agg(
        policies=("policy_id", "count"), exposure=("exposure", "sum"),
        claims=("claim_count", "sum"), earned_premium=("earned_premium", "sum"),
        incurred_loss=("incurred_loss", "sum"))
    g["frequency"] = g.claims / g.exposure
    g["severity"] = g.incurred_loss / g.claims
    g["loss_ratio_pct"] = 100 * g.incurred_loss / g.earned_premium
    return g.round(3)


def bar(g, title, fname):
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#c0392b" if v > 100 else "#e67e22" if v > 75 else "#27ae60"
              for v in g.loss_ratio_pct]
    ax.bar(g.index.astype(str), g.loss_ratio_pct, color=colors)
    ax.axhline(65, ls="--", c="grey", lw=1, label="Target 65%")
    ax.set_ylabel("Loss ratio (%)"); ax.set_title(title); ax.legend()
    plt.xticks(rotation=20); plt.tight_layout()
    fig.savefig(OUT_C / fname, dpi=130); plt.close(fig)


def run():
    OUT_T.mkdir(parents=True, exist_ok=True); OUT_C.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "data/policies.csv", parse_dates=["policy_start"])
    df["age_band"] = pd.cut(df.age, [17, 24, 34, 44, 54, 64, 100],
                            labels=["18-24", "25-34", "35-44", "45-54", "55-64", "65+"])
    df["veh_age_band"] = pd.cut(df.vehicle_age, [-1, 2, 5, 9, 20],
                                labels=["0-2", "3-5", "6-9", "10+"])
    k = kpis(df)
    pd.Series(k).round(2).to_csv(OUT_T / "portfolio_kpis.csv", header=["value"])
    print("PORTFOLIO KPIs"); [print(f"  {a}: {b:,.2f}") for a, b in k.items()]

    for col in ["age_band", "vehicle_type", "region", "channel",
                "prior_claims", "veh_age_band"]:
        g = segment(df, col); g.to_csv(OUT_T / f"segment_{col}.csv")
        bar(g, f"Loss ratio by {col}", f"loss_ratio_{col}.png")

    c = pd.read_csv(ROOT / "data/claims.csv", parse_dates=["claim_date"])
    m = c.set_index("claim_date").resample("MS").agg(
        claims=("claim_id", "count"), amount=("claim_amount", "sum"))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(m.index, m.claims, marker="o", c="#2980b9")
    ax.set_title("Monthly claim count"); ax.set_ylabel("Claims")
    plt.tight_layout(); fig.savefig(OUT_C / "monthly_claims.png", dpi=130); plt.close(fig)

    f = c.groupby("fraud_flag").claim_amount.agg(["count", "mean"]).round(0)
    f.to_csv(OUT_T / "fraud_vs_genuine.csv")
    print("\nFraud vs genuine claims:\n", f)


if __name__ == "__main__":
    run()
