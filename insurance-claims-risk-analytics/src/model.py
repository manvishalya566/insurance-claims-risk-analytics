"""Two-part risk model (frequency x severity), risk tiers and pricing adequacy."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

ROOT = Path(__file__).resolve().parents[1]
CAT = ["gender", "region", "vehicle_type", "channel"]
NUM = ["age", "vehicle_age", "annual_km", "prior_claims", "ncb_pct",
       "sum_insured", "exposure"]
TARGET_LR = 0.65


def make_pipe(est):
    pre = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value",
                                unknown_value=-1), CAT)],
        remainder="passthrough")
    return Pipeline([("pre", pre), ("est", est)])


def run():
    out_t, out_c = ROOT / "outputs/tables", ROOT / "outputs/charts"
    df = pd.read_csv(ROOT / "data/policies.csv")
    X = df[CAT + NUM]
    df["has_claim"] = (df.claim_count > 0).astype(int)
    tr, te = train_test_split(df.index, test_size=0.25, random_state=7,
                              stratify=df.has_claim)

    # 1) frequency: P(at least one claim)
    freq = make_pipe(HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.06, max_iter=250, random_state=7))
    freq.fit(X.loc[tr], df.loc[tr, "has_claim"])
    p_te = freq.predict_proba(X.loc[te])[:, 1]
    auc = roc_auc_score(df.loc[te, "has_claim"], p_te)

    # 2) severity: average amount per claim, claimants only (log target)
    cl = df[df.claim_count > 0].copy()
    cl["avg_sev"] = cl.incurred_loss / cl.claim_count
    ctr, cte = cl.index.intersection(tr), cl.index.intersection(te)
    sev = make_pipe(HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.06, max_iter=200, random_state=7))
    sev.fit(X.loc[ctr], np.log(cl.loc[ctr, "avg_sev"]))
    # Duan smearing: corrects the downward bias of exp(log-prediction)
    smear = np.mean(np.exp(np.log(cl.loc[ctr, "avg_sev"]) - sev.predict(X.loc[ctr])))
    pred_sev = np.exp(sev.predict(X.loc[cte])) * smear
    mae = mean_absolute_error(cl.loc[cte, "avg_sev"], pred_sev)
    r2 = r2_score(np.log(cl.loc[cte, "avg_sev"]), np.log(pred_sev))

    # 3) expected annual loss at full-year exposure
    Xa = X.copy(); Xa["exposure"] = 1.0
    df["exp_annual_loss"] = freq.predict_proba(Xa)[:, 1] * np.exp(sev.predict(Xa)) * smear
    df["pred_loss_ratio"] = df.exp_annual_loss / df.annual_premium
    # tiers on expected loss *relative to premium charged* (what underwriters act on)
    df["tier"] = pd.qcut(df.pred_loss_ratio, 4,
                         labels=["Low", "Medium", "High", "Very High"])
    df["technical_premium"] = df.exp_annual_loss / TARGET_LR
    df["adequacy_ratio"] = df.annual_premium / df.technical_premium
    df["pricing_flag"] = pd.cut(df.adequacy_ratio, [0, 0.85, 1.15, 100],
                                labels=["Underpriced", "Adequate", "Overpriced"])

    te_df = df.loc[te]
    tier = te_df.groupby("tier", observed=True).agg(
        policies=("policy_id", "count"), earned_premium=("earned_premium", "sum"),
        incurred_loss=("incurred_loss", "sum"), claim_rate=("has_claim", "mean"))
    tier["actual_loss_ratio_pct"] = 100 * tier.incurred_loss / tier.earned_premium
    tier.round(3).to_csv(out_t / "model_risk_tiers_test.csv")

    pf = df.groupby("pricing_flag", observed=True).agg(
        policies=("policy_id", "count"), premium=("annual_premium", "sum"),
        technical=("technical_premium", "sum"))
    pf.round(0).to_csv(out_t / "pricing_adequacy.csv")
    df[["policy_id", "exp_annual_loss", "tier", "technical_premium",
        "annual_premium", "adequacy_ratio", "pricing_flag"]].round(2).to_csv(
        out_t / "policy_risk_scores.csv", index=False)

    # charts
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(tier.index.astype(str), tier.actual_loss_ratio_pct,
           color=["#27ae60", "#f1c40f", "#e67e22", "#c0392b"])
    ax.axhline(65, ls="--", c="grey"); ax.set_ylabel("Actual loss ratio (%)")
    ax.set_title("Hold-out loss ratio by model risk tier")
    plt.tight_layout(); fig.savefig(out_c / "model_tier_loss_ratio.png", dpi=130); plt.close(fig)

    te_df = te_df.assign(decile=pd.qcut(p_te, 10, labels=False, duplicates="drop"))
    d = te_df.groupby("decile").has_claim.mean()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(d.index + 1, d.values * 100, color="#2980b9")
    ax.axhline(te_df.has_claim.mean() * 100, ls="--", c="grey", label="Average")
    ax.set_xlabel("Predicted risk decile"); ax.set_ylabel("Actual claim rate (%)")
    ax.set_title("Lift chart (hold-out)"); ax.legend()
    plt.tight_layout(); fig.savefig(out_c / "lift_chart.png", dpi=130); plt.close(fig)

    imp = permutation_importance(freq, X.loc[te], df.loc[te, "has_claim"],
                                 scoring="roc_auc", n_repeats=5, random_state=7)
    s = pd.Series(imp.importances_mean, index=X.columns).sort_values()
    fig, ax = plt.subplots(figsize=(6, 4))
    s.plot.barh(ax=ax, color="#8e44ad"); ax.set_title("Frequency model: feature importance (AUC drop)")
    plt.tight_layout(); fig.savefig(out_c / "feature_importance.png", dpi=130); plt.close(fig)
    s.sort_values(ascending=False).round(4).to_csv(out_t / "feature_importance.csv", header=["auc_drop"])

    print(f"Frequency model  ROC-AUC (hold-out): {auc:.3f}")
    print(f"Severity model   MAE: {mae:,.0f}   R2(log): {r2:.3f}")
    print("\nHold-out loss ratio by tier:\n", tier.round(2))
    print("\nPricing adequacy:\n", pf.round(0))


if __name__ == "__main__":
    run()
