"""part_c_segments.py -- Part C: segments, a spend model with Ridge / Lasso, and revenue at risk.

Run:  python part_c_segments.py
Reads  data/clean/subscribers.csv (Part A) and outputs/test_scores.csv (Part B)
Writes outputs/segments.csv and outputs/retention_priority.csv
"""
import os

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

OUT = "outputs"
SEG_COLS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
SPEND_X = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
           "sports_hours_per_week", "channels_watched", "support_calls_90d"]
VIEWING = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
FINAL_K = 4
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]


def section(title):
    """Print a visible section header."""
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def name_segments(profile):
    """Give each cluster a business name and action from its profile (cluster numbers themselves carry no order)."""
    names = {}
    premium = profile["mean_monthly_recharge"].idxmax()
    at_risk = profile["churn_rate"].idxmax()
    names[premium] = ("Premium Bingers", "Protect with priority service and early access to new sports / HD packs.")
    names[at_risk] = ("At-Risk Newcomers", "Onboarding calls in the first 6 months and push auto-renew set-up.")
    rest = profile.drop(index=[premium, at_risk]).sort_values("mean_hours")
    low, high = rest.index[0], rest.index[-1]
    names[low] = ("Budget Light Viewers", "Keep costs low: value packs, reminders before recharge date, no upsell pressure.")
    names[high] = ("Loyal Family Viewers", "Upsell HD / add-on packs and family bundles; low churn so offers can be modest.")
    return names


def main():
    """Run Part C tasks 1-4 in order."""
    subs = pd.read_csv(os.path.join("data", "clean", "subscribers.csv"))

    # ---------------------------------------------------------------- task 1
    section("TASK 1 - K-MEANS: INERTIA AND SILHOUETTE FOR K = 2..8")
    scaler = StandardScaler().fit(subs[SEG_COLS])
    Z = scaler.transform(subs[SEG_COLS])
    print("  K   inertia   silhouette")
    for k in range(2, 9):
        km_k = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
        print(f"  {k}   {km_k.inertia_:8.1f}   {silhouette_score(Z, km_k.labels_):.3f}")
    print(f"Chosen K = {FINAL_K}")

    # ---------------------------------------------------------------- task 2
    section(f"TASK 2 - PROFILE, NAME AND ASSIGN (K = {FINAL_K})")
    km = KMeans(n_clusters=FINAL_K, n_init=10, random_state=42).fit(Z)
    subs["segment_id"] = km.labels_
    profile = subs.groupby("segment_id").agg(size=("subscriber_id", "size"),
                                             mean_tenure=("tenure_months", "mean"),
                                             mean_hours=("hours_watched_per_week", "mean"),
                                             mean_monthly_recharge=("monthly_recharge_inr", "mean"),
                                             churn_rate=("churned", "mean"))
    names = name_segments(profile)
    profile["segment_name"] = [names[i][0] for i in profile.index]
    profile["recommended_action"] = [names[i][1] for i in profile.index]
    with pd.option_context("display.max_colwidth", 200, "display.width", 250):
        print(profile.round(3).to_string())
    subs["segment_name"] = subs["segment_id"].map(lambda i: names[i][0])

    new = pd.DataFrame([[4, 15, 520]], columns=SEG_COLS)
    z_new = scaler.transform(new)[0]
    dist = np.sqrt(((km.cluster_centers_ - z_new) ** 2).sum(axis=1))          # Euclidean distance, by hand
    print("\nNew subscriber (tenure 4, 15 h/week, INR 520), scaled:", np.round(z_new, 3))
    for i, d in enumerate(dist):
        print(f"  distance to centroid {i} ({names[i][0]}): {d:.3f}")
    nearest = int(np.argmin(dist))
    print(f"Nearest by hand: {nearest} ({names[nearest][0]}) | kmeans.predict: {int(km.predict(z_new.reshape(1, -1))[0])}")
    subs[["subscriber_id", "segment_id", "segment_name"]].to_csv(os.path.join(OUT, "segments.csv"), index=False)
    print("Wrote outputs/segments.csv")

    # ---------------------------------------------------------------- task 3
    section("TASK 3a - CORRELATION OF THE VIEWING COLUMNS")
    corr = subs[VIEWING].corr()
    print(corr.round(3).to_string())
    print("Pairs with |r| > 0.9:")
    for i, a in enumerate(VIEWING):
        for b in VIEWING[i + 1:]:
            if abs(corr.loc[a, b]) > 0.9:
                print(f"  {a} - {b}: {corr.loc[a, b]:.3f}")

    section("TASK 3b - SPEND MODEL: LINEAR vs RIDGE vs LASSO (stayers only)")
    stay = subs[subs["churned"] == 0]
    X_tr, X_te, y_tr, y_te = train_test_split(stay[SPEND_X], stay["next_cycle_recharge_inr"],
                                              test_size=0.2, random_state=42)
    print(f"train {len(X_tr)} rows, test {len(X_te)} rows")
    fitted = {}
    for name, model in [("LinearRegression", LinearRegression()), ("Ridge", Ridge()),
                        ("Lasso", Lasso(max_iter=10000))]:
        pipe = Pipeline([("scale", StandardScaler()), ("model", model)])
        if name == "LinearRegression":
            alpha, cv_r2 = "-", cross_val_score(pipe, X_tr, y_tr, cv=5, scoring="r2").mean()
            pipe.fit(X_tr, y_tr)
        else:
            gs = GridSearchCV(pipe, {"model__alpha": ALPHAS}, cv=5, scoring="r2").fit(X_tr, y_tr)
            alpha, cv_r2, pipe = gs.best_params_["model__alpha"], gs.best_score_, gs.best_estimator_
        pred = pipe.predict(X_te)
        fitted[name] = pipe
        print(f"{name:<17} alpha {alpha!s:<6} CV R2 {cv_r2:.4f} | test R2 {r2_score(y_te, pred):.4f} "
              f"MAE {mean_absolute_error(y_te, pred):.2f} RMSE {np.sqrt(mean_squared_error(y_te, pred)):.2f}")

    section("TASK 3c - LASSO COEFFICIENTS")
    for name in fitted:
        coefs = pd.Series(fitted[name].named_steps["model"].coef_, index=SPEND_X)
        print(f"{name}: " + ", ".join(f"{k} {v:+.3f}" for k, v in coefs.items()))
    lasso_coef = pd.Series(fitted["Lasso"].named_steps["model"].coef_, index=SPEND_X)
    print("Exactly zero in Lasso:", list(lasso_coef[lasso_coef == 0].index))

    section("TASK 3d - COEFFICIENT STABILITY OVER FIVE 80% SUBSAMPLES")
    idx = SPEND_X.index("hours_watched_per_week")
    rows = {"LinearRegression": [], "Ridge(alpha=30)": []}
    for k in range(5):
        Xs = X_tr.sample(frac=0.8, random_state=k)
        ys = y_tr.loc[Xs.index]
        for name, model in [("LinearRegression", LinearRegression()), ("Ridge(alpha=30)", Ridge(alpha=30))]:
            p = Pipeline([("scale", StandardScaler()), ("model", model)]).fit(Xs, ys)
            rows[name].append(p.named_steps["model"].coef_[idx])
    for name, vals in rows.items():
        print(f"{name:<17} hours coef per fit {np.round(vals, 2)} | std ddof=0 {np.std(vals):.2f} | "
              f"ddof=1 {np.std(vals, ddof=1):.2f}")

    # ---------------------------------------------------------------- task 4
    section("TASK 4 - REVENUE AT RISK (Part B test subscribers)")
    scores = pd.read_csv(os.path.join(OUT, "test_scores.csv"))
    test = scores.merge(subs[["subscriber_id", "segment_name"] + SPEND_X], on="subscriber_id")
    test["predicted_next_recharge_inr"] = fitted["Ridge"].predict(test[SPEND_X])
    test["revenue_at_risk_inr"] = test["churn_probability"] * test["predicted_next_recharge_inr"]
    top = test.sort_values("revenue_at_risk_inr", ascending=False).head(15)
    cols = ["subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr",
            "segment_name", "churned"]
    top[cols].to_csv(os.path.join(OUT, "retention_priority.csv"), index=False)
    print(top[cols].round(3).to_string(index=False))
    print(f"\nSum of revenue at risk (top 15): INR {top['revenue_at_risk_inr'].sum():,.2f}")
    print(f"Actually churned: {int(top['churned'].sum())} of 15")
    print(f"Revenue at risk across all 480 test subscribers: INR {test['revenue_at_risk_inr'].sum():,.2f}")


if __name__ == "__main__":
    main()
