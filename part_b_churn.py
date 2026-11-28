"""part_b_churn.py -- Part B: churn prediction you can trust.

Run:  python part_b_churn.py
Reads  data/tataplay.db (built in Part A) through features.py
Writes outputs/churn_model.joblib and outputs/test_scores.csv

Order in which the data is used:
  1. split once into train (60%) / validation (20%) / test (20%)
  2. every imputer, scaler, encoder and grid search is fitted on TRAIN rows only
  3. models are compared and the alert threshold is chosen on VALIDATION rows only
  4. the TEST rows are used exactly once, at the very end, to report the final numbers
"""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import CATEGORICAL, FEATURES, LEAKY, NUMERIC, TARGET, load_model_table

COST_MISS, COST_OFFER = 1200, 300          # missed churner (lost revenue) / needless retention offer
OUT = "outputs"


def section(title):
    """Print a visible section header."""
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def make_preprocessor(numeric=NUMERIC, categorical=CATEGORICAL):
    """Median-impute + scale numeric columns; most-frequent-impute + one-hot encode categorical columns."""
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)])


def make_pipe(model, numeric=NUMERIC, categorical=CATEGORICAL):
    """Wrap a model in a Pipeline that contains its own (unfitted) preprocessor."""
    return Pipeline([("prep", make_preprocessor(numeric, categorical)), ("model", model)])


def churn_metrics(y_true, y_pred):
    """Accuracy, precision, recall and F1 of the churn class (1)."""
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0)}


def cost_of(y_true, proba, threshold):
    """Business cost of a threshold: 1,200 per missed churner + 300 per needless offer."""
    pred = (proba >= threshold).astype(int)
    fn = int(((pred == 0) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    return COST_MISS * fn + COST_OFFER * fp


def fmt(d):
    """Format a metrics dict with 3 decimals."""
    return " / ".join(f"{k} {v:.3f}" for k, v in d.items())


def main():
    """Run Part B tasks 1-7 in order."""
    os.makedirs(OUT, exist_ok=True)
    df = load_model_table()

    # ---------------------------------------------------------------- task 1
    section("TASK 1 - FRAMING: class balance")
    n1 = int(df[TARGET].sum())
    print(f"Churners: {n1} of {len(df)} ({n1 / len(df):.2%})")

    # ---------------------------------------------------------------- task 2
    section("TASK 2 - MODELLING TABLE, SPLIT, LEAKAGE")
    print("recency_days missing for", int(df["recency_days"].isna().sum()), "subscribers")
    print(f"{len(NUMERIC)} numeric + {len(CATEGORICAL)} categorical features")
    X, y = df[FEATURES + LEAKY + ["subscriber_id"]], df[TARGET]
    X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=42)
    for name, yy in [("train", y_train), ("validation", y_val), ("test", y_test)]:
        print(f"  {name:<11} {len(yy)} rows, {int(yy.sum())} churners")

    leak_pipe = make_pipe(RandomForestClassifier(n_estimators=100, random_state=42),
                          NUMERIC + ["next_cycle_recharge_inr"], CATEGORICAL + ["closure_request_logged"])
    leak_pipe.fit(X_train, y_train)
    clean_pipe = make_pipe(RandomForestClassifier(n_estimators=100, random_state=42))
    clean_pipe.fit(X_train[FEATURES], y_train)
    m_leak = churn_metrics(y_val, leak_pipe.predict(X_val))
    m_clean = churn_metrics(y_val, clean_pipe.predict(X_val[FEATURES]))
    print(f"With leakage    : accuracy {m_leak['accuracy']:.3f}  F1 {m_leak['f1']:.3f}")
    print(f"Without leakage : accuracy {m_clean['accuracy']:.3f}  F1 {m_clean['f1']:.3f}")

    # From here on, only the 16 honest features are used.
    X_train, X_val, X_test_f = X_train[FEATURES], X_val[FEATURES], X_test[FEATURES]

    # ---------------------------------------------------------------- task 3
    section("TASK 3 - PREPROCESSING FITTED ON TRAIN ONLY")
    prep = make_preprocessor().fit(X_train)
    Xt = prep.transform(X_train)
    num_pipe = prep.named_transformers_["num"]
    med_age = num_pipe.named_steps["impute"].statistics_[NUMERIC.index("age")]
    scaler_mean = num_pipe.named_steps["scale"].mean_[NUMERIC.index("tenure_months")]
    print("Output columns:", Xt.shape[1])
    print("Learned median age:", med_age)
    print(f"Scaler mean tenure (train): {scaler_mean:.2f}  vs full-data mean: {df['tenure_months'].mean():.2f}")
    print("Missing values after transform:", int(np.isnan(np.asarray(Xt.todense() if hasattr(Xt, 'todense') else Xt)).sum()))

    # ---------------------------------------------------------------- task 4
    section("TASK 4 - BASELINE, SIMPLE MODELS, OVERFITTING")
    base = churn_metrics(y_val, np.zeros(len(y_val), dtype=int))
    print(f"Majority baseline: accuracy {base['accuracy']:.3f}  F1 {base['f1']:.3f}")
    lr = make_pipe(LogisticRegression(max_iter=1000)).fit(X_train, y_train)
    print("LogisticRegression:", fmt(churn_metrics(y_val, lr.predict(X_val))))
    for name, mdl in [("DecisionTree (unrestricted)", DecisionTreeClassifier(random_state=42)),
                      ("RandomForest (default)", RandomForestClassifier(n_estimators=100, random_state=42))]:
        p = make_pipe(mdl).fit(X_train, y_train)
        print(f"{name}: train accuracy {accuracy_score(y_train, p.predict(X_train)):.3f}  "
              f"validation F1 {f1_score(y_val, p.predict(X_val)):.3f}")
    print("\nDecision-tree depth sweep:\n depth  train_acc  val_F1")
    for d in range(1, 11):
        p = make_pipe(DecisionTreeClassifier(max_depth=d, random_state=42)).fit(X_train, y_train)
        print(f"  {d:>3}    {accuracy_score(y_train, p.predict(X_train)):.3f}     {f1_score(y_val, p.predict(X_val)):.3f}")

    # ---------------------------------------------------------------- task 5
    section("TASK 5 - TUNING WITH 5-FOLD STRATIFIED CV (train rows only)")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    gs_lr = GridSearchCV(make_pipe(LogisticRegression(max_iter=1000)), {"model__C": [0.01, 0.1, 1, 10, 100]},
                         cv=cv, scoring="f1").fit(X_train, y_train)
    rf_grid = {"model__n_estimators": [50, 100, 150], "model__max_depth": [3, 4, 5, 6, 8],
               "model__max_features": [3, 4, 5]}
    gs_rf = GridSearchCV(make_pipe(RandomForestClassifier(random_state=42)), rf_grid,
                         cv=cv, scoring="f1").fit(X_train, y_train)
    n_comb = len(gs_rf.cv_results_["params"])
    print(f"RF grid: {n_comb} combinations x 5 folds = {n_comb * 5} fits")
    for name, gs in [("LogisticRegression", gs_lr), ("RandomForest", gs_rf)]:
        i = gs.best_index_
        print(f"{name}: best {gs.best_params_}  CV F1 {gs.cv_results_['mean_test_score'][i]:.3f} "
              f"(std {gs.cv_results_['std_test_score'][i]:.3f})")
    print("LR CV F1 per C:", dict(zip([0.01, 0.1, 1, 10, 100], np.round(gs_lr.cv_results_["mean_test_score"], 3))))

    # ---------------------------------------------------------------- task 6
    section("TASK 6 - COST-BASED THRESHOLD ON VALIDATION, THEN ONE TEST EVALUATION")
    thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)
    models = {"RandomForest": gs_rf.best_estimator_, "LogisticRegression": gs_lr.best_estimator_}
    chosen = {}
    print("threshold  " + "  ".join(f"{m:>20}" for m in models))
    curves = {m: [cost_of(y_val.values, mdl.predict_proba(X_val)[:, 1], t) for t in thresholds]
              for m, mdl in models.items()}
    for i, t in enumerate(thresholds):
        print(f"   {t:.2f}    " + "  ".join(f"{curves[m][i]:>20,}" for m in models))
    for m in models:
        j = int(np.argmin(curves[m]))
        chosen[m] = (float(thresholds[j]), curves[m][j])
        print(f"{m}: cheapest validation threshold {thresholds[j]:.2f}, cost INR {curves[m][j]:,}")

    print(f"\nReference policies on TEST: no action INR {COST_MISS * int(y_test.sum()):,}; "
          f"offer everybody INR {COST_OFFER * int((y_test == 0).sum()):,}")
    test_proba = {}
    for m, mdl in models.items():
        t = chosen[m][0]
        proba = mdl.predict_proba(X_test_f)[:, 1]
        test_proba[m] = proba
        pred = (proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        mt = churn_metrics(y_test, pred)
        print(f"{m} @ {t:.2f}: TN {tn} FP {fp} FN {fn} TP {tp} | precision {mt['precision']:.3f} "
              f"recall {mt['recall']:.3f} F1 {mt['f1']:.3f} | cost INR {cost_of(y_test.values, proba, t):,}")

    best_name = min(chosen, key=lambda m: chosen[m][1])        # chosen on VALIDATION cost, not on the test result
    best, best_t = models[best_name], chosen[best_name][0]
    test_cost = cost_of(y_test.values, test_proba[best_name], best_t)
    no_action = COST_MISS * int(y_test.sum())
    pred_best = (test_proba[best_name] >= best_t).astype(int)
    print(f"\nSelected model (lowest validation cost): {best_name} @ threshold {best_t:.2f}")
    print(f"Test cost INR {test_cost:,} = {test_cost / no_action:.0%} of no-action | "
          f"recall {recall_score(y_test, pred_best):.3f} | F1 {f1_score(y_test, pred_best):.3f}")

    # ---------------------------------------------------------------- task 7
    section("TASK 7 - EXPLAIN, PERSIST, SCORE")
    rf = gs_rf.best_estimator_
    imp = pd.Series(rf.named_steps["model"].feature_importances_,
                    index=rf.named_steps["prep"].get_feature_names_out()).sort_values(ascending=False)
    print("Top-5 random-forest importances:\n" + imp.head(5).round(3).to_string())
    lrm = gs_lr.best_estimator_
    coef = pd.Series(lrm.named_steps["model"].coef_[0], index=lrm.named_steps["prep"].get_feature_names_out())
    print("\nLogistic-regression coefficients (standardised numeric features):")
    for f in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m", "num__recency_days",
              "cat__auto_renew_No", "cat__payment_mode_Cash"]:
        print(f"  {f:<28} {coef[f]:+.3f}")

    path = os.path.join(OUT, "churn_model.joblib")
    joblib.dump(best, path)
    reloaded = joblib.load(path)
    same = np.array_equal(reloaded.predict_proba(X_test_f), best.predict_proba(X_test_f))
    print(f"\nSaved {path}; reloaded model reproduces the test probabilities exactly: {same}")
    meta = {"model": best_name, "threshold": best_t}
    joblib.dump(meta, os.path.join(OUT, "churn_model_meta.joblib"))

    scores = pd.DataFrame({"subscriber_id": X_test["subscriber_id"].values,
                           "churn_probability": reloaded.predict_proba(X_test_f)[:, 1],
                           "churned": y_test.values})
    scores.to_csv(os.path.join(OUT, "test_scores.csv"), index=False)
    print(f"Wrote outputs/test_scores.csv ({len(scores)} rows)")


if __name__ == "__main__":
    main()
