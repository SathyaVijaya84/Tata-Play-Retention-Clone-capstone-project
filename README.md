# Tata Play Subscriber Retention & Support Copilot

## Overview

One internal tool, built in four connected Parts, that answers three questions the weekly retention review keeps asking:

| Part | Question it answers | Main files | Produces |
|---|---|---|---|
| **A** Data foundation | Can we trust the subscriber and recharge exports? | `part_a_data.py`, `sql/queries.sql` | `data/clean/*.csv`, `data/tataplay.db` |
| **B** Churn prediction | Who is about to cancel in April 2026? | `features.py`, `part_b_churn.py` | `outputs/churn_model.joblib`, `outputs/test_scores.csv` |
| **C** Segments & revenue at risk | Which kind of subscriber is it, and how much money is at stake? | `part_c_segments.py` | `outputs/segments.csv`, `outputs/retention_priority.csv` |
| **D** Support copilot | Can a language model classify tickets, extract fields, answer policy questions and write retention briefs safely? | `llm_client.py`, `part_d_llm.py`, `rag.py`, `part_d_rag.py`, `copilot.py` | `outputs/ticket_classification.csv`, `outputs/ticket_extractions.jsonl`, `outputs/rag_eval.csv`, `outputs/rag_chunk_size.csv`, `outputs/retention_briefs.jsonl` |

Every Part reads what the previous one wrote: Part B reads the Part A database, Part C reads Part B's test scores, and the Part D copilot reads the database (A), the saved model (B), the segments and priority list (C) and the policy retrieval (D).

All data is synthetic and fictional, produced by the supplied `generate_data.py`; all money is in INR. Every language-model call goes through the supplied offline `mock_llm.py` (no key, no account, no network). `generate_data.py` and `mock_llm.py` are committed unmodified.

**Environment used:** Python 3.11, pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1, joblib 1.6.0, pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9 (full list in `requirements.txt`). Embedding function: Chroma's built-in `ONNXMiniLM_L6_V2` (the all-MiniLM-L6-v2 model without PyTorch). Setting `EMBEDDING=st` switches to `SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")` (needs `pip install sentence-transformers`).

## Reproduce

From a clean clone, in the repository folder (Windows PowerShell shown; on macOS / Linux use `source .venv/bin/activate` in step 2). The first run of step 9 downloads the ~80 MB embedding model once (internet needed once, no key or account).

1. `python -m venv .venv`
2. `.venv\Scripts\activate`
3. `pip install -r requirements.txt`
4. `python generate_data.py`  → last line `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`
5. `python part_a_data.py`
6. `python part_b_churn.py`  (about 40 seconds: 250 model fits)
7. `python part_c_segments.py`
8. `python part_d_llm.py`
9. `python part_d_rag.py`
10. `python copilot.py`

Each script prints every number reported below. Optional live mode for the language model (never used in grading): set `LLM_MODE=live` and `LLM_API_KEY=<your key>` in the environment (keep the key in `.env`, which `.gitignore` excludes); `call_llm` then sends the same payload to `https://openrouter.ai/api/v1/chat/completions` with `requests.post`. The code contains no key.

---

## Part A

### Task 1 — set-up
Virtual environment, `requirements.txt` (from `pip freeze` in a clean venv that contains only the allowed libraries; `uvloop` carries a `sys_platform != "win32"` marker because it does not exist on Windows), `.gitignore` (lists `.env`, `.venv/`, `__pycache__/`). `python generate_data.py` prints exactly `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`.

### Task 2 — audit of the raw tables
`age` and `amount_inr` are read as text on purpose, so that impossible ages and amounts such as `INR 498` stay visible during the audit.

**subscribers.csv — 2,415 rows × 17 columns**

| column | dtype | missing | missing % |
|---|---|---|---|
| subscriber_id | str | 0 | 0.00 |
| city | str | 0 | 0.00 |
| plan_id | str | 0 | 0.00 |
| tenure_months | int64 | 0 | 0.00 |
| age | string | 99 | 4.10 |
| payment_mode | str | 116 | 4.80 |
| auto_renew | str | 0 | 0.00 |
| add_on_count | int64 | 0 | 0.00 |
| monthly_recharge_inr | int64 | 0 | 0.00 |
| hours_watched_per_week | float64 | 0 | 0.00 |
| hd_hours_per_week | float64 | 0 | 0.00 |
| sports_hours_per_week | float64 | 0 | 0.00 |
| channels_watched | int64 | 0 | 0.00 |
| support_calls_90d | int64 | 0 | 0.00 |
| closure_request_logged | str | 0 | 0.00 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |
| churned | int64 | 0 | 0.00 |

**recharges.csv — 13,055 rows × 6 columns:** recharge_id, subscriber_id, recharge_date, amount_inr, status, channel — all text, 0 missing values in every column.

| Audit figure | Value |
|---|---|
| subscribers rows / exact duplicate rows / distinct subscriber_id | 2,415 / 15 / 2,400 |
| blank age / age outside 10–100 | 99 / 6 |
| blank payment_mode | 116 |
| distinct raw city spellings | 22 |
| distinct raw auto_renew spellings | 6 (`N`, `No`, `Y`, `Yes`, `no`, `yes`) |
| blank next_cycle_recharge_inr | 516 |
| recharges rows / exact duplicate rows / distinct recharge_id | 13,055 / 60 / 12,995 |
| amount_inr values that are not plain numbers | 366 |
| distinct raw status spellings | 6 (`FAILED`, `SUCCESS`, `Success`, `failed`, `pending`, `success`) |
| recharge rows whose subscriber_id is not in subscribers.csv | 10 |

### Tasks 3 and 4 — cleaning rules and how much each changed

| # | Rule | Values / rows changed |
|---|---|---|
| 1 | Remove exact duplicate subscriber rows | 15 rows removed → 2,400 |
| 2 | City: trim spaces, ignore case, map Bangalore→Bengaluru, Bombay→Mumbai, Madras→Chennai, Calcutta→Kolkata, New Delhi→Delhi, Hyd→Hyderabad | 892 values changed → 7 cities |
| 3 | auto_renew: `Y`/`yes`→`Yes`, `N`/`no`→`No` | 695 values changed |
| 4 | Age outside 10–100 → missing (not filled) | 6 values |
| 5 | Remove exact duplicate recharge rows | 60 rows removed |
| 6 | Remove recharge rows whose subscriber does not exist | 10 rows removed → 12,985 |
| 7 | Lower-case status | 5,099 values changed |
| 8 | amount_inr to number; text such as `INR 498` rebuilt as that subscriber's monthly_recharge_inr | 364 amounts rebuilt (366 in the raw file; 2 of them were inside removed duplicate rows) |
| 9 | Parse recharge_date as a date | all 12,985 rows |
| 10 | plans.csv copied unchanged | 0 |

**Results after cleaning**

| Check | Value |
|---|---|
| City counts | Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156 |
| auto_renew | No 1,355 / Yes 1,045 |
| Missing values left (not filled) | age 104, payment_mode 114 |
| Churned subscribers | 514 of 2,400 (21.42%) |
| Recharge status | success 11,442, failed 1,422, pending 121 |
| Total successful recharge amount | INR 6,457,573 |

**No missing value was filled in Part A.** Filling (imputation) learns a number from the data, such as the median age. If it were done here, on all 2,400 rows, the test subscribers would help decide the filled values and the test score would be optimistic. So imputation happens inside the Part B pipeline, after the split, and learns from training rows only.

### Task 5 — SQLite and the four queries (`sql/queries.sql`, run from `part_a_data.py`)
The three clean tables are written to `data/tataplay.db` (tables `subscribers`, `recharges`, `plans`) with `DataFrame.to_sql`. Only successful recharges are used.

**Q1 — revenue by plan (INNER JOIN recharges → subscribers → plans)**

| plan_name | SUM amount (INR) | AVG amount (INR) | distinct subscribers |
|---|---|---|---|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

pandas `groupby` check for Premium: total 1,471,199 / average 860.35 / 339 subscribers — identical.

**Q2 — subscribers who never successfully recharged (LEFT JOIN … WHERE recharge key IS NULL):** 76 subscribers, of whom 68 have tenure_months = 0.
An INNER JOIN keeps only rows that have a match on both sides, so a subscriber with no successful recharge simply vanishes from the result without any error or warning. The LEFT JOIN keeps every subscriber and fills the missing recharge side with NULL, which is exactly what lets us find (and count) these 76 people. The `status = 'success'` filter sits inside the `ON` clause; putting it in `WHERE` would quietly turn the LEFT JOIN back into an INNER JOIN.

**Q3 — RANK(), DENSE_RANK() and ROW_NUMBER() per city**

| City | subscribers with RANK() = 1 | ROW_NUMBER() = 1 |
|---|---|---|
| Bengaluru | 10 | 1 |
| Chennai | 10 | 1 |
| Delhi | 5 | 1 |
| Hyderabad | 5 | 1 |
| Kolkata | 2 | 1 |
| Mumbai | 6 | 1 |
| Pune | 4 | 1 |

Kolkata, first four rows:

| subscriber_id | total (INR) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---|---|---|---|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For "the top spender per city" use `RANK() = 1` (or `DENSE_RANK() = 1`, which gives the same rows at rank 1), because it keeps every subscriber tied for the top. `ROW_NUMBER() = 1` silently drops tied spenders by an arbitrary tiebreak, which in Bengaluru would hide 9 of the 10 joint top spenders. (Beyond rank 1, `DENSE_RANK` and `RANK` differ, so for "the top 3 spending levels" DENSE_RANK is the one to use.)

**Q4 — running total for TP00010** (`SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id)`)

| recharge_id | date | amount | running total |
|---|---|---|---|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

5 rows; the running total ends at 2,490 (November 2025 was not a successful recharge).

---

## Part B

### Task 1 — framing

| Question | Answer |
|---|---|
| What decision does the prediction drive? | Whether to contact a subscriber with a retention offer before the April 2026 cycle. |
| Who acts, and what do they do differently? | The retention desk: they call flagged subscribers and make the offer the retention policy allows, instead of waiting for a closure request. |
| Exact target column | `churned` (1 = cancelled in April 2026). |
| Number, category or absent? | A category (binary classification: 1 / 0). |
| What does a wrong prediction cost? | Missing a churner (false negative): INR 1,200 of lost revenue. Offering a deal to someone who would have stayed (false positive): INR 300. A miss costs 4× a needless offer, so the alert threshold should be well below 0.5. |

Class balance: 514 of 2,400 churn (21.42%).

### Task 2 — modelling table, split and leakage
`features.py` computes three recharge features in SQL from the clean recharges as of 2026-03-31: `n_success_6m`, `n_failed_6m` (both 0 for subscribers with no recharge rows, via `COALESCE`) and `recency_days` (days from 2026-03-31 to the last successful recharge; missing for **76** subscribers). Features: 12 numeric (tenure_months, age, add_on_count, monthly_recharge_inr, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d, n_success_6m, n_failed_6m, recency_days) and 4 categorical (city, plan_id, payment_mode, auto_renew). The table keeps the clean file's row order, because `train_test_split` depends on it.

| Set | Rows | Churners | What it is for |
|---|---|---|---|
| Train | 1,440 | 308 | Fit models, imputers, scaler, encoder; run cross-validation. |
| Validation | 480 | 103 | Compare models and choose the alert threshold. |
| Test | 480 | 103 | Used once, at the very end, to report the final numbers of the already-chosen model and threshold. |

**Leakage.** By the data dictionary's *Known when* column, two columns do not exist on 2026-03-31: `closure_request_logged` (recorded while the subscriber is leaving, i.e. inside the label window) and `next_cycle_recharge_inr` (known only after the next cycle; blank for every leaver). Neither is ever a feature.

| Random forest (100 trees) on validation | Accuracy | Churn F1 |
|---|---|---|
| With the two leaky columns | 0.983 | 0.961 |
| Without them | 0.823 | 0.514 |

The leaky model looks brilliant only because it is reading the answer: a closure request is logged by people who are already leaving, and a blank next-cycle recharge means the person already left. On 31 March neither column exists for anyone, so this model could not even be run at prediction time, and in practice it would flag people only after they had gone — too late for any retention offer.

### Task 3 — preprocessing without leakage
One `ColumnTransformer`: numeric → `SimpleImputer(median)` → `StandardScaler`; categorical → `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown="ignore")`, fitted on training rows only and placed inside every model Pipeline.

| Item | Value |
|---|---|
| Output columns | 31 (12 numeric + 19 one-hot) |
| Median age learned by the imputer | 38.0 |
| Mean tenure learned by the scaler (train rows) | 22.65 |
| Mean tenure over all 2,400 rows | 22.46 |
| Missing values after transform | 0 (checked in code) |

The two means differ because the scaler only ever sees the 1,440 training rows; that is the point — the validation and test subscribers have no influence on the numbers the pipeline learns.

### Task 4 — baseline, simple models and overfitting (validation set)

| Model | Accuracy | Precision | Recall | Churn F1 | Train accuracy |
|---|---|---|---|---|---|
| Majority baseline (always "stays") | 0.785 | – | 0 | 0 | – |
| LogisticRegression(max_iter=1000) | 0.833 | 0.646 | 0.495 | 0.560 | – |
| DecisionTree (unrestricted) | – | – | – | 0.459 | 1.000 |
| RandomForest (100 trees, default) | – | – | – | 0.514 | 1.000 |

Decision-tree depth sweep:

| max_depth | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Train accuracy | 0.815 | 0.832 | 0.839 | 0.844 | 0.863 | 0.883 | 0.908 | 0.924 | 0.944 | 0.957 |
| Validation F1 | 0.434 | 0.413 | 0.408 | 0.422 | 0.529 | **0.545** | 0.488 | 0.489 | 0.468 | 0.440 |

Validation F1 peaks at depth 6 (0.545). Past that point training accuracy keeps climbing while validation F1 falls: the growing gap means the extra splits are memorising quirks of the 1,440 training rows rather than learning patterns that carry over to new subscribers. A tree is greedy — at each node it takes whichever split best separates the training rows right now and never revisits it — so without a depth limit it keeps splitting until every leaf is pure, fitting noise along the way.

### Task 5 — tuning with cross-validation
`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `GridSearchCV(scoring="f1")`, training rows only.

| Model | Grid | Combinations | Fits | Best parameters | Best CV F1 (mean ± std) |
|---|---|---|---|---|---|
| Logistic regression | C ∈ {0.01, 0.1, 1, 10, 100} | 5 | 25 | C = 100 | 0.507 ± 0.035 |
| Random forest | n_estimators {50,100,150} × max_depth {3,4,5,6,8} × max_features {3,4,5} | 45 | 225 | max_depth 8, max_features 5, n_estimators 100 | 0.439 ± 0.061 |

Logistic-regression CV F1 by C: 0.415 (0.01), 0.500 (0.1), 0.503 (1), 0.505 (10), 0.507 (100) — every C ≥ 0.1 is within 0.01 of the best.
Logistic regression is the more consistent model across folds (std 0.035 vs 0.061). That matters because a model whose score swings a lot between folds is likely to swing just as much next month on new subscribers, so its average score is a less reliable promise.

### Task 6 — alert threshold by cost, then one test evaluation
Cost of a threshold = 1,200 × missed churners + 300 × needless offers, computed on the **validation** set for thresholds 0.10 to 0.90.

| Threshold | 0.10 | 0.15 | 0.20 | 0.25 | **0.30** | 0.35 | 0.40 | 0.45 | 0.50 | 0.60 | 0.70 | 0.80 | 0.90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Random forest (INR) | 76,800 | 63,600 | 55,800 | 54,300 | **53,100** | 58,800 | 58,200 | 66,000 | 75,600 | 100,500 | 109,200 | 122,400 | 123,600 |
| Logistic regression (INR) | 65,400 | 61,200 | **56,400** | 60,600 | 61,500 | 62,400 | 63,900 | 66,600 | 72,300 | 79,500 | 85,800 | 91,800 | 109,200 |

Cheapest on validation: random forest **0.30 (INR 53,100)**; logistic regression **0.20 (INR 56,400)**. Then, only now, each model with its own threshold on the test set:

| Test set | TN | FP | FN | TP | Precision | Recall | F1 | Cost (INR) |
|---|---|---|---|---|---|---|---|---|
| Random forest @ 0.30 (**selected**) | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | 54,900 |
| Logistic regression @ 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |
| No action (nobody contacted) | | | | | | | | 123,600 |
| Offer everybody | | | | | | | | 113,100 |

**Selected model: the tuned random forest at threshold 0.30**, chosen because it has the lower *validation* cost (53,100 vs 56,400). On the test set logistic regression happens to be cheaper, but choosing on the test set would turn it into a second validation set and the reported number would no longer be an honest estimate, so the choice stands. The trade-off is explainability: logistic regression gives the retention desk a plain sign and size per factor ("each extra support call raises risk"), while the forest needs feature importances and is harder to explain for an individual subscriber. The two are close in cost and both are ranked by the same drivers (support calls, tenure, recency), so the forest's lower validation cost decides it, and the logistic-regression signs below are used to explain the drivers to the desk.

Bars for the selected model on test: cost INR 54,900 = **44% of the no-action cost** (bar ≤ 60% = INR 74,160 ✔), recall **0.718** (≥ 0.55 ✔), F1 **0.607** (≥ 0.50 ✔).

### Task 7 — explain, persist, score
**Five most important random-forest features** (`feature_importances_`, names from `get_feature_names_out()`):

| Feature | Importance | Business reading |
|---|---|---|
| num__support_calls_90d | 0.196 | Repeated calls to support are the strongest sign of an unhappy subscriber. |
| num__recency_days | 0.091 | The longer since the last successful recharge, the closer the subscriber is to lapsing. |
| num__tenure_months | 0.082 | New subscribers leave far more often than long-standing ones. |
| num__n_success_6m | 0.079 | Fewer successful recharges in six months means a weaker payment habit. |
| num__hd_hours_per_week | 0.067 | Heavy viewers (HD hours track total viewing) get more value and stay. |

**Logistic-regression coefficient signs** (standardised features):

| Feature | Coefficient | Reading |
|---|---|---|
| support_calls_90d | +1.075 | More support calls → higher churn risk. |
| tenure_months | −0.511 | Longer tenure → lower risk. |
| n_failed_6m | +0.211 | Failed recharges → higher risk (payment friction). |
| recency_days | +0.273 | Longer since last successful recharge → higher risk. |
| auto_renew = No | +0.289 | Without auto-renew, every cycle is a fresh decision to stay. |

The selected pipeline is saved with `joblib.dump` to `outputs/churn_model.joblib`; reloaded with `joblib.load`, it reproduces the original test probabilities exactly (`np.array_equal` → True). `outputs/test_scores.csv` has 480 rows with subscriber_id, churn_probability, churned.

**No imputer, scaler, encoder, grid search or threshold search saw a test row.** Order of use: (1) one split into train / validation / test; (2) all preprocessing and the two grid searches fitted on train only; (3) models compared and thresholds chosen on validation only; (4) the test set used once for the final table above and for `test_scores.csv`.

---

## Part C

### Task 1 — K-means on tenure, weekly hours and monthly recharge (standardised, all 2,400 subscribers)

| K | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| Inertia | 3728.2 | 2813.0 | 2193.9 | 1781.1 | 1502.5 | 1292.8 | 1191.4 |
| Silhouette | 0.420 | 0.346 | 0.340 | 0.343 | 0.344 | 0.364 | 0.336 |

**Chosen K = 4.** The elbow: inertia drops by 915 from K=2→3 and 619 from 3→4, then the gains shrink (412, 279, 210, 101). Silhouette is flat at 0.34 from K=3 to K=6, so it does not argue against 4, and K=4 gives four segments the business can act on (budget, family, premium bingers, newcomers), whereas K=3 merges the budget and family viewers.
Inertia (total squared distance to the nearest centroid) can only fall as K grows, because more centroids always let points sit closer to one — so K=8 always beats K=2 and inertia alone would always pick the largest K. K=2 has the best silhouette because splitting the data into "newer, lighter, cheaper" vs "long-standing, heavier, pricier" gives two well-separated halves, but two groups are too coarse to act on. Neither number decides K by itself: the elbow, the silhouette and whether the segments mean something to the business are read together.

### Task 2 — profiles, names and actions (K = 4; the cluster numbers are only labels with no order)

| segment_id | Name | Size | Mean tenure (months) | Mean weekly hours | Mean monthly recharge (INR) | Churn rate | Recommended action |
|---|---|---|---|---|---|---|---|
| 0 | Budget Light Viewers | 593 | 23.6 | 7.1 | 301 | 22.4% | Keep costs low: value packs and reminders before the recharge date, no upsell pressure. |
| 1 | Loyal Family Viewers | 543 | 34.2 | 22.2 | 560 | 13.4% | Upsell HD / add-on packs and family bundles; low churn, so offers can be modest. |
| 2 | **Premium** Bingers | 480 | 34.2 | 33.6 | 942 | 10.6% | Protect with priority service and early access to new sports / HD packs. |
| 3 | **At-Risk** Newcomers | 784 | 6.3 | 14.9 | 514 | 32.8% | Onboarding calls in the first 6 months and push auto-renew set-up. |

Premium = highest mean monthly recharge (segment 2); At-Risk = highest churn rate (segment 3). The churn label only describes the segments; it was never used to build them.

**New subscriber by hand** (tenure 4, 15 h/week, INR 520): scaled with the fitted scaler → (−1.206, −0.323, −0.143). Euclidean distance to each centroid: segment 0 = 1.708, segment 1 = 2.094, segment 2 = 3.117, **segment 3 = 0.153**. Nearest: segment 3, At-Risk Newcomers (next nearest 1.708). `kmeans.predict` also returns 3 — they agree. `outputs/segments.csv` holds all 2,400 subscribers with subscriber_id, segment_id, segment_name.

### Task 3 — collinearity and the spend model
**(a) Correlations of the viewing columns** — pairs with |r| > 0.9: hours–HD 0.979, hours–sports 0.947, hours–channels 0.938, HD–sports 0.927, HD–channels 0.921 (sports–channels 0.891 is just below the line).

**(b) Predicting next_cycle_recharge_inr** for the 1,886 subscribers who stayed (train 1,508 / test 378, `random_state=42`), each pipeline = StandardScaler + model, alpha by `GridSearchCV(cv=5, scoring="r2")`:

| Model | Best alpha | CV R² | Test R² | Test MAE (INR) | Test RMSE (INR) |
|---|---|---|---|---|---|
| LinearRegression | – | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.9941 | 0.9930 | 20.11 | 24.65 |

**(c) Lasso zero coefficients:** tenure_months, hours_watched_per_week and channels_watched are exactly 0 (Lasso keeps monthly_recharge_inr +269.6, hd_hours +31.0, sports_hours +23.9, support_calls −0.9).
Lasso's penalty charges for every unit of coefficient, so when two features carry the same information it is cheaper to put all the weight on one and set the other to exactly zero. Total hours is almost a copy of HD hours plus sports hours (r = 0.98 and 0.95), so once those two are in the model, hours and channels add nothing Lasso is willing to pay for — and tenure has no real effect on spend at all.

**(d) Stability over five 80% subsamples** (`X_train.sample(frac=0.8, random_state=k)`, k = 0…4), coefficient of hours_watched_per_week on standardised data:

| Pipeline | Coefficient in the five fits | Population std (ddof=0) | Sample std (ddof=1) |
|---|---|---|---|
| StandardScaler + LinearRegression | −5.73, −1.71, −4.84, −7.74, −4.73 | **1.95** | 2.17 |
| StandardScaler + Ridge(alpha=30) | 13.26, 15.55, 13.58, 13.02, 13.79 | **0.90** | 1.00 |

With strongly correlated features the data cannot tell the model how to split credit between them, so plain linear regression hands the weight around almost at random from one sample to the next (here it even gives hours a *negative* sign, which makes no business sense). Ridge shrinks the correlated coefficients towards sharing the weight, which halves the swings. The predictions are equally good either way (R² 0.993), so trust the model's predictions, but do not read an individual coefficient as "the effect of one more viewing hour" when its features are this correlated.

### Task 4 — revenue at risk
For the 480 Part B test subscribers: `revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr` (best Ridge pipeline, applied to every test subscriber including those who left). Top 15 → `outputs/retention_priority.csv`:

| subscriber_id | churn prob. | predicted next recharge (INR) | revenue at risk (INR) | segment | churned |
|---|---|---|---|---|---|
| TP00798 | 0.818 | 973.56 | 796.00 | Premium Bingers | 1 |
| TP02346 | 0.727 | 1,012.07 | 735.80 | Premium Bingers | 1 |
| TP02228 | 0.583 | 1,194.10 | 695.89 | Premium Bingers | 1 |
| TP00923 | 0.532 | 1,298.76 | 690.81 | Premium Bingers | 1 |
| TP00986 | 0.705 | 908.66 | 640.20 | At-Risk Newcomers | 1 |
| TP00453 | 0.576 | 1,037.07 | 597.15 | At-Risk Newcomers | 1 |
| TP00061 | 0.689 | 866.39 | 596.67 | At-Risk Newcomers | 1 |
| TP01620 | 0.653 | 893.39 | 583.63 | At-Risk Newcomers | 1 |
| TP00188 | 0.657 | 784.09 | 515.33 | Loyal Family Viewers | 1 |
| TP02317 | 0.443 | 1,116.05 | 494.27 | Premium Bingers | 1 |
| TP01548 | 0.366 | 1,320.75 | 483.71 | Premium Bingers | 0 |
| TP01015 | 0.402 | 1,195.13 | 480.60 | Premium Bingers | 0 |
| TP00834 | 0.651 | 726.82 | 473.37 | At-Risk Newcomers | 1 |
| TP00447 | 0.443 | 1,059.25 | 469.76 | At-Risk Newcomers | 0 |
| TP02113 | 0.745 | 621.59 | 463.35 | Loyal Family Viewers | 1 |

Sum of revenue at risk for these 15: **INR 8,716.53**; **12 of the 15 actually churned** (bar ≥ 9; base rate 21%). Across all 480 test subscribers the revenue at risk is INR 63,005.13.
This list is built from test-set subscribers whose April outcome is already known, so it illustrates the method; it is not a forward-looking evaluation.

---

## Part D

### Task 1 — a reliable client (`llm_client.py`)
`call_llm(messages, temperature=0.0, max_tokens=300)` builds the `Authorization: Bearer …` and `Content-Type` headers and the payload (model `openai/gpt-4o-mini`), calls `mock_llm.post(mock_llm.URL, …)` by default, returns the text only on HTTP 200, retries **only** on 429 (at most 3 retries, waiting `BASE_DELAY × 2**n` s before retry n, BASE_DELAY = 0.05), raises `LLMError` immediately for 400 / 401 / 404, and prints a note when `finish_reason` is `"length"`. **Live switch:** with `LLM_MODE=live` the same function uses `requests.post` against `https://openrouter.ai/api/v1/chat/completions` (override with `LLM_API_URL`) and reads the key from `LLM_API_KEY`; no key is ever in the code.

Demonstrations (`mock_llm.reset()` before each):

| Demo | Result |
|---|---|
| (a) no Authorization header / wrong URL | HTTP **401** / HTTP **404**, raised at once without retrying |
| (b) `max_tokens=3` | finish_reason **"length"**, text "I am" |
| (c) "What is my name?" alone | "I do not know your name." |
| (c) same question after resending "My name is Asha." and an assistant reply | "Your name is Asha." — the model has no memory; the client must resend the history |
| (d) 30 calls in a loop | **3** rate-limited responses recovered, **33** calls to `post` in total |

### Task 2 — prompt design and few-shot classification
Chain: `ChatPromptTemplate.from_messages([...]) | llm_from_prompt | StrOutputParser()`, where `llm_from_prompt` turns the prompt value's `.to_messages()` into role/content dicts and calls `call_llm`. 146 readable tickets (the four `...` tickets dropped), `mock_llm.reset()` before each run.

| Prompt | Valid labels | Correct | Accuracy | Rate limits recovered |
|---|---|---|---|---|
| Weak (`TICKET CLASSIFIER. Classify the ticket.`) | 0 / 146 | – | – | 18 |
| Strong zero-shot (role, task, the four labels, "only the label", no new labels) | 146 / 146 | 123 | 84.25% | 18 |
| Few-shot (strong + 13 `Ticket: … / Label: …` examples) | 146 / 146 | 142 | 97.26% | 18 |

The weak prompt never says "only the label", so the model answers in a sentence ("This looks like a cancellation ticket because…") — the right idea, but unusable by code. Results are in `outputs/ticket_classification.csv`.

The four tickets few-shot still gets wrong:

| ticket | true | predicted | text |
|---|---|---|---|
| T0041 | plan_change | billing | "…My last recharge went through fine, now I want to move to the Premium plan." |
| T0094 | cancellation | signal | "I want to cancel my subscription because the picture keeps freezing." |
| T0110 | signal | cancellation | "…I do not want to cancel, but there is no signal since last night." |
| T0136 | signal | cancellation | "…I do not want to cancel, but there is no signal since last night. Please help." |

All four mention **two intents**: the real request plus a second topic in passing (or even negated: "I do *not* want to cancel"). To fix them, add a line to the prompt that the label is the customer's main request, not a topic mentioned in passing or denied, and add a few mixed-intent examples labelled by their real intent to the few-shot set. In production, a ticket whose words point to two labels could also be sent for a second check or to a human.
Chain-of-thought (asking the model to reason step by step before the label) is worth its extra tokens when the answer needs several steps — long tickets, several issues, policy conditions to weigh. Here each ticket is one short sentence, few-shot already reaches 97%, and reasoning text would multiply the tokens on every one of thousands of tickets for very little gain.

### Task 3 — validated structured extraction
`TicketRecord`: subscriber_id `Optional[str]`, category `Literal["billing","signal","plan_change","cancellation","other"]`, urgency `int = Field(ge=1, le=5)`, wants_refund `bool`.

| Hand-made input | What Pydantic did |
|---|---|
| urgency = `"3"` (a string) | accepted and converted to the integer 3 |
| urgency = 9 | `ValidationError` on field `urgency`, type `less_than_equal` |
| category = `"refund"` | `ValidationError` on field `category`, type `literal_error` |

Chain: system message starting `TICKET EXTRACTOR` with `parser.get_format_instructions()` inserted via the prompt's `.partial()`, a human message that is exactly the ticket text, then `llm_from_prompt`, then `PydanticOutputParser(pydantic_object=TicketRecord)`. When parsing raises `OutputParserException`, the bad reply is appended as an assistant message plus a user message `VALIDATION ERROR: <error>`, up to 2 retries; a ticket that still fails is recorded as `manual_review` and the run carries on. All 150 tickets, file order, after `mock_llm.reset()` → `outputs/ticket_extractions.jsonl`.

| Outcome | Count |
|---|---|
| Valid on the first attempt | 118 |
| Valid after one retry | 28 |
| manual_review (the four unreadable `...` tickets) | 4 |
| First-attempt failures | 32 |
| …not valid JSON | 16 (12 wrapped in chatty prose with single quotes, 4 unreadable tickets) |
| …valid JSON that breaks the schema | 16 (6 with urgency 7, 10 with a category outside the list) |
| Rate-limited responses recovered | 23 |
| Valid records with wants_refund = true | 31 of 146 |
| Valid records with a null subscriber_id | 75 of 146 |

In production the `manual_review` tickets would go to a human queue with the original text and the error, under a service-level time limit; for unreadable tickets like these the agent would reply to the customer asking them to describe the problem again. They are never silently dropped or guessed.

### Task 4 — retrieval-augmented policy assistant (`rag.py`, `part_d_rag.py`)
Embedding function used: **Chroma's built-in `ONNXMiniLM_L6_V2`** (all-MiniLM-L6-v2 without PyTorch), in-memory `chromadb.Client()`, collection created with `metadata={"hnsw:space": "cosine"}`, similarity reported as 1 − cosine distance. Chunk ids `<file>::<n>`, metadata `{source, chunk}`.

**(a) Chunking.** `chunk_text(text, size=400, overlap=60)` starts chunks at 0, 340, 680, … and uses a start only while `start + overlap < len(text)`. Result: **13 chunks** — cancellation 2, plan change 3, recharge and refund 3, retention offers 3, technical support 2.

**(c) Retrieval on the 16 questions of `policy_eval.csv`**

| # | Question | Expected file | Top-1 file (embeddings) | Top-1 similarity | Keyword baseline |
|---|---|---|---|---|---|
| 1 | My top-up money was deducted… When will I get it back? | recharge_and_refund | recharge_and_refund ✔ | 0.637 | cancellation ✘ |
| 2 | I paid cash at a shop… How long does that take? | recharge_and_refund | recharge_and_refund ✔ | 0.575 | recharge_and_refund ✔ |
| 3 | I topped up the wrong customer ID… | recharge_and_refund | recharge_and_refund ✔ | 0.439 | recharge_and_refund ✔ |
| 4 | What happens if my automatic payment does not go through? | recharge_and_refund | recharge_and_refund ✔ | 0.453 | cancellation ✘ |
| 5 | Can I switch to a cheaper pack right away? | plan_change | plan_change ✔ | 0.492 | retention_offers ✘ |
| 6 | How many extra channel packs can I keep at once? | plan_change | plan_change ✔ | 0.407 | plan_change ✔ |
| 7 | What does it cost to get an HD capable box…? | plan_change | plan_change ✔ | 0.617 | plan_change ✔ |
| 8 | Which discount does a long-term subscriber who is likely to leave get? | retention_offers | retention_offers ✔ | 0.612 | retention_offers ✔ |
| 9 | Can a customer take two offers back to back? | retention_offers | retention_offers ✔ | 0.482 | retention_offers ✔ |
| 10 | My picture keeps breaking up and freezing… | technical_support | technical_support ✔ | 0.334 | technical_support ✔ |
| 11 | How soon does an engineer visit a Premium customer's home? | technical_support | technical_support ✔ | 0.540 | technical_support ✔ |
| 12 | What is the fee for not sending the set top box back…? | cancellation | cancellation ✔ | 0.576 | cancellation ✔ |
| 13 | Who won the cricket world cup final? | – (unanswerable) | recharge_and_refund | 0.069 | |
| 14 | Give me a recipe for paneer butter masala. | – | plan_change | −0.047 | |
| 15 | Does the company offer a student discount? | – | retention_offers | 0.295 | |
| 16 | Is international roaming available on the mobile app? | – | plan_change | 0.304 | |

| Summary | Value |
|---|---|
| Answerable questions with the correct file in the top 3 | **12 / 12** |
| Answerable questions with the correct top-1 file | **12 / 12** |
| Top-1 similarity, 12 answerable | **0.334 to 0.637** (mean 0.514) |
| Top-1 similarity, 4 unanswerable | **0.069, −0.047, 0.295, 0.304** |
| Keyword baseline (shared non-stop words, ties → alphabetical) top-1 correct | **9 / 12** |

The questions are worded the way customers talk ("top-up", "money deducted", "automatic payment", "cheaper pack") while the policies use company words ("recharge", "debited", "auto-renew", "downgrade"), so counting shared words misses them, whereas the embedding model places sentences with the same meaning close together even when they share no words. The unanswerable question closest to being mistaken for an answerable one is *"Is international roaming available on the mobile app?"* (0.304), followed by *"Does the company offer a student discount?"* (0.295): both sound like genuine subscriber questions about plans, apps and discounts, the same vocabulary the policies use — they simply ask about something no policy covers.

**(d) Calibrated threshold and grounding.** Lowest answerable similarity 0.334, highest unanswerable 0.304 → threshold = midpoint = **0.319** (saved to `outputs/rag_threshold.txt`). Honest margin: the window between the two ranges is only **0.030** wide (±0.015 around the threshold), so a different embedding build, a reworded question or one more policy file could easily push a borderline question to the wrong side; no result flipped on this build. `answer(question)` returns exactly *I don't have enough information to answer that.* without calling the model when the best similarity is below 0.319; otherwise it sends a `POLICY ASSISTANT` system message ("answer using only the context below … say you do not have enough information otherwise") and a user message `CONTEXT:` / three `[<file name>]`-labelled chunks / `QUESTION:` / the question, and returns the answer and its sources.

| Run (all 16 questions → `outputs/rag_eval.csv`) | Result |
|---|---|
| Grounded: answerable answers containing the expected fact | **12 / 12** |
| Grounded: unanswerable questions given the exact fallback sentence | **4 / 4** |
| Ungrounded prompt (`POLICY ASSISTANT. Answer the question.`, no threshold, no context) | every one of the 16 questions gets the same confident invention: *"As of my last update, this is usually processed within 3 working days and the fee is typically INR 500."* |

One grounded answer (cash refund, question 2) comes back as a fragment with stray line breaks because the chunk boundary cuts that sentence; it still contains "10 working days", which is what the evaluation checks. The ungrounded run shows why grounding matters: without context and an "only the context" rule, the model answers fluently and wrongly for every question, including the recipe and the cricket question.

**(e) Chunk size matters.** The collection rebuilt with size=200, overlap=30 (per-question detail in `outputs/rag_chunk_size.csv`):

| Setting | Chunks | Expected fact inside the top-3 chunks (12 answerable) | Grounded answers containing the fact |
|---|---|---|---|
| size 400, overlap 60 | 13 | **12 / 12** | **12 / 12** |
| size 200, overlap 30 | 25 (cancellation 4, plan change 5, recharge and refund 6, retention offers 5, technical support 5) | **11 / 12** | **8 / 12** |

What went wrong with the small chunks:

| Question | Expected fact | What happened with 200-character chunks |
|---|---|---|
| What happens if my automatic payment does not go through? | twice | The sentence about auto-renew retries was split from the words that match the question; the fact was not in the top 3, so the answer was the fallback. |
| I paid cash at a shop… How long? | 10 working days | Retrieved, but the boundary cut the sentence, so the answer stopped before "within 10 working days". |
| Can I switch to a cheaper pack right away? | next billing cycle | The best-matching piece was a sentence fragment from another chunk ("…ree add-on pack for 2 months"), not the downgrade rule. |
| Which discount does a long-term subscriber … get? | 15 percent | The sentence was cut after "eligibl…", and the answer picked up the next chunk's "instead of a discount". |

A 200-character chunk holds only one or two sentences, and with only 30 characters of overlap many sentences are cut in half, so the words that match the question and the fact that answers it end up in different chunks. Larger chunks keep a whole rule together with its context, so retrieval finds it and the answer contains it.

### Task 5 — the Retention Copilot (`copilot.py`)
`build_brief(subscriber_id)` for the 15 subscribers of `outputs/retention_priority.csv`: (i) reads tenure_months and n_failed_6m from `data/tataplay.db` with SQL through the same `features.build_model_table` used in Part B (SQL NULLs → NaN); (ii) takes churn_probability from the file, re-scores the subscriber with `outputs/churn_model.joblib` and **asserts they agree to 4 decimals** (all 15 do), then sets risk_band (High ≥ 0.40, Medium ≥ 0.20, else Low); (iii) reads the segment; (iv) retrieves the top-3 chunks for `retention offer for a {risk_band} risk subscriber with {tenure_months} months tenure and {n_failed} failed recharges`; (v) calls the model with a `RETENTION BRIEF` system message (one JSON object only, use only the policy context) and the exact `FACTS:` / `POLICY CONTEXT:` user message, integers cast with `int()`; (vi) validates with the Pydantic model `RetentionBrief` plus our own checks (returned subscriber_id and risk_band must equal what we sent; policy_source must be a real policy file), with the same parse-and-retry as task 3. Output: `outputs/retention_briefs.jsonl`.

| Result | Value |
|---|---|
| Briefs valid (Pydantic + consistency checks) on the first attempt | **15 / 15** |
| Re-scored probability equal to the file to 4 decimals | **15 / 15** |
| Briefs following the policy rule | **15 / 15** |
| Briefs whose policy_source is `retention_offers_policy.txt` | **15 / 15** |
| Per risk band | **High 14, Medium 1**, Low 0 |
| Auto-renew setup call and 7 day grace extension | 4 |
| Loyalty discount of 15 percent on the next three recharges | 4 |
| Free add-on pack for 2 months | 6 |
| No retention offer applies; keep monitoring the account | 1 |

On this build TP01015 has a churn probability of **0.4021**, just above the 0.40 High cut-off, so it is High (the brief's illustrative split is 13 High / 2 Medium with TP01015 at Medium); the counts above agree with our own probabilities and the rule.

**The rule, verified from `retention_offers_policy.txt`, against every brief**

| Condition (checked in this order) | Offer | Subscribers on our list |
|---|---|---|
| High and 3 or more failed recharges in six months | Auto-renew setup call + 7 day grace extension | TP00798, TP02346, TP00188, TP02113 |
| otherwise High and tenure ≥ 12 months | Loyalty discount of 15 percent on the next three recharges | TP02228, TP00923, TP02317, TP01015 |
| otherwise High (tenure < 12 months) | Free add-on pack for 2 months | TP00986, TP00453, TP00061, TP01620, TP00834, TP00447 |
| Medium or Low | No offer (offers are made only to High risk or closure requests) | TP01548 |

| subscriber | probability | band | tenure | failed 6m | segment | recommended action |
|---|---|---|---|---|---|---|
| TP00798 | 0.818 | High | 13 | 3 | Premium Bingers | auto-renew setup call + 7 day grace |
| TP02346 | 0.727 | High | 52 | 4 | Premium Bingers | auto-renew setup call + 7 day grace |
| TP02228 | 0.583 | High | 22 | 1 | Premium Bingers | 15 percent loyalty discount |
| TP00923 | 0.532 | High | 46 | 1 | Premium Bingers | 15 percent loyalty discount |
| TP00986 | 0.705 | High | 0 | 0 | At-Risk Newcomers | free add-on pack for 2 months |
| TP00453 | 0.576 | High | 6 | 1 | At-Risk Newcomers | free add-on pack for 2 months |
| TP00061 | 0.689 | High | 0 | 0 | At-Risk Newcomers | free add-on pack for 2 months |
| TP01620 | 0.653 | High | 5 | 1 | At-Risk Newcomers | free add-on pack for 2 months |
| TP00188 | 0.657 | High | 38 | 3 | Loyal Family Viewers | auto-renew setup call + 7 day grace |
| TP02317 | 0.443 | High | 34 | 2 | Premium Bingers | 15 percent loyalty discount |
| TP01548 | 0.366 | Medium | 34 | 2 | Premium Bingers | no retention offer applies |
| TP01015 | 0.402 | High | 16 | 2 | Premium Bingers | 15 percent loyalty discount |
| TP00834 | 0.651 | High | 10 | 2 | At-Risk Newcomers | free add-on pack for 2 months |
| TP00447 | 0.444 | High | 1 | 0 | At-Risk Newcomers | free add-on pack for 2 months |
| TP02113 | 0.745 | High | 50 | 3 | Loyal Family Viewers | auto-renew setup call + 7 day grace |

---

## Limitations and Next Steps

1. **Synthetic data.** Every subscriber, ticket and policy is generated by a script with known formulas, so the patterns are cleaner than real life (e.g. spend is almost exactly a linear function of viewing, R² 0.993). Real exports would need far more cleaning rules and would give lower scores.
2. **A single time window.** One observation window (Oct 2025–Mar 2026) and one label month (April 2026). The model has never been tested on a later month, so drift (new plans, prices, seasons such as cricket tournaments) is unmeasured. Next step: retrain monthly and check the model on the following month before trusting it.
3. **A deterministic mock instead of a real model.** The classifier, extractor, policy assistant and brief writer were all evaluated against `mock_llm.py`, which follows keyword rules. A real model would make different (and less predictable) mistakes; the client is ready for one (`LLM_MODE=live`), but its accuracy would have to be re-measured.
4. **The priority list is built from test-set subscribers** whose outcome is already known, so "12 of 15 churned" illustrates the method, not future performance. Also, some of those subscribers were in the Ridge spend model's training rows (the spend split is separate from the churn split). Next step: score the *current* subscriber base and measure the result a month later.
5. **Thin retrieval-threshold margin.** The gap between the weakest answerable (0.334) and the strongest unanswerable (0.304) similarity is only 0.030, so a different embedding build or a new question could fall on the wrong side. Next step: a larger question set, and a second check such as asking the model to confirm the context answers the question.
6. **Hard risk-band cut-off.** TP01015 sits at 0.402, right on the 0.40 High line; a tiny change in the model flips its offer. Bands with a "review" zone around the cut-off would be safer.
7. **Small, imbalanced data and modest scores.** With 1,440 training rows and churn F1 around 0.6, roughly half of the flagged subscribers would not have left. That is acceptable only because an offer costs 4× less than a miss; if offer costs rise, the threshold must be re-chosen.
