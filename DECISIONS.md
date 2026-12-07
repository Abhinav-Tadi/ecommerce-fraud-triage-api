# Design Decisions Log

---

## Problem & Dataset
**Problem:** Predict whether a card-not-present e-commerce transaction is fraudulent, framed as flagging high-risk transactions for manual review rather than emitting a raw probability score.

**Dataset:** IEEE-CIS Fraud Detection (Kaggle, 2019), provided by Vesta Corporation.
Source: kaggle.com/c/ieee-fraud-detection
~590,540 labeled transactions, 431 raw features (400 numerical, 31 categorical), ~3.5% fraud rate. Two tables requiring a join — train_transaction and train_identity. Identity coverage is partial; not every transaction has a matching identity record.

**Why this dataset over ULB or PaySim:**
ULB's features are pre-PCA-transformed. Inputs are anonymous components, not real fields, which removes any meaningful feature engineering and makes a business-decision-style demo impossible. PaySim is synthetic — simulator output, not actual transactions. IEEE-CIS is real, messy (hundreds of sparse columns, a two-table join where 75.6% of rows have no identity match), and has interpretable fields (amount, product code, card network, device type, email domain). That's what makes a real demo possible.

**Why real-time, not batch:** A fraud/no-fraud decision is needed at transaction authorisation. Warm latency measured 278 ms and the one measured cold start was 7.0 s (single observations); a cold start that long would not be acceptable at authorisation time without provisioned concurrency.

---

## Evaluation Metric
*Logged before model training.*

**Primary:** PR-AUC (Precision-Recall Area Under Curve)
**Secondary:** F1 on the fraud class at the chosen operating threshold

**Why not accuracy:** At 3.5% fraud rate, predicting "not fraud" for every transaction scores 96.5% accuracy. The metric rewards ignoring the task entirely.

**Why PR-AUC over ROC-AUC:** ROC-AUC is optimistic under class imbalance — it counts true negatives, which are easy to get right when they're 96.5% of the data. PR-AUC focuses on the minority class and is more honest about what the model is actually doing.

**Why PR-AUC over a single F1:** F1 at a fixed threshold depends heavily on which threshold you pick. PR-AUC evaluates across all thresholds and gives a complete picture before committing to an operating point.

---

## EDA Findings

- Confirmed fraud rate: 3.499% (20,663 fraud / 569,877 legitimate out of 590,540)
- Identity coverage: 24.4% of transactions have identity records. 75.6% don't. This is the dominant inference-time case, not an edge case. The API treats missing identity fields as NaN.
- Total columns after join: 434
- Columns with any missing: 414
- Columns >50% missing: 214
- Columns >80% missing: 74

**D-column missingness as fraud signal:**
D6, D7, D12, D13, D14 (the five D columns with the highest overall missingness) are missing 22–27 percentage points less often in fraud than in legitimate transactions (D7 22.2, D13 23.4, D14 25.3, D6 25.9, D12 26.7; D12 is 63% missing for fraud vs 90% for legitimate). The D columns are described as time deltas, but Vesta did not publish exact definitions. One possible reading is that fraudsters generate sequences while legitimate one-off buyers often have no prior history; that was not tested. The difference shows missingness is associated with the label. No ablation was run to measure what dropping these columns would cost.

**Time-of-day fraud pattern:**
Fraud rate peaks in hour 7 of the dataset's 24-hour cycle (10.6%) and is lowest in hour 13 (2.3%), roughly a 4.6x swing. TransactionDT is an offset from an undisclosed reference point, so these hours are not confirmed local clock times and may mix time zones. An explanation such as attacks clustering while cardholders aren't watching their accounts is a guess, not a finding. hour_of_day and day_of_week_proxy were engineered from TransactionDT and kept as features.

**TransactionAmt:** Heavily right-skewed (min $0.251, mean $135, median $69, max $31,937). Fraud transactions have a higher median ($75) and mean ($149 vs $135). log1p transform applied.

**Feature importance — final model:**
V258 (24.7%), V201 (8.6%), V70 (3.7%), V122 (2.3%), V294 (2.1%). The importance check run during EDA excluded TransactionID and TransactionDT by construction, so it cannot show they were absent; the real guarantee is that both are dropped from the feature set in code. No other leakage test was run.

---

## Join Strategy

Left join on TransactionID — every transaction keeps its row; identity fields are NaN where no match exists.

Inner join was rejected because dropping identity-absent rows would bias the training set. The fraud rate by identity coverage was not checked in the notebook, so this rests on not wanting to assume the answer rather than on a measurement.

Inference-time implication: the API accepts requests where identity fields are absent and treats them as NaN. Missing identity features are not errors.

---

## Missing Value Strategy

No imputation. No sentinel filling (-999). No column dropping based on missingness rate. NaN passes directly to XGBoost.

XGBoost learns the optimal direction to route missing values at each split during training. Filling -999 treats missingness as a real numeric value and corrupts that. The D-column missingness differences (22–27 percentage points between fraud and legitimate) show that missingness is associated with the label. No ablation was run, so what dropping those columns would cost is not measured.

Exception: the logistic regression baseline can't handle NaN. Median imputation was applied inside a pipeline used only for the baseline — it is not reused at inference time.

---

## Class Imbalance Strategy

- Class ratio: 569,877 legitimate / 20,663 fraud = 27.58:1
- Approach: `scale_pos_weight=27.58` in XGBoost, computed from y_train only (not the full dataset — computing from the full dataset would be leakage)
- SMOTE was rejected: it adds complexity and can distort high-dimensional feature spaces. Class weighting reweights the loss without generating synthetic data. SMOTE was not tried, so this is a design choice, not a measured comparison.
- Threshold tuning applied post-training based on an assumed cost asymmetry (see Threshold Decision) — the operating threshold is not 0.5.

---

## TransactionAmt Transformation

log1p applied at both training time and inference time.

Raw distribution is heavily right-skewed (max $31,937). log1p handles zero-value transactions cleanly, unlike log. The transform is applied in scripts/preprocess.py and called identically at inference time. A transform applied only at training time is silent leakage in reverse — the model would run inference on a different scale than it was trained on.

---

## Categorical Encoding

pandas category codes (.astype('category').cat.codes), with -1 (the NaN code) replaced by NaN so XGBoost handles missing categoricals natively.

Columns encoded: the 30 string columns in the final feature set (31 before id_27 was pruned): ProductCD, card4, card6, P_emaildomain, R_emaildomain, M1–M9, DeviceType, DeviceInfo, and the string id_ columns (id_12, id_15, id_16, id_23, id_28 to id_31, id_33 to id_38).

One-hot encoding was rejected: email domains alone have hundreds of unique values. One-hot would explode dimensionality. The codes are fed to XGBoost as plain numbers (enable_categorical was not used), so their order is alphabetical and arbitrary. Trees can still split on them, but a native-categorical comparison was not run.

The integer-to-string mappings are saved as model/category_maps.json. Without this file, preprocess.py cannot replicate the same encoding on a single transaction at inference time — .cat.codes assigns integers based on the sorted unique values of the full dataset at that moment (01_eda encodes before the train/test split; the codes carry no label information), and that ordering only exists in memory during the notebook run.

---

## Categorical Encoding — Inference-Time Hardening (Pre-Deployment Audit)

Found during a pre-deployment audit, before anything shipped: `scripts/preprocess.py`'s categorical matching was exact-case with no type bridging. Fields accepted via the schema's `extra="allow"` (M1-M9, id_35-id_38, id_12/15/16/23/28/29/34, card4, card6, ProductCD, DeviceType, etc.) get zero type coercion from Pydantic — a caller sending `"id_35": true` (the natural JSON representation of a boolean) or `"card4": "Visa"` (natural capitalization) would silently resolve to NaN. Not an error — a quietly dropped feature, with no signal to the caller that anything went wrong.

Fix: a case-insensitive lookup table (`_CATEGORY_MAPS_CI`) built once at module load, with explicit Python `bool` → `"t"`/`"f"` bridging matching the string convention training actually used. Verified empirically — not assumed — that JSON `true`/`false` survives `TransactionInput.model_validate_json().model_dump()` as Python `bool` rather than `str`.

`DeviceInfo` excluded from case-insensitive matching (`_CASE_SENSITIVE_COLUMNS`): lowercasing its 1,786 raw values collapses 7 genuinely distinct pairs onto the same key (ALCATEL/Alcatel, DASH/Dash, ILIUM/Ilium, MI/Mi, Moto/moto, STELLAR/Stellar, Vivo/vivo — confirmed via a one-off diagnostic script against `category_maps.json`, not guessed at). No principled way to pick a winner within a colliding pair, so left exact-match, matching original pre-fix behavior. DeviceInfo is not in the top-20 feature importances — a real correctness gap, but not one that moves this model's numbers.

The collision guard (`RuntimeError` at import time if lowercasing changes any non-excluded column's unique-value count) is self-checking against future retrains: `tests/test_preprocess.py::test_only_known_column_has_case_collisions` re-derives the collision set from the live `category_maps.json` on every test run and fails loudly if it ever disagrees with the hardcoded exclusion set, rather than letting a future retrain silently invalidate an assumption baked in today.

Known, now-covered gap: the bool-bridge exists for case-insensitive columns and was also added to the case-sensitive path as a defensive measure — tries both "T"/"t" against whichever the actual mapping contains, rather than assuming a case convention for a column that doesn't exist yet. Covered by a synthetic, monkeypatch-based test, since no real column today exercises this combination directly.

---

## TransactionDT — Time Feature Engineering

TransactionDT is a seconds offset from an undisclosed Vesta reference point. Raw, it's a monotonically increasing index — not a useful feature. It's dropped from the feature set.

Engineered features retained:
- hour_of_day: (TransactionDT % 86400) / 3600
- day_of_week_proxy: (TransactionDT // 86400) % 7

Fraud rate in hour 7 of the cycle is 10.6% vs 2.3% in hour 13 (not confirmed local times). Dropping TransactionDT without looking at it was a mistake in the first notebook version. No ablation was run, so the model's actual gain from the two engineered features is unmeasured (hour_of_day is outside the top-20 importances).

---

## Model Selection

**Baseline (Logistic Regression):**
- PR-AUC: 0.4393
- Median imputation inside a sklearn Pipeline, used for the baseline only — not carried into the final model or API

**Final model (XGBoost):**
- PR-AUC: 0.8691, improvement of +0.4298 over baseline. Measured on a random 80/20 split whose test set was also the early-stopping eval set, so this is optimistic. The same pipeline scores 0.478 on a time-ordered split (see Time-Ordered Re-Evaluation). The baseline fed integer category codes to a linear model, so it is a weak baseline.
- Parameters: n_estimators=10000, max_depth=6, learning_rate=0.05, scale_pos_weight=27.58, subsample=0.8, colsample_bytree=0.8, early_stopping_rounds=200
- Best iteration: 9987/10000. Early stopping did not fire — the model hit the n_estimators ceiling. Gain over the final 200 trees was 0.00016 PR-AUC (measured on the same set used for early stopping). Treated as practically converged; that is a judgement, not a proof.
- 11 zero-importance features pruned before final training: V305, V107, V89, id_27, V88, V68, V65, V241, V41, V28, V14
- Final feature count: 422
- Model size: 41.3 MB (saved as model.ubj)

**Why XGBoost over LightGBM:** Not directly compared. XGBoost was chosen for its native NaN handling and mature Lambda deployment history. LightGBM would be the first thing to benchmark if training speed or model size became a problem.

**Why classical ML over deep learning:** Deep learning was not tried. Gradient-boosted trees are the standard strong choice for tabular data, keep the artifact small (41 MB) and need no GPU.

**Hyperparameter tuning:** Not run beyond the initial fixed parameters. Each RandomizedSearchCV trial would need a ~10,000-tree fit (not timed). Tuning was skipped for time, and because early stopping never fired the tree count itself is untuned.

**Train/test split:** Random stratified 80/20, not time-based, with no separate validation set: the test set drove early stopping and the threshold choice. Both make the reported numbers optimistic. The time-ordered re-evaluation below confirmed the concern: the same pipeline fell from 0.841 (clean random 60/20/20) to 0.478 (time-ordered). In production, time-based validation with a separate validation block would be mandatory.

---

## Time-Ordered Re-Evaluation (done after deployment)

Run in `notebooks/02_time_split_evaluation.ipynb` because the original evaluation (random split, test set doubling as early-stopping set and threshold-selection set) was likely optimistic. Numbers below are from that notebook run on the full IEEE-CIS data, with xgboost 3.4.1, scikit-learn 1.9.1 and pandas 3.1.2 (`notebooks/requirements-notebook.txt`). The first run was on Python 3.15; an end-to-end re-run on Python 3.12.16 reproduced every figure below.

**Protocol.** Rows sorted by TransactionDT and cut 60/20/20: train days 1-101 (354,324 rows, 3.38% fraud), validation days 101-141 (118,108 rows, 3.90%), test days 141-183 (118,108 rows, 3.44%). Same 422 features and the same hyperparameters as the deployed model, no tuning. Early stopping and the threshold use the validation block only; test is scored once. The same pipeline was also run on a random stratified 60/20/20 split as a control.

| Run | Test PR-AUC | Test ROC-AUC | Best / built trees |
|---|---|---|---|
| Original: random 80/20, test also used for early stopping and threshold | 0.8691 | not computed | 9,987 / 10,000 (early stopping did not fire) |
| Control: random 60/20/20 | 0.841 | 0.964 | 8,675 / 8,876 |
| Time-ordered 60/20/20 | 0.478 | 0.875 | 525 / 726 |

Chance level on the time-ordered test block is 0.034. The optimism gap between the two clean runs is 0.363. Part of the drop from 0.869 to 0.841 is removing test-set early stopping and part is training on 60% instead of 80% of the rows; this run cannot separate the two.

**Threshold does not transfer.** The threshold chosen for 85% recall on validation (0.278) gave 85.0% validation recall but 76.8% test recall at 13.5% test precision: 3,121 true positives, 19,973 false positives, 943 false negatives. About 20% of all test transactions would be flagged, roughly 6 false alarms per fraud caught. The 67% precision at 85% recall reported for the deployed threshold is a random-split figure.

**Baseline.** A one-hot logistic regression (rare levels grouped, numerics median-imputed and scaled, all fitted on the train block) scored 0.198 PR-AUC on the time-ordered test block (0.468 on validation; ROC-AUC 0.827), against 0.478 for XGBoost and a chance level of 0.034. An earlier run stopped at the 300-iteration limit and scored 0.195; with `max_iter=2000` it converged and the result barely moved, so non-convergence was not the explanation. The baseline drops sharply from validation to test (0.468 to 0.198, against 0.580 to 0.478 for XGBoost). It was not tuned, so it is a floor, not the best a linear model could do.

**A hypothesis, not a finding.** The random-split model kept improving for about 8,700 trees while the time-ordered model plateaued after about 500. That pattern is consistent with a random split rewarding memorisation of repeated cards or entities that a time split does not allow. This was not tested.

**What it does not show.** The deployed model itself (random 80/20, 10,000-tree ceiling) was not scored on future data. The time-ordered model was not tuned, so 0.478 is not a ceiling. Feature importance also differs: in the time-ordered model V258 is 12.9% and V201 3.1%, against 24.7% and 8.6% in the deployed model, so the "33% from two features" figure applies to the deployed model only. Probability calibration was not assessed.

---

## What the Model Gets Wrong

On the random-split test set (the original evaluation), at threshold 0.5, 984 fraud cases are missed out of 4,133 (23.8%). These error-analysis figures have not been repeated on the time-ordered split.

These are not mostly near-boundary cases. At threshold 0.5 the median model score for missed fraud is 0.038, well below even the 0.0957 operating threshold. Lowering the threshold does recover many of them (recall rises from 76% at 0.5 to 85% at 0.0957, at the cost of 1,420 extra false alarms: 312 → 1,732), but a core of cases scored near zero stays missed.

Missed fraud skews higher-value: median transaction amount for misses is $97 vs $67 for correctly caught fraud. The model disproportionately fails on larger transactions — the highest-cost failures in business terms.

Untested hypothesis: these transactions have unusual or sparse V-feature patterns not well-represented in training — either novel fraud patterns, or cases concentrated in product/identity segments with high missingness.

What I'd check next: compare C-column and V-column distributions for the false negative cohort against true positives, and look at whether they cluster in specific ProductCD values.

---

## Threshold Decision

- Operating threshold: 0.0957 (chosen on the test set: the point on the test PR curve nearest 85% recall, so the recall/precision below are in-sample for this choice and come from the random split). On the time-ordered re-evaluation, a threshold tuned for 85% recall on validation delivered 76.8% recall at 13.5% precision on the future block; see Time-Ordered Re-Evaluation
- Target recall: 85%
- Actual recall: 85.0%, actual precision: 67.0%
- False negatives: 620 / 4,133 on test set
- False positives: 1,732 / 113,975 on test set

I assumed a missed fraud costs the transaction value plus chargeback fees, and a false positive costs one manual review (roughly 5–15 minutes of analyst time). These figures are assumptions with no source, not measured costs. The direction (a miss costs more than a review) is safe; the specific 85% recall target is a judgement, not a derived optimum.

The recall/precision trade-off figures in this section come from the random-split test set, and the reasoning rests on the assumed (unsourced) cost asymmetry above.

F1-optimal was rejected: F1 maximisation treats false negatives and false positives as equal cost. They're not.

80% recall rejected: dropping to 80% would miss 207 more fraud cases to reduce false alarms from 1,732 to 660. That's roughly 5 review actions saved per fraud case abandoned. Not worth it.

90% recall rejected: precision drops to 39.1% and false alarms hit 5,795. The review queue becomes unworkable — the team spends the majority of its time on legitimate transactions.

---

## Architecture

- Inference: AWS Lambda (container image via ECR) + API Gateway HTTP API
- Model storage: baked into the container image. An S3 bucket holds a backup copy of the artifacts; nothing reads it at runtime.
- Logging: default Lambda logs in CloudWatch only. The DynamoDB prediction log was never built.
- Frontend: Streamlit on Streamlit Community Cloud (not AWS)

New AWS accounts start on a Free plan that closes the account after six months or when credits run out. This account was upgraded to a paid plan with a $1 budget alert. Lambda was chosen because it is pay-per-request and nothing runs between requests; cost at demo traffic is expected to be small but is not guaranteed to be zero, and no claim is made that the demo stays live indefinitely.

SageMaker was not used: more setup and cost than a model this small needs.

Cold starts are a known limitation — Lambda adds latency on the first request after an idle period. Acceptable for a portfolio demo. Provisioned concurrency would fix it in production. See "Lambda Cold Start" below for what this actually measured out to and how memory/timeout were sized against it.

The Streamlit frontend is hosted separately to remove all billing risk from the UI layer. It's a deliberate infrastructure decision.

---

## AWS Setup

- Region: us-east-1. Originally set to ap-south-2 (Hyderabad), which is an opt-in region — it was not enabled for this account. Switched to us-east-1.
- Billing alert: $1 monthly cost budget, 100% actual-spend alert, email configured before any resource was created

---

## Container Architecture & Base Image

Building for linux/arm64 — Docker Desktop on Apple Silicon defaults to the host architecture. This has one hard consequence at deployment: the Lambda function must be created with `--architectures arm64`. Lambda's default is x86_64. An arm64 image pushed to an x86_64 function deploys without error and fails at invoke time — not at deployment, at invocation. Easy to miss if you don't know to look for it.

Base image: switched from `public.ecr.aws/lambda/python:3.11` (Amazon Linux 2, glibc 2.26) to `public.ecr.aws/lambda/python:3.12` (Amazon Linux 2023, glibc 2.34). The 3.11 image produced an XGBoost glibc warning at every cold start — XGBoost's 2.1 release notes announced that, from 31 May 2025, only the glibc 2.28+ wheel would be distributed. The 3.12 image eliminates the warning. All pinned packages resolved as prebuilt aarch64 wheels on 3.12 with no source compilation needed.

**Addendum — the arm64 build had to become explicit, not implicit.** The paragraph above describes Docker Desktop defaulting to arm64 on Apple Silicon — correct, but silent. Made explicit with `docker build --platform linux/arm64 ...` on every build going forward: an implicit default only works as long as the build always runs on this exact machine. A future build on a different-architecture host — a teammate's Intel Mac, or an x86_64 GitHub Actions runner if CI/CD gets built — would silently produce an x86_64 image, push without error, and fail only at Lambda invoke time, not at build or push time.

**Addendum — Docker's default build output is incompatible with Lambda.** Since Buildx v0.10, `docker build` attaches a provenance attestation by default (opt-out, not opt-in), producing an OCI image index — a manifest list wrapping the real single-platform manifest plus a separate attestation manifest. Lambda only accepts a plain single-platform manifest and rejects the index outright at `create-function`, with an unsupported media-type error. This is a known, still-open issue (tracked publicly since January 2023), not a recent regression. Fixed with `--provenance=false --sbom=false` at build time — confirmed via `docker manifest inspect`, which shows `config` + `layers` directly, no `manifests` array wrapping them.

---

## Dependency Files

- `requirements.txt` is runtime-only: 9 pinned packages (fastapi, pydantic, scikit-learn, scipy, xgboost, joblib, pandas, numpy, mangum). The Dockerfile runs `pip install -r requirements.txt`, so anything added to this file ships inside the Lambda image.
- `requirements-dev.txt` starts with `-r requirements.txt` and adds matplotlib, seaborn, jupyterlab, uvicorn and pytest for notebooks, local serving and tests. Inheriting the runtime file keeps the runtime pins in one place.
- A single merged file was tried and reverted: it would have put a notebook server and plotting libraries into the Lambda image, and the 7.0 s cold-start measurement (10 s hard limit) was taken on the runtime-only image.
- Verified 2026-12-05 in a fresh Python 3.12 virtual environment: `pip install -r requirements-dev.txt` succeeded and `pytest tests/test_preprocess.py` passed (20 tests). Not verified: other Python versions, or a Docker build from the final files.
- `demo/requirements.txt` (streamlit, requests) is what the hosted demo installs; `demo/requirements-dev.txt` adds pytest. The demo has its own environment because streamlit 1.57 and later needs starlette 0.40 or newer while the pinned FastAPI 0.115.0 needs starlette below 0.39 (checked with a pip dry-run on Python 3.12). The demo tests were run in a fresh `demo/venv` on 2026-12-05 and passed.
- `notebooks/requirements-notebook.txt` pins the libraries notebook 02 was run with (numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, scipy 1.18.1, xgboost 3.4.1) and is deliberately separate from the API pins. With the API's xgboost 2.1.0 the notebook's validation evaluation ran at about 14.7 s per tree against 0.6 s per tree with no eval set, which would put the 8,876-tree random-split control fit alone at roughly 36 hours (8,876 × 14.7 s) instead of about 1.5 hours (8,876 × 0.6 s). The slowdown was independent of the evaluation metric (auc, logloss, aucpr), the dtype, DataFrame versus numpy input, memory layout and thread settings, and synthetic data of the same shape was fast. The cause was not found. It was measured on one Apple-silicon Mac, so treat it as one observation. Notebook 02 was run end-to-end in the notebook environment on Python 3.12.16.

---

## Model Serialization Format

Changed from joblib (pickle-based) to XGBoost's native `save_model()` / `load_model()`, saving as model.ubj (Universal Binary JSON).

joblib pickles the entire sklearn wrapper. XGBoost's own documentation warns against using pickle across versions — the artifact is tied to the exact XGBoost and sklearn versions at training time, and loading under different versions either produces a warning or, in worse cases, silently wrong behaviour. `.ubj` is XGBoost's recommended durable format and is also smaller than the pickle.

The explicit `iteration_range=(0, _BEST_ITERATION + 1)` in inference.py is unaffected by the format change — that guard lives in code.

---

## Mangum Local Test Event Format

Mangum 0.17.0 inspects the event structure to determine which handler to use. The v1 test payload format — `httpMethod` at the top level, no `requestContext` — doesn't match any recognized pattern and throws `RuntimeError: unable to infer a handler`.

The correct format for local container testing is HTTP API v2: `version: "2.0"` and `routeKey` at the top level, with the HTTP method nested inside `requestContext.http.method`. This matches the actual event format that API Gateway HTTP API sends in production — not a workaround, just the right format. A complete, reusable v2 event fixture is kept at `test-event.json`, built against the full documented shape (not just the fields one specific traceback happened to name) after an incomplete hand-built payload caused a `KeyError: 'sourceIp'` against a real Mangum parse.

This lesson had to be re-learned once, post-launch: a hand-built local invoke event for verifying the TransactionAmt fix (see below) recreated the exact same `KeyError: 'sourceIp'`, by reconstructing the event shape from memory instead of reusing the fixture. Confirmed the failure was purely in the test harness, not the app — Mangum's own request parsing throws before the FastAPI app ever runs. Going forward: copy `test-event.json` and swap only the `body` field for local invokes; never hand-build the event structure.

---

## Lambda Cold Start — Init Phase Ceiling & Sizing

Every Lambda function gets a hard, non-configurable 10-second window for its Init phase — independent of the function's configured timeout, and not something any setting can extend. If Init doesn't finish in that window, Lambda retries it, but folds the retry into the invocation itself, now counted against whatever timeout *is* configured.

At the initial 1024MB/30s configuration, this dependency stack — pandas, numpy, scipy, scikit-learn, xgboost, unmarshaling a ~41MB / ~10,000-tree model — didn't finish even on the retry: both the mandatory first attempt (10s) and the retry (30s) timed out, and the handler code was never reached.

Moved to 1769MB/60s. 1769MB is AWS's documented threshold for one full vCPU — chosen deliberately, not as a round-number guess, since Init here is CPU-bound unmarshaling and import work, not memory-bound (peak usage never exceeded ~450MB even at 1769MB allocated). In the one cold start measured after the change, Init completed inside the window (7.0 s, n=1, so no variance estimate and a margin of about 3 s to the 10 s ceiling); a subsequent invocation showed no timeout.

Actual numbers observed, not estimated: `Init Duration: 7005.82 ms` on a genuine cold start at 1769MB (versus timing out entirely at 1024MB/30s). Warm-invocation `Duration: 278.35 ms`.

Note: a local `docker run` test of the Lambda Runtime Interface Emulator will report `Memory Size: 3008 MB` in its REPORT line regardless of the function's real configured memory — that's Docker Desktop's default local resource grant to the emulator container, unrelated to the actual Lambda's 1769MB setting or billing. Don't mistake it for configuration drift.

---

## Deploy Scripting — zsh Colon-Modifier Gotcha

zsh applies history-style colon modifiers (`:l` lowercase, `:t` tail, `:u` uppercase, etc.) to a bare `$var` reference — no braces required — whenever the variable is immediately followed by a colon and a letter matching a real modifier. `$REPO:latest` parsed as `$REPO` plus the `:l` modifier plus literal trailing text `atest`, since `:l` is lowercase and "latest" starts with `l`. Both Docker and ECR accepted the resulting mangled tag name without complaint, so this failed silently rather than with a clear error the first two times it happened.

Fix: every variable reference in deploy commands now uses explicit braces (`${REPO}`, `${ACCOUNT_ID}`, etc.), which sidesteps the modifier-parsing behavior entirely per zsh's own documented exceptions list.

Separately: shell variables set with bare `VAR=value` (not `export`) don't survive into a new terminal tab or window, and `export`ed variables don't survive into a *different* session either — both bit this project during deployment. Fixed by persisting deploy variables in a gitignored `.env.deploy` file, sourced explicitly at the start of every session (`source .env.deploy`), with a verification echo immediately after, every time — not assumed.

---

## Frontend / Demo Design

**Hosting:** Streamlit Community Cloud, not Hugging Face Spaces — no reason to deviate from the original plan; keeps the frontend fully off AWS, so nothing about the UI layer can affect the AWS bill.

**Live demo:** https://ecommerce-fraud-triage-api-f47dpfknvoth67u5b8hcoy.streamlit.app/

**Why the guided form doesn't expose most of the model's 422 features:** V258 and V201 alone are 33.3% of the model's feature importance (24.7% + 8.6%), and neither is human-interpretable — Vesta never disclosed what they measure, and their value ranges aren't public. Exposing only the ~8 legible fields (amount, product code, card network/type, purchaser email domain, device type, hour-of-day, day-cycle-position) means every demo submission holds the two most decisive features constant at "missing." This is disclosed directly in the app's own UI copy, not hidden. The demo's threshold caption and its "Read this before you draw conclusions" panel also state that the 85% recall / 67% precision figures come from a random split, and quote the time-ordered result (about 77% recall at about 14% precision).

Confirmed empirically, not just argued theoretically: two presets built to look meaningfully different — "Everyday small purchase" ($42.50, gmail.com, visa debit, 2pm) and "Late-night higher-value order" ($480, anonymous.com, Discover credit, mobile, 3am) — scored 2.5e-7 and 1.35e-6 respectively against the 9.57% operating threshold. Both are effectively zero. The human-legible fields alone cannot move this model off a near-zero baseline, because the features doing the actual work are missing in both cases.

**Post-deployment stress test (live URL), escalating TransactionAmt from $89.99 to $400,000 (a 4,400-fold range, about 3.6 orders of magnitude: $89.99 → $906 → $40,080 → $400,000) while also varying product/network/email:** all four returned prediction=0, probabilities between 4.3e-8 and 9.85e-7. Back-calculating the model's underlying score from each probability (logit(p) ≈ ln(p) at this scale) shows the actual score moved by only ~3 units of log-odds across the whole test — the "orders of magnitude" swings in probability are mostly an artifact of viewing a nearly-flat score through an exponential transform, not evidence the visible fields are doing meaningful work. Multiple fields changed per test, not one at a time, so this confirms the aggregate effect stays tiny; it doesn't isolate any single field's individual contribution.

The $400,000 test is a distinct limitation from the missing-features one: training data topped out at $31,937, so this input is >12x beyond anything the model saw during training — whatever it returns there is extrapolation, not a validated prediction. (This same stress test is what surfaced the missing TransactionAmt lower-bound validation — see the dedicated section below.)

Corrected an earlier claim while reviewing this: hour_of_day, the stronger of the two time features kept in the demo, doesn't appear in the model's top-20 feature importances at all (cutoff: V317, 0.45%). Real marginal signal in raw EDA (4.6x fraud-rate swing), minor standalone contribution once the model has 400+ other features to draw on. Worth being precise about that distinction — "better than a very weak signal" isn't "a strong one."

**day_of_week_proxy included despite being weak** (3.15%-3.72% fraud rate range vs. hour-of-day's 4.6x swing): kept because a real transaction always has a computable value for it; defaulting it to missing in every demo submission would be less honest than including a low-signal control. The dataset doesn't disclose which proxy value maps to which real weekday, so the UI doesn't claim one either.

**TransactionDT is synthesized, not asked for directly:** it has no real calendar meaning (offset from an undisclosed Vesta reference point), so the UI exposes hour-of-day and day-cycle-position sliders and reconstructs TransactionDT = day_proxy * 86400 + hour * 3600 to reproduce the two engineered features the model was actually trained on.

**Raw JSON tab:** lets a technical visitor send the full 422-feature payload (extra="allow") directly, not just the curated guided fields — demonstrates the actual API contract for anyone who wants to see past the simplified form.

**Logic split into fraud_demo_logic.py, separate from streamlit_app.py — forced by a real bug, not a style choice.** Streamlit scripts execute their entire top-level body as a side effect of being imported (no `__main__` guard, by convention). An early test file imported `build_payload` directly from streamlit_app.py to unit-test it, which forced the whole UI script to execute once, bare, with no script-run context attached — and that corrupted Streamlit's internal form-tracking state for every subsequent `AppTest` run of the same file within the same process. Symptom: `StreamlitInvalidFormCallbackError` on a widget that was not textually inside any `st.form()`. Confirmed by direct A/B test — clean when nothing imports the script as a plain module first, broken the instant something does, regardless of where the widget actually sits in the layout. Fix: all logic with zero `st.*` calls (payload construction, presets, the network call, float parsing) moved to fraud_demo_logic.py, which is safe to import from anywhere including tests. streamlit_app.py imports from it and does nothing but render. Presets apply via a manual session_state check + `st.rerun()` rather than an `on_change` callback inside a form, to avoid depending on form-nesting conventions at all.

**A test that asserted "the network call fails" instead of mocking it was itself environment-dependent** — passed in a sandbox with no route to AWS, failed the moment it ran on a machine with real internet access, because the live endpoint actually worked and returned a real prediction (a success message) instead of an error. Fixed by mocking `fraud_demo_logic.call_predict` directly for each of the four response branches (flagged, passed, timeout, unexpected status) rather than asserting anything about what the network does. A separate, explicitly opt-in test (`RUN_LIVE_ENDPOINT_TEST=1 pytest ...`) hits the real deployed endpoint and is skipped by default in normal test runs, since it depends on live infrastructure rather than just this repo's code.

**Current status:** Deployed and live. 16 tests in demo/test_streamlit_app.py, all passing (15 always-on + 1 opt-in live-endpoint check). Confirmed working end-to-end four separate ways: automated tests against a mocked API, an automated test against the real live API, manual browser testing against the real live API, and a post-deployment stress test pushing inputs to extremes.

---

## TransactionAmt Lower-Bound Validation (Post-Launch Fix)

Found via manual stress-testing against the live, deployed demo — not a code review catch. Pushing TransactionAmt to -5000 was accepted by the API with no complaint.

**Fixed:** `app/schema.py` now declares `TransactionAmt: float = Field(gt=0)`. Two independent reasons, not one:
1. Numerical: `np.log1p(-1)` is exactly `-inf`, and `np.log1p(x)` for `x < -1` is `nan`. An unvalidated negative amount previously reached the model as a corrupted number instead of being rejected at the API boundary.
2. Business logic: the training data's observed minimum was $0.251 (see EDA Findings) — the model never saw a zero or negative amount, so nothing meaningful could come from scoring one regardless of the numerics. `Field(gt=0)` rejects 0 too, not just negatives.

7 new tests added to `tests/test_preprocess.py` (20 total, up from 13): the exact -1 boundary, zero, small positive, and regression checks confirming normal requests and the pre-existing missing-field validation are unaffected.

Verified three ways before considering this done: direct Pydantic construction, a full FastAPI `TestClient` round-trip, and the live deployed endpoint post-redeploy. `curl` against the real API with `TransactionAmt: -5000` returns `HTTP 422` with body `{"type":"greater_than","msg":"Input should be greater than 0","input":-5000,"ctx":{"gt":0.0}}`; `TransactionAmt: 150.0` still returns `HTTP 200` with a normal prediction (probability 1.34e-5), confirming the constraint didn't affect ordinary traffic.

Local container testing hit its own, separate, already-known issue on the way there — see the addendum in "Mangum Local Test Event Format" above.

---

## Monitoring

DynamoDB prediction logging is planned but not yet built. Each prediction will log: request UUID, input features, prediction, probability score, timestamp.

Automated drift detection is not built.

What I'd build next: a scheduled Lambda (EventBridge, weekly) that queries the last 7 days of DynamoDB logs, computes the distribution of key inputs (TransactionAmt, card type, device type), and compares against the training distribution using a KS test or Population Stability Index (PSI > 0.2 threshold). Alerts via SNS on significant shift or if the predicted fraud rate moves more than 2 standard deviations from the training baseline.

The reason it's not in v1 is time, not difficulty.

---

## Limitations

- **Optimistic original evaluation.** Random split; the test set was also the early-stopping eval set and the threshold-selection set. No separate validation block. Early stopping never fired.
- **Time-ordered result is much lower.** Time-ordered test PR-AUC 0.478 (chance 0.034) vs 0.841 for the same pipeline on a random split. The headline 0.8691 should not be read as expected performance on future transactions.
- **The deployed model is unmeasured on future data.** It is the random-split model, and its 0.0957 threshold and 67% precision at 85% recall come from that split. On the time-ordered block a validation-tuned 85%-recall threshold gave 76.8% recall at 13.5% precision.
- **Uncalibrated scores.** `scale_pos_weight` distorts the scale; the API's `probability` field is a score, and no calibration was assessed.
- **Unsourced cost assumptions** behind the 85% recall choice.
- **Weak, untuned baselines.** The original logistic regression used integer category codes (0.4393 on a random split). The one-hot version (converged at `max_iter=2000`) scores 0.198 on the time-ordered test block; it was not tuned, so it shows a floor rather than the best a linear model can do.
- **No hyperparameter tuning**, and none for the time-ordered setting.
- **Latency numbers are single observations** (cold start Init 7.0 s, warm 278 ms).
- **Dependency pins are verified on Python 3.12 only** (fresh-environment install plus the 20 API tests, 2026-12-05); no Docker build was run from the final files.
- **Notebook 02 and the API use different library versions.** The notebook ran on xgboost 3.4.1, scikit-learn 1.9.1 and pandas 3.1.2; the API pins xgboost 2.1.0, scikit-learn 1.5.0 and pandas 2.2.0. The time-ordered figures describe a model trained in the notebook environment, not the deployed one.
- **Demo coverage.** The demo form cannot set the two most important features, so it cannot show the model discriminating.