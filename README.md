# E-Commerce Fraud Triage API

## Live Demo

**[Try it live](https://ecommerce-fraud-triage-api-f47dpfknvoth67u5b8hcoy.streamlit.app/)** — calls a real XGBoost model deployed on AWS Lambda behind API Gateway. No local model, no mock data.

## What This Is

A real-time fraud-triage API for card-not-present e-commerce transactions, trained on the IEEE-CIS Fraud Detection dataset (~590,540 transactions, 3.5% fraud rate, Vesta Corporation via Kaggle). An XGBoost classifier (422 features) scores each transaction and flags it for manual review rather than returning a bare model score. It is packaged as a Dockerized FastAPI service running on AWS Lambda behind API Gateway; the Streamlit frontend is hosted separately on Streamlit Community Cloud to keep the entire UI layer off AWS billing.

**How well does it work? Read this before quoting any number.**

- **Time-ordered holdout (the honest figure): PR-AUC 0.478** (chance level 0.034, ROC-AUC 0.875). Train on the earliest 60% of days, tune on the next 20%, score the latest 20% once.
- **Random split, same pipeline: PR-AUC 0.841.** The original random 80/20 evaluation reported 0.8691, but its test set also chose the early-stopping point and the operating threshold.
- **The deployed model and its 0.0957 threshold (~85% recall / 67% precision on the random split) come from that original random-split run** and have not been scored on a future holdout. On the time-ordered split, a validation-tuned 85%-recall threshold gave 76.8% recall at 13.5% precision.
- The 85% recall target is a judgement based on an assumed cost asymmetry (a missed fraud costs more than one manual review), not a measured one. See [Limitations](#limitations).

Live API endpoint: `https://8456ksu3u8.execute-api.us-east-1.amazonaws.com/predict`. See "Test the Live Endpoint" below for copy-pasteable examples, including deliberately malformed and invalid requests.

---

## Architecture

```mermaid
flowchart LR
    A["Streamlit Demo\n(Streamlit Community Cloud)"] -->|HTTPS POST| B["API Gateway\nHTTP API"]
    B --> C["Lambda - Docker container"]
    C --> D["XGBoost model\nmodel.ubj"]
    C --> E["CloudWatch Logs (default Lambda logs)"]
    C -.->|planned, not yet built| F["DynamoDB - prediction log"]
    G["S3 bucket: backup copy of artifacts, not read at runtime"]
```

Inference runs on AWS. The Streamlit frontend runs on Streamlit Community Cloud — keeping it off AWS entirely removes any billing risk from the UI layer.

---

## Build Status

| Component | Status | Notes |
|---|---|---|
| Problem & dataset selection | ✅ Done | IEEE-CIS Fraud Detection; see DECISIONS.md |
| EDA & feature engineering | ✅ Done | notebooks/01_eda.ipynb |
| Leakage check | ⚠️ Partial | Feature-importance check run during EDA, but TransactionID and raw TransactionDT were excluded from it by construction. Both are dropped from the model's features in code; no other leakage test was run |
| Baseline model (logistic regression) | ✅ Done | PR-AUC 0.4393 on the random split (integer category codes, so a weak baseline). One-hot version on the time-ordered split: 0.198 (converged, max_iter=2000) |
| XGBoost classifier | ✅ Done | PR-AUC 0.8691 on a random 80/20 split (optimistic); **0.478 on a time-ordered holdout** (see Limitations). 422 features, threshold 0.0957 |
| Time-ordered evaluation | ✅ Done | notebooks/02_time_split_evaluation.ipynb: PR-AUC 0.478 time-ordered vs 0.841 for the same pipeline on a random split. The deployed model was not retrained under this protocol |
| scripts/preprocess.py | ✅ Done | Same code path used at training time and inference time; case-insensitive categorical matching hardened pre-deployment — see DECISIONS.md |
| FastAPI inference endpoint | ✅ Done | /predict + /health; TransactionAmt validated as strictly positive at the schema layer (Field(gt=0)) — see DECISIONS.md |
| Test suite (tests/test_preprocess.py) | ✅ Done | 20 tests, pytest; categorical encoding, case sensitivity, schema-level type bridging, case-sensitive-column bool bridging, and TransactionAmt positivity validation all covered |
| Docker containerisation | ✅ Done | linux/arm64, Python 3.12 base image; provenance/SBOM disabled for Lambda compatibility — see DECISIONS.md |
| AWS billing alert | ✅ Done | $1 budget alert configured before any resource was created |
| ECR image push | ✅ Done | Single-manifest image, arm64, verified via `docker manifest inspect` |
| Lambda function | ✅ Done | arm64, 1769MB/60s — see DECISIONS.md for cold-start sizing rationale |
| API Gateway HTTP API | ✅ Done | Live: `https://8456ksu3u8.execute-api.us-east-1.amazonaws.com/predict` |
| S3 artifact backup | ✅ Done | Backup copy of model.ubj, model_config.json, category_maps.json. The model is baked into the container image; nothing reads S3 at runtime |
| Streamlit demo (demo/streamlit_app.py) | ✅ Done | Live at https://ecommerce-fraud-triage-api-f47dpfknvoth67u5b8hcoy.streamlit.app/ — confirmed against the real AWS endpoint, including a post-deployment stress test |
| Demo test suite (demo/test_streamlit_app.py) | ✅ Done | 16 tests: pytest + Streamlit AppTest. 15 always-on tests (the `/predict` call is mocked; the app's best-effort `/health` warm-up ping is not) plus one opt-in test (`RUN_LIVE_ENDPOINT_TEST=1`) that hits the live endpoint directly |
| DynamoDB prediction logging | ❌ Not built | Deprioritized given dissertation timeline — see "What I'd Do Next" |
| GitHub Actions CI/CD | ❌ Not built | Deprioritized given dissertation timeline — see "What I'd Do Next" |
| Automated drift detection | ❌ Not built | Design documented in DECISIONS.md; not automated in v1 |

---

## Key Design Decisions

Full reasoning in [DECISIONS.md](./DECISIONS.md). Short version:

**Dataset — IEEE-CIS over ULB or PaySim**
ULB is already PCA-transformed. The inputs are anonymous components, not transaction fields, which makes a real inference API pointless — you can't build a business-framed demo when you can't explain what the features mean. PaySim is synthetic. IEEE-CIS has real transactions with interpretable fields and a genuinely annoying join problem (75.6% of transactions have no matching identity record at all). That messiness is what makes it worth working through.

**Evaluation metric — PR-AUC, not accuracy**
At 3.5% fraud rate, predicting "not fraud" every single time gets you 96.5% accuracy. Precision and recall on the fraud class are what matter here.

**Lambda over EC2**
Pay-per-request, nothing running between requests, no instance to patch. New AWS accounts start on a Free plan that closes the account after six months or when credits run out; this account was upgraded to a paid plan with a $1 budget alert. Cost at demo traffic is expected to be small but is not guaranteed to be zero, and I make no promise the demo stays live indefinitely.

**XGBoost over deep learning**
41MB artifact, native NaN handling, no GPU needed. Deep learning was not tried; gradient-boosted trees are the standard strong baseline for tabular data of this size.

**Demo exposes ~8 fields out of the model's 422 — deliberately, not as a shortcut**
The two highest-importance features (V258, V201 — 33.3% combined) are Vesta's undisclosed, non-human-interpretable behavioral signals. No browser-facing form can meaningfully set them, so the demo is upfront in its own UI about what it can and can't demonstrate, rather than pretending 8 legible fields tell the whole story. A post-deployment stress test confirmed this empirically: pushing the amount from $89.99 to $400,000, a 4,400-fold range (while also varying product, card network and email) moved the model's underlying score by only ~3 units of log-odds; the test does not isolate any single field.

---

## Run Locally

### Run the API

```bash
git clone https://github.com/Abhinav-Tadi/ecommerce-fraud-triage-api.git
cd ecommerce-fraud-triage-api

python3.12 -m venv venv   # tested on 3.12 (same as the Lambda image)
source venv/bin/activate

pip install -r requirements-dev.txt

uvicorn app.main:app --reload --port 8000
```

Test it:

```bash
# Minimal valid request (TransactionAmt is the only required field)
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"TransactionAmt": 150.0}'

# With card and product fields
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"TransactionAmt": 500.0, "ProductCD": "C", "card4": "discover", "card6": "credit", "P_emaildomain": "anonymous.com"}'

# Health check
curl http://localhost:8000/health

# Should return 422 — TransactionAmt is missing
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"card4": "visa"}'

# Should return 422 — TransactionAmt must be strictly positive
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"TransactionAmt": -5000}'
```

Run the API test suite:

```bash
pytest tests/test_preprocess.py -v
```

The dataset isn't in this repo — download `train_transaction.csv` and `train_identity.csv` from [Kaggle](https://www.kaggle.com/c/ieee-fraud-detection) and place them in `data/` (gitignored) to re-run training. `notebooks/02_time_split_evaluation.ipynb` reads from `data/` (override with `FRAUD_DATA_DIR`), writes only to `artifacts_time_split/` (gitignored, never `model/`), and does a 300-tree smoke run with `FRAUD_QUICK_TEST=1`.

### Re-run the time-ordered evaluation

The notebook has its own environment, separate from the API's. It was run on newer libraries (xgboost 3.4.1, scikit-learn 1.9.1, pandas 3.1.2) because with the API's pinned xgboost 2.1.0 its validation evaluation was impractically slow on this data: about 15 s per tree (14.7 s measured) against 0.6 s with no eval set, measured on one Apple-silicon Mac, cause not found (details in [DECISIONS.md](./DECISIONS.md), "Dependency Files").

```bash
python3.12 -m venv notebooks/venv
source notebooks/venv/bin/activate
pip install -r notebooks/requirements-notebook.txt
cd notebooks && jupyter lab        # open 02_time_split_evaluation.ipynb, Restart Kernel and Run All
```

Check the first cell prints `xgboost 3.4.1 | sklearn 1.9.1 | pandas 3.1.2`. The original run was on Python 3.15 and a re-run on Python 3.12.16 gave identical figures (test PR-AUC 0.478 time-ordered, 0.841 random split).

### Run the Streamlit demo

The demo gets its own virtual environment. It can't share the API's: the pinned streamlit (1.59.1) needs starlette 0.40 or newer, while the pinned FastAPI (0.115.0) needs starlette below 0.39, so pip refuses to resolve them together.

```bash
# from the repo root, with the API venv deactivated
python3.12 -m venv demo/venv
source demo/venv/bin/activate
pip install -r demo/requirements-dev.txt    # streamlit, requests + pytest

cd demo
streamlit run streamlit_app.py
```

Opens at `http://localhost:8501` and calls the live AWS endpoint above directly — no local model, no mock data. Run the demo's test suite (same venv, from `demo/`) with:

```bash
pytest test_streamlit_app.py -v                              # 15 tests; the /predict call is mocked
RUN_LIVE_ENDPOINT_TEST=1 pytest test_streamlit_app.py -v      # adds a real call to the live endpoint
```

`demo/requirements.txt` (streamlit, requests) is what the hosted demo installs; `demo/requirements-dev.txt` adds pytest for the tests.

---

## Test the Live Endpoint

Same requests, against the actual deployed AWS infrastructure instead of a local server:

```bash
# Minimal valid request
curl -X POST https://8456ksu3u8.execute-api.us-east-1.amazonaws.com/predict \
  -H "Content-Type: application/json" \
  -d '{"TransactionAmt": 150.0}'

# Deliberately malformed — TransactionAmt is required, this omits it
curl -i -X POST https://8456ksu3u8.execute-api.us-east-1.amazonaws.com/predict \
  -H "Content-Type: application/json" \
  -d '{"card4": "visa"}'
# Expect a clean 422 with a Pydantic validation body, not a 500

# Deliberately invalid — TransactionAmt must be strictly positive
curl -i -X POST https://8456ksu3u8.execute-api.us-east-1.amazonaws.com/predict \
  -H "Content-Type: application/json" \
  -d '{"TransactionAmt": -5000}'
# Expect: {"detail":[{"type":"greater_than","msg":"Input should be greater than 0",...}]}
```

---

## Limitations

- **The headline number was optimistic; the time-ordered number is much lower.** The original evaluation used a random stratified 80/20 split in which one held-out set chose the early-stopping point and the 0.0957 threshold: PR-AUC 0.8691. `notebooks/02_time_split_evaluation.ipynb` re-runs the same pipeline with a separate validation block. Random 60/20/20 gives 0.841. Time-ordered 60/20/20 (train days 1-101, validate days 101-141, test days 141-183) gives **0.478**, an optimism gap of 0.363. Chance level is 0.034 and time-ordered ROC-AUC is 0.875, so there is real ranking signal, but much less than the headline suggests.
- **The operating point does not transfer to future data.** On the time-ordered split, the threshold tuned for 85% recall on validation gave 76.8% recall and 13.5% precision on test: 3,121 frauds caught, 19,973 false alarms, 943 missed, with about 20% of all transactions flagged. The 67% precision at 85% recall quoted for the deployed threshold comes from the random split and should not be expected on future data.
- **The deployed model was not trained or scored under the time-ordered protocol.** It is the random-split model (10,000-tree ceiling, early stopping did not fire, best iteration 9,987). Its performance on future transactions is unmeasured. The time-ordered run reused the same hyperparameters with no tuning, so 0.478 is an untuned figure, not a ceiling.
- **The output is a model score, not a calibrated probability.** `scale_pos_weight` distorts the scale. Treat the API's `probability` field as a score for ranking and thresholding only.
- **Cost assumptions are unsourced.** The missed-fraud vs. review cost asymmetry behind the 85% recall target is an assumption, not a measurement.
- **The demo cannot exercise the model's most important features.** V258 and V201 (33% of the deployed model's importance) cannot be set from the form, so every input I tried scored near zero (all below 0.002%).
- **Latency is one observation each.** One measured cold start (Init 7.0 s against a 10 s ceiling) and one warm invocation (278 ms).
- **No monitoring, drift detection or CI/CD.**

---

## What I'd Do Next

- **CI/CD** — a GitHub Actions workflow (build → push to ECR → update Lambda on every push to `main`). Explicitly skipped for v1 given the dissertation deadline. Every deploy so far has instead been a manual, verified CLI/console sequence — slower, but it's what surfaced the arm64/provenance/manifest gotchas documented in DECISIONS.md; a working pipeline built too early might have papered over them instead of forcing me to understand each one.
- **Prediction logging & drift detection** — a DynamoDB table logging each request (input, prediction, probability, timestamp), plus a scheduled Lambda comparing the last 7 days of logged inputs against the training distribution (KS test or PSI, alert via SNS past a threshold). Neither is built; both are explicit time cuts, not oversights — full design in DECISIONS.md.
- **Infrastructure as code** — the deployment was done via AWS CLI and console, step by step. It worked, but surfaced real gotchas that IaC would catch earlier or avoid entirely (a shell-quoting bug that silently corrupted image tags twice, a Lambda-incompatible manifest format from Docker's default build behavior). Terraform or CDK would make this reproducible, version-controlled, and less exposed to this class of manual-process error.

---

## Tech Stack

Python · XGBoost · scikit-learn · FastAPI · Pydantic · Docker · AWS Lambda · ECR · API Gateway · S3 (artifact backup) · CloudWatch Logs · Streamlit

---

## Dataset

[IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) — Vesta Corporation via Kaggle, 2019. ~590,540 transactions, 3.5% fraud rate.