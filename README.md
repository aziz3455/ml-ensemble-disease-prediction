# ml-ensemble-disease-prediction

## DermaAI — ensemble learning research prototype

Angular 21 and FastAPI expose six disease groups. Each dataset has its own prediction pipeline.

| Menu | Pages | Inference |
| --- | --- | --- |
| Skin | D15 HAM10000, D16 UCI Dermatology | Frozen PanDerm + Bagged ELM, Extra Trees (Joblib) |
| Heart | D1 combined cohorts, D2 Cleveland | Logistic regression and classic stacking (Joblib), 12-model notebook benchmark |
| Heart | D4 Heart failure follow-up mortality | Logistic regression, CatBoost, TabPFN 3.5 and SLSQP |
| Diabetes | D8 early symptoms, D9 Pima, D10 questionnaire | Random Forest with Extra Trees (D8) or logistic regression (D9/D10); 18-model notebook benchmarks |
| Eye | D11 Diabetic retinopathy | Same model families, retinal measurements only |
| Kidney | Fusion D12+D13, D14 | Shared module registry, 16 models each |
| Liver | D5 BUPA, D6 ILPD, D7 HCC/ICC | Shared module registry, 19 models each |

See the [group guide in French](docs/group-modules.md) for the experimental
protocol, kidney results, limitations, and modules-only launchers. For new
binary modules follow [README_MODULE.md](backend/modules/README_MODULE.md);
for custom pipelines use [the integration guide](docs/dataset-integration.md).

This is an educational application, **not a clinical diagnostic tool**.
Use only approved demonstration inputs. PanDerm pretraining overlap with
HAM10000 cannot be excluded.

### Portable start (CPU)

Use Git and a recent Docker Desktop or Docker Engine with Compose v2.30+
and Linux containers. Use a trusted checkout containing all Joblib bundles.

~~~sh
git clone -b interface https://github.com/aziz3455/ml-ensemble-disease-prediction.git
cd ml-ensemble-disease-prediction
docker compose up --build
~~~

Open [DermaAI](http://localhost:4200) and [API health](http://localhost:4200/api/health).
First build requires internet and space for the Python and Node images.
No manual dataset download, notebook, virtual environment or GPU is needed.
Skin, D1 and D2 use saved pipelines without retraining on startup. D4 and D11 use saved components plus a TabPFN worker initialized on first use. Kidney and Liver use their included
CSV files and saved settings to fit models in the background on a cache miss.
Their examples may be training observations. The reported research results
come from results.json, not these live predictions. Their ignored .cache folders
survive a restart but not container replacement. Allow time for first use.
Stop with `docker compose down`; omit `-v` to keep cached weights.

Angular is built with npm ci and served by Nginx. Nginx proxies /api to the
backend on port 8000 inside Compose. FastAPI loads each Joblib bundle separately.
One persistent PyTorch worker starts on demand; image requests are serialized
to bound GPU memory. D16 remains available if D15 cannot initialize.

### Diabetes (D8, D9 and D10)

The two live models per dataset use the first of five stratified folds as a test set.
The main cutoff is 0.50. The alternative targets 85% recall using training-only
out-of-fold scores, not the test labels. D10 excludes RegularMedicine and keeps
matching input profiles in the same fold. The original 18-model tables are
separate notebook averages over 15 folds, including medication for D10.

The saved pipelines work without retraining. To regenerate them from the included
clean CSVs, run `docker compose run --rm --no-deps -v ./backend:/app backend python -B train_diabetes.py`
and rebuild the backend.

### Heart disease (D1 and D2)

Open [D1](http://localhost:4200/module/d1) or [D2](http://localhost:4200/module/d2).
Load a test row and classify it to see both models. The primary prediction is
logistic regression at 0.50. The experimental F2 cutoff is shown separately;
it reduces missed positives while increasing false alarms. Neither the scores
nor the cutoffs have clinical validation.

| Dataset | Train / test | Logistic F1 | Classic stacking F1 | F2 cutoff | Misses / false alarms at 0.50 → F2 |
| --- | --- | --- | --- | --- | --- |
| D1 | 734 / 184 | 0.903 | 0.902 | 0.20 | 9 / 11 → 4 / 31 |
| D2 | 241 / 61 | 0.815 | 0.792 | 0.23 | 6 / 4 → 1 / 11 |

The team notebook (`mlprojet_version_finalefrr-1.ipynb`, sections 4–8) supplied
the protocol and the two original 12-model tables in `benchmark.json`.
Only the two live models per dataset are refitted by the script below.
The comparison page distinguishes these regenerated results from the notebook.
The notebook selected models using test F1, so these are exploratory scores.

The semicolon-delimited inputs are copies of `heart_statlog_cleveland_hungary_final.csv`
(D1) and `heartd2.csv` (D2). D3 duplicates D2 after cleaning. D2's target is
inverted once during training so that **1 means disease present** in both modules.
All 302 cleaned D2 rows match D1 on shared features after recoding; do not
pool the datasets or treat their results as independent validation.
Use the dataset-specific form options (codes differ), and leave unknown optional
fields empty rather than entering a placeholder. The pipelines derive the heart
rate ratio, pressure and cholesterol categories and D1 missing cholesterol flag.

To regenerate with the project's pinned backend environment, from the repository root:

~~~sh
docker compose run --rm --no-deps -v ./backend:/app backend python -B train_heart.py
~~~

Alternatively run `python train_heart.py` from `backend` with the pinned core
requirements. This replaces each heart module's `heart.joblib` and `results.json`.
Rebuild the application afterward. The split is stratified (seed 42), examples
are excluded from fitting, and the F2 grid uses five-fold out-of-fold training
probabilities. The classic stack follows the notebook: logistic regression,
KNN, SVC, Gaussian NB and a decision tree feed a logistic meta-classifier.
Use the supplied scikit-learn version for these trusted bundles.

### D4 and D11 · Super Learners

[Heart failure](http://localhost:4200/module/d4) predicts the recorded outcome
during variable follow-up, **not** heart disease presence or risk at a fixed
horizon. The 11 inputs exclude follow-up time. [Retinopathy](http://localhost:4200/module/d11)
uses 19 precomputed Debrecen measurements, not retinal image uploads. Load a
held-out row in each form. All scores are research comparisons, not diagnoses.

| Dataset | Development / test | LR / CatBoost / TabPFN weights | Test ROC-AUC | Test F1 at 0.50 |
| --- | --- | --- | --- | --- |
| D4 | 239 / 60 | 0 / 0 / 100% | 0.786 | 0.424 |
| D11 | 916 / 230 | 11.5 / 0 / 88.5% | 0.875 | 0.803 |

These are regenerated results. D4 uses the notebook's final settings,
three local tuning folds, sigmoid-calibrated LR and CatBoost, and raw TabPFN.
The default test metrics match the saved notebook; the regenerated 95%-recall
cutoff is about 0.111 rather than 0.109. D4's holdout has been examined before.
D11 had no saved execution outputs. It uses development-only group ablation,
five outer folds, three inner folds, 20 Optuna trials per tuned classifier,
and raw probabilities as in the notebook conclusion. The ablation used the
whole development set, so inner comparisons are not independent of that step.
SLSQP minimizes log loss on development predictions, not test outcomes.
The 95% development recall target does not guarantee 95% test recall.

**Runtime.** Docker isolates scikit-learn 1.8.0 for TabPFN from the API's
1.10.0. The [Prior Labs model](https://huggingface.co/Prior-Labs/tabpfn_3_5)
is downloaded on first use (~876 MB), verified by SHA-256 and cached alongside
PanDerm in the assets volume. No token is embedded. For offline use, put
`tabpfn-v3.5-20260909.safetensors` in that volume and set `TABPFN_DOWNLOAD=0`.
If unavailable, the request fails explicitly rather than substituting another
classifier. The worker keeps one fitted cohort in memory. Cached single-row inference can differ slightly from batch scores due to numerical precision. The notebook's CPU
estimator counts (D4: 2; D11: 2 inner, 4 final) stay fixed even on CUDA.
The model weights stay outside Git. Use the upstream model under its terms.

**Reproduction.** The supplied clean Parquet data and split indices come
from the team's EDA notebooks. The original modeling notebooks are not needed.
`tabpfn.json` stores fold selections and predictions for training and evaluation;
live inference fits on development rows and processes the submitted values.
Run from the repository root after building the backend:

~~~sh
docker compose run --rm --no-deps -v ./backend:/app backend sh -c 'PYTHONPATH=/opt/pfn python train_tabpfn.py'
docker compose run --rm --no-deps -v ./backend:/app backend sh -c 'pip install -r requirements-study.txt && python train_studies.py --tune'
~~~

Skip the first command to reuse saved TabPFN outputs. Omit `--tune` to reuse
the saved Optuna settings. Rebuild afterward. Outside Docker, point
`TABPFN_PYTHON` at an isolated Python with Torch, pandas, scikit-learn 1.8.0
and the TabPFN requirements, and set `TABPFN_DIR` to the checkpoint directory.

### GPU and local demo

For NVIDIA Docker with GPU passthrough and a compatible CUDA 13 driver:

~~~sh
docker compose -f compose.yaml -f compose.gpu.yaml up --build
~~~

This selects the cu130 build and **requires** CUDA. It does not silently
switch to CPU. Use the same two -f options with down. The GPU image is large.

The combined local backend needs backend/requirements.txt, including the native
classifiers; the separate PanDerm environment remains unchanged.
On the original Windows + WSL laptop, double-click `start-dermaai.bat`
for the existing environments and local assets, without a Docker build.
It runs Angular's local development server with a proxy and starts FastAPI
in WSL. Run npm ci in frontend once if node_modules is absent. Close both
servers with Ctrl+C. The optional arguments cpu and docker-gpu select Compose.
The WSL launcher defaults to ~/ml_env, ~/panderm_env and ../PanDerm relative
to the checkout. Override API_PYTHON, PANDERM_PYTHON or PANDERM_DIR in Linux.
For automatic CUDA detection with CPU fallback, use
`PANDERM_DEVICE=auto bash start-wsl.sh` from WSL and npm start in frontend.
The extractor prefers a visible RTX 5070, then another CUDA device.
Check the actual device in the prediction response.

### PanDerm assets

Credit: Siyuan Yan and the [PanDerm authors](https://github.com/SiyuanYan1/PanDerm).
The upstream model and code are for non-commercial academic research with
attribution under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).
Do not publish modified upstream files. Neither asset is bundled in Git.

Compose attempts to fetch the pinned source and official checkpoint on the
first D15 prediction, verifies SHA-256 and caches them in the panderm volume.
The checkpoint is approximately 327 MiB. If Google Drive blocks automation,
or for offline inference, set PANDERM_STORE=./backend/panderm and
PANDERM_DOWNLOAD=0 in a root .env (see [.env.example](.env.example)).
Supply these files unchanged under that directory and recreate the containers:

- [classification/models/modeling_finetune.py](https://raw.githubusercontent.com/SiyuanYan1/PanDerm/fd7a80748ba7fc3e203fed88f909f4689d0d6f24/classification/models/modeling_finetune.py)
- [weights/panderm_bb_data6_checkpoint-499.pth](https://drive.google.com/file/d/17J4MjsZu3gdBP6xAQi_NMDVvH65a00HB/view?usp=sharing)

Expected hashes are in [the worker](backend/services/panderm_worker.py).
Never bypass a mismatch. Existing owners can point PANDERM_STORE at a
matching checkout instead. No images are sent to the asset providers.

### API and verification

| Endpoint | Contract |
| --- | --- |
| GET /api/health | Per-classifier status, device mode and extractor state; not initialized means no live extraction yet |
| GET /api/modules | Discovered binary datasets and summary metrics |
| GET /api/modules/{id} and /api/modules/{id}/results | Form, examples and experimental results |
| POST /api/modules/{id}/predict | JSON features object; returns deployed prediction and model votes |
| GET /api/d15/schema | Class IDs, options and review threshold |
| POST /api/d15/predict | Multipart image (JPEG/PNG, ≤10 MiB, ≤20 MP), optional age 0–120, sex and localization |
| GET /api/d16/schema | Ordered feature names, groups, limits and classes |
| POST /api/d16/predict | JSON features object: 32 ordinal fields 0–3, binary family history, optional age 0–120 |

Predictions include class ID, disease, sorted probabilities and disclaimer.
D15 adds extractor, device, confidence, threshold and review flag.
Use the built-in D16 example or run from the repository root:

~~~sh
curl -H "Content-Type: application/json" --data-binary @backend/tests/d16.json http://localhost:4200/api/d16/predict
~~~

In a compatible development environment with backend/requirements-dev.txt,
run `python -m unittest discover -s tests -v` from backend. Set TEST_BUNDLES=1
for trusted bundle checks. Set D15_REFERENCE to a local ISIC_0024306.jpg and
configure PanDerm as above for actual image tests. Without these, the
corresponding tests skip. Set TEST_MODULES=1 to verify the deployed model and
all votes for each module example. Importing the API initializes the registry. In frontend run `npm test -- --watch=false`
and `npm run build`.

### Troubleshooting

- Port occupied: set DERMAAI_PORT in .env and reopen the corresponding URL.
- API Limited or HTTP 503: inspect /api/health and `docker compose logs backend`.
  A reachable API can be degraded; container health checks verify liveness.
  Verify both trusted Joblib files are present before rebuilding.
- D15 only: check asset paths, integrity, network access and nvidia-smi
  inside the target environment. Use the CPU command if CUDA is unavailable.
- 413 or 422: check image size and exact fields against the schema.

See [model details and migration](docs/model-artifacts.md) and the
[dataset integration guide](docs/dataset-integration.md) before adding a model.
