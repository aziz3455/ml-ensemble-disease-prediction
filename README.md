# ml-ensemble-disease-prediction

## DermaAI — ensemble learning research prototype

Angular 21 and FastAPI expose three disease groups. Each dataset has its own prediction pipeline.

| Menu | Pages | Inference |
| --- | --- | --- |
| Skin | D15 HAM10000, D16 UCI Dermatology | Frozen PanDerm + Bagged ELM, Extra Trees (Joblib) |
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
and Linux containers. Use a trusted checkout containing both Joblib bundles.

~~~sh
git clone -b interface https://github.com/aziz3455/ml-ensemble-disease-prediction.git
cd ml-ensemble-disease-prediction
docker compose up --build
~~~

Open [DermaAI](http://localhost:4200) and [API health](http://localhost:4200/api/health).
First build requires internet and space for the Python and Node images.
No manual dataset download, notebook, virtual environment or GPU is needed.
The Skin classifiers are never retrained. The other modules use their included
CSV files and saved settings to fit models in the background on a cache miss.
Their examples may be training observations. The reported research results
come from results.json, not these live predictions. Their ignored .cache folders
survive a restart but not container replacement. Allow time for first use.
Stop with `docker compose down`; omit `-v` to keep cached weights.

Angular is built with npm ci and served by Nginx. Nginx proxies /api to the
backend on port 8000 inside Compose. FastAPI loads each Joblib bundle separately.
One persistent PyTorch worker starts on demand; image requests are serialized
to bound GPU memory. D16 remains available if D15 cannot initialize.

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
