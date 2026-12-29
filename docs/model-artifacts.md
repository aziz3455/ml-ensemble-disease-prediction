# Inference bundles

D15: PanDerm-Base produces 768 features in panderm_0 … panderm_767 order.
RGB → resize shorter side to 256 → center crop 224 → tensor → normalize
(mean 0.485/0.456/0.406, standard deviation **0.228**/0.224/0.225).
Use forward_features with is_train=False. The fitted pipeline standardizes
and selects 128 visual features (f_classif), imputes age (median 50) with a
missing indicator, scales the two age features and encodes sex and localization.
148 values enter 20 fitted extreme learning machines (1024 hidden units, ridge
alpha 0.1, training weight exponent 0.75). No image, lesion, group, confirmation
method or label column is a predictive input.

[The inference-only adapter](../backend/models/bagged_elm.py) averages the
ridge outputs before softmax. Add 0.06 to the melanoma log score for selection
only. Calibrate unbiased log scores using the stored temperature
0.13992330718828194. Review if the chosen class's calibrated probability is
strictly below 0.39887243652827464. Never replace the chosen class with the
first sorted probability.

D16: 100 Extra Trees, 34 inputs. Missing age uses median 36 and is scaled to
the training range 0–3. Other fields pass through unchanged. Use exact names
from [the demo](../backend/tests/d16.json).

## Migration record

Only trusted models may be loaded. Joblib can execute Python code.
Inference uses only the Joblib bundles. The original Cloudpickle files are
recoverable from commit 27798cf under backend/artifacts. Only if repeating
the migration, extract those two files into ignored backend/legacy without
overwriting the current artifacts. From backend in the original trusted
Python 3.14.4 environment, run
`python migrate.py --trusted-exports` only to repeat conversion. It checks
both original hashes, replaces only the D15 classifier implementation while
transferring its fitted state, checks preprocessing, classes and probabilities
in new processes before replacing outputs. No training is performed.
Runtime pandas 2.3.3 matches the working API, not the exports' recorded 3.1.2.
Keep the recorded training metadata intact.

Reference: ISIC_0024306.jpg, 45/male/trunk → nv, confidence ~0.994796, no
review. This training example checks integration, not generalization. The
D16 demo returns class 3 (Lichen planus), score 0.94. These are model
outputs, not a measure of clinical certainty.

The demo uses the 34 unchanged inputs from row 24 (one-based, no header) of
Ilter & Guvenir (1998), [UCI Dermatology](https://doi.org/10.24432/C5FK5P),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), reformatted as JSON.
The label is not an input. The reconstructed stratified 80/20 split (seed 42)
matches all 100 trees' training leaf counts and excludes this row. The example
illustrates the output, not an independent estimate of accuracy.
