# Integrating an independent dataset

Use D16 as the small tabular example. Work on your own files and coordinate the
router registration with the interface maintainer. Do not pool datasets.

## What to send

1. Dataset ID, citation and terms, target, class IDs in pipeline order, display
   names and intended educational use. Document known limitations.
2. Ordered input fields (exact spelling, units, type, allowed values, missing
   policy, form group); name identifiers and leakage columns to exclude.
3. A trusted fitted Joblib dictionary: `dataset`, `model_name`, `pipeline`,
   `feature_names`, `classes`, `class_names`, `versions` plus any calibration,
   selection rules or extractor configuration. Include preprocessing inside
   the fitted pipeline. Provide importable custom classes, never notebook-only
   definitions. Specify Python and package versions, provenance and SHA-256.
4. A synthetic or redistribution-cleared request and expected class, full
   probability vector, numeric tolerance and any review decision. Include an
   invalid input and missing-value example.
5. Selected model rationale, split procedure, metrics and explanation method.
   Label explanations for a different model explicitly. Never send patient
   records, tokens, virtual environments or training data.

## Integration steps (example ID d01)

- Check permissions and provenance before loading any serialized object.
  Put the validated bundle at `backend/artifacts/d01_model.joblib`. Reproduce
  the supplied examples in a clean Python process first.
- Add `backend/services/d01_service.py`. Use `bundle("d01")` from
  [bundles.py](../backend/services/bundles.py) inside functions, not at import.
  Verify feature_names_in_ and classes_ against the bundle. If the model has
  a different input contract, supply a dataset-specific validator.
- Implement get_schema and predict. Validate before prediction, order columns
  explicitly, never fit, pair probabilities with pipeline.classes_ before
  sorting. Return dataset, model, prediction {class_id,disease}, probabilities
  [{class_id,disease,probability}] and the educational disclaimer.
- Copy the pattern in [the D16 router](../backend/routes/d16.py). Keep the
  Pydantic request schema beside its router. Register the router and add the
  dataset to the health loop in [main.py](../backend/main.py). Use HTTP 422
  for invalid features and 503 for unavailable models.
- Add the Angular service methods, page, route, navigation, example and research
  information. Use relative /api URLs. Keep dataset-specific controls local.
- Add tests under backend/tests for valid, missing, out-of-range and unknown
  inputs, class order, probability sums, regression examples and isolation.
  Run both existing datasets too. Document any new direct dependency and asset
  license. Verify a clean Compose build before sharing.
