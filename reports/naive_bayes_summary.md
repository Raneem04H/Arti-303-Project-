# Naive Bayes — Shared Preprocessing Summary

## Implementation
The model uses combined ticket subjects and bodies as input.
Shared cleaning is applied inside the TF-IDF pipeline using
src.preprocessing.clean_text and TFIDF_TOKEN_PATTERN.

The classifier is MultinomialNB with alpha=1.0.
Configuration values are read from config.example.json.

## Data and Split
- English tickets: 16,338.
- Support categories: 10.
- Training records: 13,070.
- Test records: 3,268.
- Stratified split: 80/20, random_state=42.
- Original row order and labels were preserved.
- One repeated cleaned text was found; both records were in training.
- No identical cleaned texts appeared across training and test.

## Training Results
- Learned vocabulary: 5,251 terms.
- Learned classes: 10.
- TF-IDF was fitted on training data only.

## Verification
- The combined preprocessing and model test suite passed:
  87 tests in 19.39 seconds.
- Predictions matched before saving and after reloading.
- Loading and prediction also succeeded in a fresh Python process.
- The loaded pipeline uses the shared clean_text function.

## Saved Artifacts
- models/naive_bayes_pipeline.pkl
- models/naive_bayes_metadata.json

The metadata records configuration, split indices, model and
dataset fingerprints, preprocessing details, and package versions.

## Observations and Remaining Work
A damaged-product return example was predicted as Technical Support
and is recorded for error analysis.

Held-out performance metrics, comparison with Logistic Regression,
and selection of the application model are pending Member 5's evaluation.