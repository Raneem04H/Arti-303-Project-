# Naive Bayes Baseline — Development Summary

## Status
An experimental baseline has been implemented.
Final training is pending integration of the shared preprocessing
workflow from Part 2.

## Data and Inputs
- Dataset: English-language customer support tickets.
- Records used: 16,338.
- Input: subject and body combined into one text.
- Target: queue, containing 10 support categories.
- Temporary preparation: fill missing text with empty strings,
  combine subject and body, and strip surrounding whitespace.

## Data Split
- Training records: 13,070.
- Test records: 3,268.
- Test proportion: 20%.
- Random state: 42.
- Stratification: queue labels.
- Exact row indices and dataset SHA-256 are recorded in
  models/naive_bayes_baseline_metadata.json.

## Model
- Pipeline: TfidfVectorizer → MultinomialNB.
- Lowercase conversion: enabled.
- N-gram range: (1, 1).
- Naive Bayes alpha: 1.0.
- Learned vocabulary: 4,967 terms.
- Learned classes: 10.
- TF-IDF and classifier were fitted using training data only.

## Functional Verification
- The pipeline was saved and successfully reloaded.
- Predictions remained identical after reloading.
- All 10 unit tests passed.
- Tests cover valid prediction, invalid input, invalid training
  lengths, empty training data, persistence, and missing files.

## Demonstration Observation
A damaged-product return request was classified as Technical Support.
Its intended meaning suggests Returns and Exchanges.
This example is recorded for later error analysis.

## Remaining Work
- Integrate the shared preprocessing workflow.
- Coordinate the final data split with the Logistic Regression model.
- Retrain and evaluate the final models.
- Document evaluation results and limitations with Member 5.
- Prepare the final report section and presentation.

No held-out performance metrics have been calculated in this
baseline development stage. 