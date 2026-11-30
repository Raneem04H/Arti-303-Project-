# AI Usage Documentation – Logistic Regression

## AI Tool Used

ChatGPT (OpenAI)

## Purpose of AI Assistance

AI assistance was used to support the development of the Logistic Regression model for customer support ticket classification.

It provided code suggestions for model training, TF-IDF integration, prediction, pipeline saving and loading, and unit testing.

Additional assistance included environment setup, debugging, model evaluation, performance comparison, confusion matrix visualization, and error analysis documentation.

## Verification and Corrections

The AI-generated code was executed and tested locally by the student.

Verification included:

- Checking dataset integrity using SHA-256.
- Using the existing train/test split for consistent model comparison.
- Training the model on 13,070 records.
- Evaluating both models on 3,268 test records.
- Testing predictions and pipeline saving and loading.
- Running 12 Logistic Regression unit tests, all of which passed.
- Running the combined test suite, with all 99 tests passing.
- Inspecting the generated confusion matrices and evaluation results.

The project dependencies were updated to include Matplotlib for visualization.

## Current Status

The Logistic Regression model has been successfully trained, saved, and tested.

Model evaluation and comparison with Naive Bayes have been completed. Logistic Regression achieved an accuracy of 47.09%, compared to 39.75% for Naive Bayes.

The comparison results, confusion matrices, and error analysis have been saved in the reports directory.

Further model optimization remains a potential improvement.