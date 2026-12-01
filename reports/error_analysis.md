# Error Analysis

## 1. Model Performance

Both models were evaluated using the same test set
of 3,268 customer support tickets across 10 categories.

Logistic Regression achieved better overall performance
than Naive Bayes.

| Metric | Naive Bayes | Logistic Regression |
|---|---:|---:|
| Accuracy | 0.3975 | 0.4709 |
| Macro Precision | 0.4937 | 0.6669 |
| Macro Recall | 0.2060 | 0.3305 |
| Macro F1-score | 0.1944 | 0.3682 |
| Weighted F1-score | 0.3285 | 0.4472 |

## 2. Confusion Matrix Analysis

Naive Bayes correctly classified 1,299 tickets,
while Logistic Regression correctly classified
1,539 tickets, an improvement of 240 predictions.

Logistic Regression performed better in eight
out of ten categories and correctly classified
at least some tickets in every category.

Naive Bayes failed to correctly classify any tickets
in General Inquiry, Human Resources, and
Sales and Pre-Sales.

## 3. Identified Challenges

### Class Imbalance

The dataset contains unequal category distributions.
Both models frequently predicted Technical Support,
which is the largest category in the test set.

### Category Overlap

Frequent misclassifications occurred between
Technical Support, IT Support, and Product Support.
Similar vocabulary may contribute to these errors,
although further inspection is required.

## 4. Potential Improvements

- Apply class weighting to address class imbalance.
- Perform hyperparameter tuning.
- Explore alternative TF-IDF configurations.
- Analyze misclassified tickets.
- Evaluate improvements using cross-validation.

## 5. Conclusion

Logistic Regression is the better-performing model
among the two evaluated classifiers.

However, its accuracy of 47.09% indicates that
further improvements are needed before reliable
real-world deployment.