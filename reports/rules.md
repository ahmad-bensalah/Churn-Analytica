# Churn rules from a shallow decision tree

A tree of depth 4 with at least 100 customers per leaf, fitted on the training set only. Each rule is a leaf where at least 50% of training customers left. The test columns check the rule on customers the tree never saw. Test churn rate overall: 26.5%.

| Rule | Train customers | Train churn | Test customers | Test churn |
|---|---|---|---|---|
| IF Contract is Month-to-month AND Internet Service is Fiber optic AND Tenure Months <= 15.5 AND Total Charges <= 120 | 182 | 85.7% | 56 | 89.3% |
| IF Contract is Month-to-month AND Internet Service is Fiber optic AND Tenure Months <= 15.5 AND Total Charges > 120 | 597 | 65.0% | 201 | 61.2% |
| IF Contract is Month-to-month AND Internet Service is not Fiber optic AND Tech Support is No AND Tenure Months <= 3.5 | 237 | 55.7% | 67 | 59.7% |
