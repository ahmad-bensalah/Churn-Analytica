# Where the model misses churners

Test set, selected model, threshold 0.17. The model misses 53 of 467 churners (11.3%). A miss is a customer who left with a score under the threshold.

## By Contract

| Contract | Customers | Churn rate | Churners | Missed | Miss rate | Share of misses | Mean score of missed |
|---|---|---|---|---|---|---|---|
| Month-to-month | 968 | 42.8% | 414 | 25 | 6.0% | 47.2% | 0.11 |
| One year | 366 | 11.7% | 43 | 18 | 41.9% | 34.0% | 0.10 |
| Two year | 427 | 2.3% | 10 | 10 | 100.0% | 18.9% | 0.09 |

## By Tenure band

| Tenure band | Customers | Churn rate | Churners | Missed | Miss rate | Share of misses | Mean score of missed |
|---|---|---|---|---|---|---|---|
| 0-12 | 534 | 47.0% | 251 | 16 | 6.4% | 30.2% | 0.11 |
| 13-24 | 272 | 32.7% | 89 | 4 | 4.5% | 7.5% | 0.12 |
| 25-48 | 387 | 21.4% | 83 | 16 | 19.3% | 30.2% | 0.09 |
| 49-72 | 568 | 7.7% | 44 | 17 | 38.6% | 32.1% | 0.10 |

## By segment

| segment | Customers | Churn rate | Churners | Missed | Miss rate | Share of misses | Mean score of missed |
|---|---|---|---|---|---|---|---|
| 0: Loyal, high value | 541 | 13.5% | 73 | 26 | 35.6% | 49.1% | 0.10 |
| 1: New and uncommitted | 917 | 42.6% | 391 | 24 | 6.1% | 45.3% | 0.11 |
| 2: Loyal, low spend | 303 | 1.0% | 3 | 3 | 100.0% | 5.7% | 0.09 |

## By Internet Service

| Internet Service | Customers | Churn rate | Churners | Missed | Miss rate | Share of misses | Mean score of missed |
|---|---|---|---|---|---|---|---|
| DSL | 605 | 19.2% | 116 | 31 | 26.7% | 58.5% | 0.10 |
| Fiber optic | 773 | 41.5% | 321 | 16 | 5.0% | 30.2% | 0.11 |
| No | 383 | 7.8% | 30 | 6 | 20.0% | 11.3% | 0.09 |

## By Dependents

| Dependents | Customers | Churn rate | Churners | Missed | Miss rate | Share of misses | Mean score of missed |
|---|---|---|---|---|---|---|---|
| No | 1353 | 32.2% | 436 | 33 | 7.6% | 62.3% | 0.10 |
| Yes | 408 | 7.6% | 31 | 20 | 64.5% | 37.7% | 0.10 |
