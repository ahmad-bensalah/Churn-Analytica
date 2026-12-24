# Data quality report

Written by `python -m churn run` before any model is trained. A failed check stops the run.

7043 customers. 43 checks pass, 2 warn, 0 fail.

## Keys

| check | status | detail |
|---|---|---|
| CustomerID unique in demographics | pass | 0 duplicates |
| CustomerID unique in location | pass | 0 duplicates |
| Same customers in demographics and location | pass | 0 customers in only one file |
| CustomerID unique in services | pass | 0 duplicates |
| Same customers in demographics and services | pass | 0 customers in only one file |
| CustomerID unique in status | pass | 0 duplicates |
| Same customers in demographics and status | pass | 0 customers in only one file |
| No customer lost or duplicated in the merge | pass | 7043 customers in, 7043 rows out, 0 lost |
| One population per zip code | warn | 1619 of 1652 zip codes have more than one value (up to 5). The median per zip code is joined, and Population is kept out of the model. |
| Every customer's zip code has a population | pass | 0 customers without a match |

## Missing values

| check | status | detail |
|---|---|---|
| Total Charges blank only for new customers | pass | 11 blanks, all with a tenure of 0 months. Set to 0: nothing billed yet. |
| Churn Reason empty only for customers who stayed | pass | 5174 empty; a reason exists only once a customer has left |

Missing or blank values per column, in the raw merged table:

| column | missing |
|---|---|
| Total Charges | 11 |
| Churn Reason | 5174 |

## Types

| check | status | detail |
|---|---|---|
| Tenure Months is numeric | pass | int64 |
| Monthly Charges is numeric | pass | float64 |
| Total Charges is numeric | pass | float64 |
| Latitude is numeric | pass | float64 |
| Longitude is numeric | pass | float64 |
| Churn Value is numeric | pass | int64 |

## Allowed values

| check | status | detail |
|---|---|---|
| Gender | pass | 2 values |
| Senior Citizen | pass | 2 values |
| Partner | pass | 2 values |
| Dependents | pass | 2 values |
| Phone Service | pass | 2 values |
| Multiple Lines | pass | 3 values |
| Internet Service | pass | 3 values |
| Online Security | pass | 3 values |
| Online Backup | pass | 3 values |
| Device Protection | pass | 3 values |
| Tech Support | pass | 3 values |
| Streaming TV | pass | 3 values |
| Streaming Movies | pass | 3 values |
| Contract | pass | 3 values |
| Paperless Billing | pass | 2 values |
| Payment Method | pass | 4 values |
| Churn Label | pass | 2 values |
| Churn Value | pass | 2 values |

## Ranges

| check | status | detail |
|---|---|---|
| Tenure Months in [0, 72] | pass | 0 outside; observed 0 to 72 |
| Monthly Charges in [0, 200] | pass | 0 outside; observed 18.25 to 118.75 |
| Total Charges in [0, 10000] | pass | 0 outside; observed 0 to 8684.8 |
| Latitude in [32.0, 42.5] | pass | 0 outside; observed 32.5558 to 41.9621 |
| Longitude in [-124.5, -114.0] | pass | 0 outside; observed -124.301 to -114.193 |
| Churn Score in [0, 100] | pass | 0 outside; observed 5 to 100 |

## Consistency

| check | status | detail |
|---|---|---|
| Internet add-ons match Internet Service | pass | 0 rows disagree |
| Multiple Lines matches Phone Service | pass | 0 rows disagree |
| Total Charges within 25% of Monthly x Tenure | warn | 27 rows beyond (median gap 2.0%). Prices change over a contract, so some gap is expected; rows are kept. |

## Outliers

Values beyond 1.5 times the interquartile range. They are reported and kept: all are valid customers, and the models used are not thrown off by them.

| column | min | median | max | iqr_outliers |
|---|---|---|---|---|
| Tenure Months | 0 | 29 | 72 | 0 |
| Monthly Charges | 18.25 | 70.35 | 118.75 | 0 |
| Total Charges | 0 | 1394.55 | 8684.8 | 0 |
| Latitude | 32.5558 | 36.3918 | 41.9621 | 0 |
| Longitude | -124.301 | -119.731 | -114.193 | 0 |
| Population | 2702 | 8414.5 | 79000 | 124 |
