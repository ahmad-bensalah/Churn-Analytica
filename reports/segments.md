# Customer segments

K-Means on Tenure Months, Monthly Charges, N Services, Contract Months, standardised, fitted on the training set. k = 3 has the highest silhouette score (0.401) among k = 2 to 8.

| k | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| silhouette | 0.367 | 0.401 | 0.360 | 0.350 | 0.328 | 0.340 | 0.342 |

| Segment | Customers (train) | Churn (train) | Churn (test) | Description | Action |
|---|---|---|---|---|---|
| 0: Loyal, high value | 1704 | 13.3% | 13.5% | Long-standing customers (median tenure 60 months), a high bill (91 USD a month), 4 add-on services. Most common contract: two year (44%). | Protect at renewal: a free add-on or a price lock before the contract ends. No blanket discount. |
| 1: New and uncommitted | 2720 | 42.5% | 42.6% | New customers (median tenure 10 months), a mid-range bill (70 USD a month), 1 add-on service. Most common contract: month-to-month (95%). | In the first year, offer a discounted 12-month contract with three months of tech support included. |
| 2: Loyal, low spend | 858 | 2.3% | 1.0% | Customers of a few years (median tenure 43 months), a low bill (20 USD a month), phone only for 88% of them. Most common contract: two year (61%). | No retention spend. Offer internet add-ons when the contract renews. |
