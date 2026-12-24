<p align="center">
  <img src="assets/logo.svg" alt="Churn Analytica logo: a blue telecom tower sending signal waves; the outer wave on the right breaks off in orange and a dot drifts away, a customer leaving" width="168">
</p>

<h1 align="center">Churn Analytica</h1>

<p align="center">
  Which telecom customers are about to leave, why, and who is worth a call:<br>
  a tested, reproducible churn pipeline on the IBM Telco data.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/scikit--learn-1.10-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn 1.10">
  <img src="https://img.shields.io/badge/LightGBM-4.7-2F855A" alt="LightGBM 4.7">
  <img src="https://img.shields.io/badge/Streamlit-1.69-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit 1.69">
  <a href="https://github.com/ahmad-bensalah/Churn-Analytica/actions/workflows/ci.yml"><img src="https://github.com/ahmad-bensalah/Churn-Analytica/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/tests-52-2F855A?logo=pytest&logoColor=white" alt="52 tests">
</p>

<p align="center">
  <a href="#a-month-with-500-calls">Scenario</a>
  ·
  <a href="#architecture">Architecture</a>
  ·
  <a href="#models-and-evaluation">Models</a>
  ·
  <a href="#where-the-model-fails">Failures</a>
  ·
  <a href="#local-setup">Local setup</a>
  ·
  <a href="#limits">Limits</a>
</p>

<br>

A telecom company has 7,043 customers and loses about one in four. Churn
Analytica joins its five customer files, checks them, keeps out every column
that gives the answer away, and scores each customer's risk of leaving. It
then says why, which group the customer belongs to, and what to offer. One
command, `python -m churn run`, rebuilds every number on this page.

## A month with 500 calls

<p align="center">
  <img src="assets/scenario.gif" alt="Three panels. Nour, a retention manager, has 500 calls this month for 7,043 customers and does not know who to call first. Nour asks Churn Analytica who to call first and why; the app ranks everyone by risk, with the reasons. On the test set, the riskiest 7.1% of customers, the share 500 calls cover, include 76.8% who did leave, against 26.5% at random: the top of the list is nearly 3 times richer in churners." width="900">
</p>

A retention manager can make 500 calls this month, out of 7,043 customers.
That is 7.1% of the base. Calling 500 customers at random would reach
churners at the base rate, 26.5%.

The model ranks customers by risk instead. On the test set, which it never
saw in training, the riskiest 7.1% of customers include **20.6%** of all
churners, and **76.8%** of the customers in that group did leave. Contacting
the riskiest 20% catches **51.4%** of churners.

With no call limit, the cost model in `config.yaml` says to contact everyone
above a score of 0.17. That is half the customers, and it catches 88.7% of
churners on the test set. The two answers are both right: the first is for a
fixed budget, the second for a budget set by the expected return.

The app's **Customer risk** page shows one customer's score, its reasons, its
segment and the suggested offer. The **Threshold and cost** page shows what a
given threshold costs and returns.

## At a glance

<p align="center">
  <img src="docs/architecture.gif" alt="Animated diagram, How Churn Analytica Finds Who Is Leaving: five customer files in, a risk score, its reasons and an action out." width="900">
</p>

This animation follows one run of `python -m churn run`. The five files are
merged with no customer lost, checked, and stripped of the columns that are
known only after a customer leaves. On the training set only, four models
are compared and a threshold is set by the cost of an offer against the value
of a lost churner. The test set is then read once. The scores feed the SHAP
reasons, the rules, the segments and the app a retention manager uses. The
detailed design is in the next section.

- **Data**: IBM Telco, 7,043 customers in 5 CSV files, 26.5% churn. 43
  quality checks pass, 2 warn, 0 fail.
- **Leakage**: 6 columns are excluded because they are known only after the
  customer leaves or come from the target. A test fails if one reaches the
  model.
- **Models**: a majority-class baseline, logistic regression, Random Forest
  and LightGBM, compared with 5-fold stratified CV on the training set. The
  three trained models score 0.856 to 0.859 ROC-AUC in CV: no real gap.
- **Choice**: logistic regression. It has the best mean CV PR-AUC (0.682),
  and the rule prefers the simplest model when the folds cannot separate
  them.
- **Threshold**: 0.17, chosen on out-of-fold scores to maximise expected
  value with the costs in `config.yaml`.
- **Segments**: 3 K-Means segments, from 1.0% to 42.6% churn on the test set,
  each with one retention action.
- **Failures**: the model misses 53 of 467 test churners (11.3%), mostly on
  one- and two-year contracts.
- **App**: a Streamlit page per customer (risk, reasons, segment, action) and
  a page to move the threshold and see the cost.

## Architecture

<p align="center">
  <img src="docs/architecture.svg" alt="Pipeline diagram. Five CSV files in data/ go to io.py, which joins them on CustomerID and adds population by zip code, then to quality.py, which checks keys, types, ranges, allowed values and outliers and stops on a failure, then to features.py, which applies the leakage guard and builds 22 features, then to a stratified split: 5,282 training and 1,761 test customers. On the training set only, 5-fold cross-validation compares the majority class, logistic regression, Random Forest and LightGBM; out-of-fold scores and the costs in config.yaml give the threshold; the selection picks the best mean PR-AUC and prefers a simpler model within one standard deviation. The test set is used once, by evaluate.py for ROC-AUC, PR-AUC, Brier, precision, recall, calibration and gains, and by errors.py for missed churners by contract, tenure and segment. explain.py computes SHAP values and IF-THEN rules from a depth-4 tree checked on the test set; segments.py runs K-Means on tenure, bill, add-ons and contract length with k chosen by silhouette. Results go to reports/ (metrics.json, markdown reports, figures) and artifacts/ (fitted model, explainer, segments, test scores). The Streamlit app reads artifacts/ through churn/service.py. One command, python -m churn run, runs every step, and CI runs ruff, the tests and this command on each pull request." width="900">
</p>

The pipeline is a Python package, `churn/`, with one module per step. The
split comes early, and everything after it respects one rule: **decisions are
made on the training set, and the test set is read once, at the end.** The
threshold, the model choice, the rule tree and the segments are all fitted on
the 5,282 training customers. The 1,761 test customers only score them.

| Module | Role |
|---|---|
| `io.py` | Load the 5 CSV files and join them, refusing any lost or duplicated customer |
| `quality.py` | The checks below, and the cleaning rules |
| `features.py` | The feature list, the leaky and dropped columns with their reasons, the guard |
| `models.py` | The four models, each a scikit-learn pipeline |
| `evaluate.py` | Cross-validation, metrics, the cost model, gains, the selection rule |
| `explain.py` | SHAP values and the decision-tree rules |
| `segments.py` | K-Means, silhouette, plain-word profiles and actions |
| `errors.py` | Missed churners by group |
| `pipeline.py` | The end-to-end run behind `python -m churn run` |

## Data and quality

The data is the public IBM Telco customer churn sample: 7,043 customers in
California, split over five files. The files had French names in an earlier
version of this repo; they are renamed to English. The columns are
unchanged.

| File | Contents | Key |
|---|---|---|
| `Telecom_Demographics.csv` | Gender, senior citizen, partner, dependents | `CustomerID` |
| `Telecom_Location.csv` | City, zip code, latitude, longitude | `CustomerID` |
| `Telecom_Services.csv` | Tenure, phone and internet services, contract, billing, charges | `CustomerID` |
| `Telecom_Status.csv` | Churn label and value, churn score, CLTV, churn reason | `CustomerID` |
| `Telecom_Population.csv` | Population by zip code | `Zip Code` |

Before any model is trained, `quality.py` runs 45 checks and writes
[`reports/quality.md`](reports/quality.md). A failed check stops the run.
On this data, 43 pass, 2 warn and 0 fail.

- **Keys and joins.** `CustomerID` is unique in each of the four customer
  files, and all four hold the same 7,043 customers. The merged table has
  7,043 rows: no customer is lost and none is duplicated.
- **Population (warning).** The population file is not one row per zip code.
  It has 7,043 rows, and 1,619 of the 1,652 zip codes carry more than one
  population, up to five different values. A plain join would multiply rows.
  The pipeline joins the median per zip code and keeps `Population` out of
  the model, because a value that changes from row to row for the same place
  cannot be trusted.
- **Total Charges blanks.** `Total Charges` is read as text because 11 rows
  are blank. All 11 customers have a tenure of 0 months: they have not been
  billed yet. Their total is set to 0, not imputed, because 0 is the true
  value.
- **Churn Reason** is empty for the 5,174 customers who stayed, and filled
  for every churner. That is expected, and it is one of the reasons the
  column leaks.
- **Types, allowed values and ranges.** Every category holds only its known
  values, tenure is 0 to 72 months, monthly charges 18.25 to 118.75 USD, and
  the coordinates fall inside California.
- **Consistency.** Every customer without internet has "No internet service"
  on all six add-ons, and every customer without phone service has "No phone
  service" on multiple lines. 27 rows have a `Total Charges` more than 25%
  away from monthly charges times tenure (warning). The median gap is 2.0%,
  which fits prices that change over a contract, so the rows are kept.
- **Outliers.** No tenure or charge value is beyond 1.5 times the
  interquartile range. Population has 124 such values, up to 79,000, another
  reason to leave it out.

### Excluded columns

These columns are known only after a customer leaves, or are built from the
target. A model trained on them would look excellent and be useless on a
customer who has not left yet. `assert_no_leakage` raises an error if any of
them, or the target, reaches the features, and a test checks each one.

| Column | Why it is excluded |
|---|---|
| `Churn Label` | The target itself, as Yes/No. |
| `Churn Reason` | Filled in only after a customer leaves: empty for every customer who stayed. |
| `Churn Score` | Output of IBM's own churn model. Every churner scores 65 or more and no customer who stayed scores above 80, so it nearly gives the answer. |
| `Churn Score Category` | A binned copy of Churn Score. |
| `CLTV` | Customer lifetime value from an undocumented vendor formula, computed at an unknown date. A lifetime value can use how long the customer actually stayed, so it cannot be shown to be free of the outcome. |
| `CLTV Category` | A binned copy of CLTV. |

`CLTV` is the judgment call. It may be harmless, but nothing in the data
documentation shows when or how it was computed, so it stays out of the
model and out of the segments.

Other columns are dropped because they add nothing: `CustomerID`, `Count`
(always 1), `Country` and `State` (always the same), `City` and `Zip Code`
(1,129 and 1,652 values: too sparse, and latitude and longitude carry the
location), `Lat Long` (a text copy of latitude and longitude) and
`Population` (see above).

The model uses 22 features. Six are numbers: tenure, monthly and total
charges, latitude, longitude, and `N Services`, the number of optional
add-ons a customer has. Sixteen are categories: the 4 demographic columns,
the 9 phone and internet service columns, contract, paperless billing and
payment method.

## Models and evaluation

The data is split once, stratified on churn: 5,282 customers for training and
1,761 for testing, both at 26.5% churn. On the training set, each model goes
through 5-fold stratified cross-validation. Every training customer gets an
out-of-fold score, predicted by a model that never saw that customer.

The baselines come first. The majority class predicts that nobody leaves; it
sets the floor (PR-AUC equal to the churn rate). Logistic regression is the
simple model the others must beat. Random Forest and LightGBM are the two
tree ensembles. No model uses class weights: the probabilities stay
calibrated, and the imbalance is handled by the threshold.

**Cross-validation on the training set**, mean ± standard deviation over the
5 folds. Precision and recall are at each model's own cost-based threshold.
The best value in each column is in bold, with ties at the precision shown.

| Model | ROC-AUC | PR-AUC | Brier | Threshold | Precision | Recall |
|---|---|---|---|---|---|---|
| Majority class (baseline) | 0.500 ± 0.000 | 0.265 ± 0.000 | 0.265 ± 0.000 | n/a | n/a | n/a |
| Logistic regression (baseline) | 0.857 ± 0.016 | **0.682 ± 0.042** | **0.131 ± 0.007** | 0.17 | 0.470 ± 0.012 | **0.897 ± 0.019** |
| Random Forest | 0.856 ± 0.016 | 0.678 ± 0.044 | **0.131 ± 0.007** | 0.21 | **0.492 ± 0.016** | 0.877 ± 0.024 |
| LightGBM | **0.859 ± 0.017** | 0.681 ± 0.046 | 0.132 ± 0.009 | 0.16 | 0.483 ± 0.012 | 0.894 ± 0.027 |

**Test set**, read once, at the threshold chosen in cross-validation.

| Model | ROC-AUC | PR-AUC | Brier | Precision | Recall | Net value per customer |
|---|---|---|---|---|---|---|
| Majority class (baseline) | 0.500 | 0.265 | 0.265 | n/a | n/a | 0.00 USD |
| Logistic regression (baseline) | 0.855 | 0.650 | 0.133 | 0.467 | **0.887** | 38.29 USD |
| Random Forest | 0.852 | 0.659 | 0.133 | **0.486** | 0.872 | 38.61 USD |
| LightGBM | **0.859** | **0.668** | **0.132** | 0.479 | 0.884 | **38.82 USD** |

The honest reading: **the three trained models are equal within the noise.**
The gaps between them are smaller than one fold-to-fold standard deviation.
The tree ensembles do not find much that a linear model misses on these 22
columns.

**Which model.** The rule was fixed before the test set was read: take the
best mean CV PR-AUC, then prefer a simpler model if its PR-AUC is within one
standard deviation of the best. Logistic regression has the best CV PR-AUC
anyway, so it is selected. On the test set LightGBM is slightly ahead (0.668
vs 0.650 PR-AUC, 38.82 vs 38.29 USD per customer). Switching now would mean
choosing on the test set, so the choice stays. PR-AUC is the selection metric
because, with 26.5% churners, it measures how clean the top of the ranking is,
which is what a retention team uses.

**Threshold and cost.** A threshold of 0.5 has no business meaning. The cost
model in [`config.yaml`](config.yaml) states three assumptions: an offer costs
50 USD, a lost churner costs 900 USD (about 12 months of the average
churner's bill, 74.44 USD a month), and an offer keeps 30% of the churners
who get it. Contacting a customer pays off when the chance that they leave is
above 50 / (0.30 × 900) = 18.5%. The pipeline scans thresholds from 0.01 to
0.99 on the out-of-fold scores and keeps the one with the highest expected
value: 0.17.

<p align="center">
  <img src="reports/figures/profit_curve.png" alt="Expected value per customer against the decision threshold for logistic regression, on out-of-fold training scores. The curve rises from 26 USD at threshold 0.01 to a peak of 39.0 USD at 0.17, stays flat to about 0.25, then falls to 0 near 0.87." width="640">
</p>

On the test set, that threshold is worth 38.29 USD per customer, against
21.60 USD for contacting everyone and 0 for contacting no one. The curve is
flat between about 0.10 and 0.25, so the exact threshold matters less than
the cost assumptions. The app's second page lets you change them.

**Calibration.** A Brier score of 0.133 and the calibration plot show that
the scores can be read as probabilities: customers scored around 0.6 leave
about 60% of the time. That matters, because the cost model multiplies them
by money.

<p align="center">
  <img src="reports/figures/calibration.png" alt="Calibration plot on the test set for logistic regression, Random Forest and LightGBM. All three curves follow the diagonal closely from 0 to 0.8, with small wiggles around 0.3 to 0.45." width="420">
  <img src="reports/figures/gains.png" alt="Cumulative gains curve on the test set for logistic regression. The top 10% of customers by risk hold 28% of churners, the top 20% hold 51% and the top 30% hold 68%, well above the random diagonal." width="420">
</p>

**Lift and gains.** Ranking the test customers by score, the riskiest 10%
hold 27.6% of churners, the riskiest 20% hold 51.4%, and the riskiest 30%
hold 67.9%.

### Why a customer is at risk

SHAP values split each score into one contribution per feature, in log-odds.
Averaged over the test set, the largest contributions come from tenure
(1.13), dependents (0.59), internet service (0.50), contract (0.50), monthly
charges (0.45) and total charges (0.44).

<p align="center">
  <img src="reports/figures/shap_global.png" alt="Bar chart of mean absolute SHAP value per feature on the test set. Tenure Months is first at about 1.13, followed by Dependents, Internet Service, Contract, Monthly Charges and Total Charges between 0.44 and 0.59; Gender is last, near 0." width="560">
</p>

Three test customers, picked by rule, show single explanations
([`reports/figures/`](reports/figures/)):

- **Caught**, 5178-LMXOP, score 0.87, left. One month of tenure (+1.63),
  fibre optic (+0.55), no dependents (+0.41), month-to-month (+0.41).
- **Missed**, 9420-LOJKX, score 0.168, just under 0.17, left. Fifteen months
  of tenure (+0.90) and fibre optic (+0.55) push up, but having dependents
  (−1.17) pulls the score under the line.
- **Safe**, 4277-BWBML, score 0.001, stayed. 72 months of tenure (−2.07),
  dependents (−1.17), a two-year contract (−0.85).

One caution: tenure, monthly charges and total charges are correlated (total
is close to monthly times tenure). A linear model shares their effect, so a
high monthly bill can show a negative contribution next to a large positive
one for short tenure. Read these three together.

### Rules a person can apply

A decision tree of depth 4, with at least 100 customers per leaf, is fitted on
the training set. Its leaves where at least half of the customers left become
IF-THEN rules. Each rule is then checked on the test set
([`reports/rules.md`](reports/rules.md)). Test churn is 26.5% overall.

| Rule | Train customers | Train churn | Test customers | Test churn |
|---|---|---|---|---|
| Month-to-month, fibre optic, tenure ≤ 15.5 months, total charges ≤ 120 USD | 182 | 85.7% | 56 | 89.3% |
| Month-to-month, fibre optic, tenure ≤ 15.5 months, total charges > 120 USD | 597 | 65.0% | 201 | 61.2% |
| Month-to-month, not fibre optic, no tech support, tenure ≤ 3.5 months | 237 | 55.7% | 67 | 59.7% |

All three hold on the test set, within 4 points of their training rate.

## Segments and actions

The segments use behaviour only: tenure, monthly charges, number of add-ons
and contract length in months (1, 12 or 24). They are standardised, and
K-Means is fitted on the training set for k = 2 to 8. k = 3 has the highest
silhouette score, 0.401. With only the first three features, the silhouette
picked k = 2. Contract length is a commitment the customer chose, so it
belongs with the other behaviour.

| Segment | Profile | Churn (train) | Churn (test) | Action |
|---|---|---|---|---|
| New and uncommitted (2,720) | Median tenure 10 months, 70 USD a month, 1 add-on; 95% month-to-month | 42.5% | 42.6% | In the first year, offer a discounted 12-month contract with three months of tech support included. |
| Loyal, high value (1,704) | Median tenure 60 months, 91 USD a month, 4 add-ons; most often two-year (44%) | 13.3% | 13.5% | Protect at renewal: a free add-on or a price lock before the contract ends. No blanket discount. |
| Loyal, low spend (858) | Median tenure 43 months, 20 USD a month; 88% have phone only; most often two-year (61%) | 2.3% | 1.0% | No retention spend. Offer internet add-ons when the contract renews. |

Customer counts are training customers. The descriptions are generated from
the segment medians; the actions are written by hand from those profiles,
because choosing an offer is a business judgment, not a model output.

<p align="center">
  <img src="reports/figures/segments.png" alt="Left: silhouette score by k from 2 to 8, highest at k = 3 with 0.40. Right: training customers by tenure and monthly charges, coloured by segment: New and uncommitted with 42% churn at short tenure, Loyal high value with 13% churn at long tenure and high bills, Loyal low spend with 2% churn along the 20 to 25 USD band." width="900">
</p>

## Where the model fails

At the threshold of 0.17, the model misses 53 of the 467 churners in the test
set (11.3%). The tables are in [`reports/errors.md`](reports/errors.md).

1. **Churners on long contracts are almost never caught.** All 10 churners on
   two-year contracts are missed, and 18 of 43 on one-year contracts (41.9%).
   On month-to-month, only 25 of 414 are missed (6.0%). The contract weighs so
   much in the score that a customer on a long contract rarely crosses 0.17.
2. **Long-time customers who leave are missed.** In the 49 to 72 month band,
   17 of 44 churners are missed (38.6%), against 16 of 251 (6.4%) in the
   first year. Half of all misses (26 of 53) are in the "Loyal, high value"
   segment.
3. **Dependents hide churners.** 20 of the 31 churners with dependents are
   missed (64.5%). Having dependents lowers the score by about 1.17 log-odds,
   as the missed customer above shows.
4. **DSL churners are harder than fibre churners.** 31 of 116 DSL churners
   are missed (26.7%), against 16 of 321 on fibre (5.0%). DSL customers make up
   58.5% of all misses.
5. **The misses are not near misses.** Their mean score is about 0.10 in
   every group, well under 0.17. Lowering the threshold a little would not
   catch them; it would add many wasted offers first.

The columns describe a contract, not what happens to the customer: no
complaints, support calls, price changes or competitor offers. A churner who
looks like a loyal customer on paper is invisible to any model built on these
columns. That is a data gap, not a tuning problem.

## Screenshots

<table>
  <tr>
    <td width="50%" valign="top">
      <b>Customer risk</b><br>
      One test customer: the score, the decision, the main SHAP reasons, the
      segment and the suggested action.<br><br>
      <img src="assets/screenshots/customer.png" alt="Customer risk page for customer 5178-LMXOP: churn risk 87%, decision Contact, left in the data Yes; a table and bar chart of the main SHAP reasons led by Tenure Months = 1; segment 1, New and uncommitted, with 42% churn and the suggested action of a discounted 12-month contract with three months of tech support.">
    </td>
    <td width="50%" valign="top">
      <b>Threshold and cost</b><br>
      Change the costs and the threshold, and see who is contacted and what it
      is worth on the test set.<br><br>
      <img src="assets/screenshots/threshold.png" alt="Threshold and cost page: offer cost 50 USD, value lost 900 USD, 30% of contacted churners kept, threshold 0.17; 887 customers contacted, 414 churners caught with 89% recall, 473 wasted offers at 47% precision, net value 67,430 USD with 53 churners missed; below, the net value curve by threshold.">
    </td>
  </tr>
</table>

Rebuild them with the app running:
`CHROMIUM=/path/to/chrome uv run --with playwright python scripts/screenshots.py`.

## Local setup

Python 3.12.

```bash
git clone https://github.com/ahmad-bensalah/Churn-Analytica.git
cd Churn-Analytica
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Or, with [uv](https://docs.astral.sh/uv/) and the locked versions in
`uv.lock`: `uv sync --extra dev`, then prefix the commands below with
`uv run`.

Run the whole pipeline. It takes about 15 seconds and writes `reports/` and
`artifacts/`:

```bash
python -m churn run
```

Start the app, which reads `artifacts/`:

```bash
streamlit run app.py
```

| Service | URL |
|---|---|
| Streamlit app | http://localhost:8501 |

`python -m churn tables` prints the two results tables above from
`reports/metrics.json`. A test checks that this README holds them unchanged.
All random steps use the seed in `config.yaml` (42), and `metrics.json` is
rounded to 6 decimals, so a rerun on the same machine gives the same file.
Another platform may differ in the last decimals.

The exploration notebook, [`notebooks/exploration.ipynb`](notebooks/exploration.ipynb),
is a short tour of the data that calls the package.

## Configuration

Everything a run depends on is in [`config.yaml`](config.yaml).

| Setting | Purpose |
|---|---|
| `seed` | One seed for the split, the folds, the models and K-Means (42) |
| `test_size`, `n_folds` | The 25% test set and the 5 CV folds |
| `costs.offer_cost` | Cost of one retention offer (50 USD, an assumption) |
| `costs.value_lost` | Value lost when a churner leaves (900 USD, an assumption) |
| `costs.save_rate` | Share of contacted churners an offer keeps (0.30, an assumption) |
| `gains_at`, `call_budget` | The contact shares and the 500-call budget reported for lift |
| `rules` | Depth, leaf size and churn-rate cut-off of the rule tree |
| `segments` | The range of k tried by K-Means |

No secrets or API keys are needed.

## Verification

```bash
ruff check . && ruff format --check .
pytest
```

The 52 tests need no service and run in about 5 seconds. They cover the
merge (no lost or duplicated customer, refusal on a missing or duplicated
key), the leakage guard (each leaky column refused), each kind of quality
failure, the metrics and their shapes, segments, error analysis, and the
README tables against `reports/metrics.json`. GitHub Actions runs the same
lint and tests, then `python -m churn run`, on every push and pull request.

## Layout

| Path | Contents |
|---|---|
| [`churn/`](churn/) | The package: io, quality, features, models, evaluate, explain, segments, errors, pipeline, the CLI and the app service |
| [`app.py`](app.py), [`app_pages/`](app_pages/) | The Streamlit app |
| [`data/`](data/) | The 5 IBM Telco CSV files |
| [`reports/`](reports/) | `metrics.json`, the quality, rules, segments and errors reports, and the figures |
| [`tests/`](tests/) | pytest tests for the merge, the leakage guard, the quality rules, the metrics and the README tables |
| [`notebooks/`](notebooks/) | The exploration notebook |
| [`docs/`](docs/) | The architecture diagram (SVG) and its animation (GIF) |
| [`assets/`](assets/) | The logo, the scenario GIF, the screenshots, and the sources of both GIFs in `assets/src/` |
| [`scripts/`](scripts/) | The screenshot script |
| `config.yaml` | Seed, split, costs, rule tree and segment settings |
| `pyproject.toml`, `uv.lock` | Pinned dependencies, and the full lock for uv |
| `.github/workflows/ci.yml` | Lint, tests and a full run on each pull request |

## Built with

Python 3.12, pandas 3.1, scikit-learn 1.10, LightGBM 4.7, SHAP 0.54,
matplotlib 3.11, Streamlit 1.69, pytest 9.2, ruff 0.17 and GitHub Actions.

## Limits

- **Public sample data.** The IBM Telco data is a fictional company's sample,
  widely used for teaching. The results describe this sample, not a real
  operator.
- **No real business costs.** The offer cost, the value of a churner and the
  share an offer keeps are assumptions in `config.yaml`. The threshold and
  every value in USD follow from them. With real figures they would change.
- **A snapshot, not a time series.** Each customer appears once, with a status
  at one date. There is no way to predict churn some months ahead, or to test
  the model on a later period. A real deployment would need dated snapshots
  and a time-based split.
- **The features describe the contract, not the customer's experience.** No
  usage, complaints or support history. This limits every model here, as the
  failure analysis shows.
- **The retention effect is not measured.** Whether an offer keeps a customer
  can only be learned from an experiment, such as a randomised holdout of
  contacted customers.
- **One fixed set of hyperparameters per model.** The models were not tuned.
  Given how close the three are, tuning would be unlikely to change the
  conclusion, but this is not tested.
