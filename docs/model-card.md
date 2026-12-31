# Model card: telecom churn

**Purpose:** rank current customers by risk of leaving, to decide who gets a retention offer.
**Not for:** refusing service, changing prices, or any decision that harms a customer.

**Data:** IBM Telco Customer Churn sample, 7,043 customers, 26.5 % left. 11 customers with tenure 0 had
no total charges (set to 0). It is a sample dataset with no dates, so we cannot test on "future" customers.

**Model:** logistic regression, chosen because no other candidate was more than 0.01 better
(5-fold CV PR-AUC: logistic 0.669, balanced 0.667, random forest 0.672, gradient boosting 0.672).
Split 60/20/20, seed 42. Threshold 0.16, chosen on validation data assuming a missed churner costs 500 and
an unneeded offer costs 100. **These costs are assumptions.**

| Test set (1,409 rows) | Contact everybody (baseline) | Model |
|---|---|---|
| PR-AUC | 0.265 | 0.646 |
| ROC-AUC | 0.500 | 0.840 |
| Precision | 0.265 | 0.443 |
| Recall | 1.000 | 0.890 |
| F1 | 0.420 | 0.592 |
| Accuracy | 0.265 | 0.674 |
| Assumed cost | 103,500 | 62,300 |

Accuracy is low on purpose: with a low threshold we accept extra offers to miss fewer churners.

**Main factors:** tenure, total charges, internet service, contract, payment method. They show what the
model uses, not what causes churn. Tenure and total charges are correlated, which splits their importance.

**Bias check (test set)**

| Group | Rows | Recall | Precision |
|---|---|---|---|
| Female | 716 | 0.897 | 0.429 |
| Male | 693 | 0.884 | 0.459 |
| Not senior | 1175 | 0.867 | 0.417 |
| Senior | 234 | 0.958 | 0.532 |

Senior customers are flagged differently; their group is small. Gender and age group are model inputs:
ask whether your company may use them before real use. This check is not a fairness audit.

**Limits:** one company, one moment in time; no usage or support history; probabilities were not
separately calibrated (Brier 0.139); retraining on new data needs new outcomes.