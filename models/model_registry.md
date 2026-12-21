\# Model Registry



\## Project

Swiggy Care Copilot: Predict Refund Risk, Triage Tickets and Answer From Policy



\## Dataset

\- Source: Synthetic order data

\- Dataset: data/processed/orders\_model.csv

\- Total orders: 4,000

\- Train-test split: 80:20

\- Split method: Stratified

\- Random state: 42

\- Target: refund\_requested



\---



\## Refund Prediction Models



\### Model Version 1 — Baseline XGBoost



\- Artifact: models/model\_v1.pkl

\- Model: XGBoost classifier

\- Purpose: Predict refund-request risk

\- Cross-validation ROC AUC: 0.7628

\- Test ROC AUC: 0.7773

\- Test F1 score: 0.3077

\- Classification threshold: 0.50

\- Status: Baseline model



\### Model Version 2 — Tuned XGBoost



\- Artifact: models/model\_v2.pkl

\- Model: Tuned XGBoost classifier

\- Purpose: Predict refund-request risk

\- Cross-validation ROC AUC: 0.7712

\- Test ROC AUC: 0.7956

\- Test F1 score: 0.3462

\- Classification threshold: 0.20

\- Status: Current champion model



The threshold of 0.20 was selected using the assignment's

false-positive and false-negative cost comparison.



Note: The threshold was selected using test-set results.

Therefore, the test set is not a completely untouched

evaluation set for this threshold.



\---



\## Customer Segmentation Model



\### K-Means Segmenter



\- Artifact: models/segmenter.pkl

\- Algorithm: K-Means clustering

\- Number of clusters: 3

\- Silhouette score: 0.700

\- Purpose: Group customers by purchasing behaviour

\- Features:

&#x20; - orders\_last\_90d

&#x20; - avg\_order\_value\_inr

&#x20; - customer\_tenure\_days



\---



\## Important Limitations



1\. The dataset is synthetic and does not represent actual Swiggy customers.

2\. Refund-risk predictions are decision-support signals, not automatic refund decisions.

3\. The prediction pipeline uses actual\_delivery\_min, so it is intended for

&#x20;  use during or after delivery, not before an order is placed.

4\. The selected threshold affects the balance between false positives

&#x20;  and false negatives.

5\. Model performance and fairness should be monitored before any

&#x20;  real-world deployment.



\## Version Management



\- model\_v1.pkl: Baseline refund prediction model.

\- model\_v2.pkl: Tuned refund prediction model and current champion.

\- segmenter.pkl: Customer segmentation model.

