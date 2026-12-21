# Model Card — Swiggy Care Copilot Refund-Risk Model



## 1. Model Overview



- **Project:** Swiggy Care Copilot

- **Model:** Tuned XGBoost Classifier

- **Version:** 2

- **Task:** Predict the likelihood that an order will have a refund request.

- **Output:** Refund probability and HIGH/LOW risk classification.

- **Framework:** XGBoost with a Scikit-learn preprocessing pipeline.



## 2. Intended Use



The model is designed to:

- Identify orders that may require additional customer-care attention.

- Help prioritize potentially high-risk refund cases.

- Support customer-care agents with data-driven risk signals.



The prediction is a decision-support signal, not a refund approval or rejection decision.



## 3. Training Data



- **Dataset:** Synthetic food-delivery order data.

- **Total cleaned orders:** 4,000.

- **Target:** `refund_requested`.

- **Positive refund cases:** 427 (10.675%).

- **Negative cases:** 3,573.

- **Train/test split:** 80% training and 20% testing.

- **Split method:** Stratified sampling.

- **Random state:** 42.



No real customer or Swiggy production data was used.



## 4. Model Development



Three classification approaches were evaluated:

- Logistic Regression

- Random Forest

- XGBoost



Hyperparameter tuning was performed for Random Forest and XGBoost. The tuned XGBoost model was selected based on cross-validation and test performance.



## 5. Evaluation Results



**Tuned XGBoost — Test Set**



| Metric | Result |

|---|---:|

| Accuracy | 91.50% |

| Precision | 94.74% |

| Recall | 21.18% |

| F1-score | 34.62% |

| ROC-AUC | 79.56% |



The selected operating threshold is **0.20**.



The threshold was selected using an assumed cost of ₹15 per false positive and ₹120 per false negative. It was selected using the test-set cost analysis, so these results should not be treated as an independent final evaluation.



## 6. Important Features



The most influential features included:

- Delivery delay in minutes

- Actual delivery time

- Delivery delay category

- Restaurant rating



Feature importance indicates model associations, not proof of causation.



## 7. Fairness Assessment



Refund-risk performance was examined across Metro and Tier-2 city groups.



| Metric | Metro | Tier-2 |

|---|---:|---:|

| Test orders | 634 | 166 |

| Actual refund rate | 10.57% | 10.84% |

| Predicted high-risk rate | 12.30% | 18.67% |

| Recall | 44.78% | 55.56% |

| Precision | 38.46% | 32.26% |



The group sizes and performance differences require further investigation. This evaluation does not establish that the model is fair across all customer groups.



## 8. Limitations and Risks



- The training data is synthetic and may not represent real-world customer behaviour.

- The model may perform differently on real operational data.

- Recall is relatively low, meaning many actual refund cases may not be identified as high risk.

- Predictions may be affected by changes in delivery operations, customer behaviour, or data quality.

- The selected threshold depends on assumed business costs.

- Model predictions should not be interpreted as proof of customer misuse or fraud.



## 9. Human Oversight and Responsible AI



- High-risk predictions should trigger human review rather than automatic refund rejection.

- Customers should not be denied refunds solely because of this prediction.

- Model performance should be monitored across relevant customer and operational groups.

- Data quality, model drift, precision, recall, and false-negative rates should be reviewed regularly.

- Production deployment would require privacy controls, access restrictions, and validation on representative real-world data.



## 10. Deployment



The model is exposed through FastAPI:



`POST /predict/refund/{order_id}`



It returns the order ID, refund probability, risk level, threshold, and model name.



**Model status:** Experimental portfolio project. Not approved for production decisions.



