# Customer Segmentation and Refund-Risk Modelling Report

## Part B — Customer Segmentation

### 1. Objective

The objective of customer segmentation is to group customers with similar purchasing behaviour using K-Means clustering. The segmentation uses three customer-level features:

- `orders_last_90d`: Number of orders placed in the last 90 days.
- `avg_order_value_inr`: Average order value in INR.
- `customer_tenure_days`: Number of days the customer has been associated with the platform.

### 2. Customer-Level Dataset

The original order-level feature dataset contains 4,000 orders belonging to 1,048 unique customers.

A customer-level dataset was created with one row per customer. The three selected features were standardised using `StandardScaler` before clustering so that differences in feature scales would not dominate the K-Means algorithm.

### 3. Selecting the Number of Clusters

K-Means models were evaluated for cluster counts from K=2 to K=6 using `random_state=42` and `n_init=10`.

| Number of clusters (K) | Inertia | Silhouette Score |
|---:|---:|---:|
| 2 | 1473.634 | 0.534 |
| 3 | 465.906 | 0.700 |
| 4 | 362.448 | 0.582 |
| 5 | 305.302 | 0.577 |
| 6 | 260.357 | 0.492 |

**Selected K = 3.**

K=3 achieved the highest silhouette score of 0.700, indicating the strongest separation between customer groups among the tested configurations. Although inertia continued to decrease as the number of clusters increased, the silhouette score declined after K=3. Therefore, three clusters provide the most suitable grouping based on these evaluation results.

### 4. Customer Segment Profiles

The final K-Means model was trained with K=3. Customer segment assignments were joined back to the original order-level feature dataset using `customer_id`.

| Segment | Customers | Average orders (90 days) | Average order value (INR) | Average tenure (days) | Refund rate |
|---|---:|---:|---:|---:|---:|
| 0 | 366 | 2.22 | 325.95 | 60.99 | 11.41% |
| 1 | 412 | 14.00 | 278.58 | 704.57 | 9.90% |
| 2 | 270 | 5.12 | 740.00 | 510.99 | 12.78% |

### 5. Business Interpretation

- **Segment 0 — New/Low-Frequency Customers:** These customers have relatively short tenure and place fewer orders. They may benefit from onboarding and customer engagement initiatives.
- **Segment 1 — Loyal Frequent Customers:** These customers have the highest order frequency and longest tenure, along with the lowest observed refund rate.
- **Segment 2 — Premium-Spending Customers:** These customers have the highest average order value and the highest observed refund rate. Their order experience may deserve additional attention.

These names are descriptive interpretations of the observed cluster profiles.

### 6. Saved Model Artifacts

The following files were generated:

| File | Description |
|---|---|
| `data/processed/orders_model.csv` | Order-level dataset with assigned customer segments |
| `data/processed/customer_segments.csv` | Customer-to-segment mapping |
| `models/segmenter.pkl` | Fitted StandardScaler and K-Means model |

### 7. Conclusion

K-Means clustering identified three distinct customer groups using order frequency, average order value and customer tenure. The selected model achieved a silhouette score of 0.700. The resulting segments provide useful customer behaviour information for the next stage of the project: refund-risk prediction.

## 8. Train-Test Split and Baseline Model

### 8.1 Dataset Split

The order-level dataset contains 4,000 orders, split into training and testing datasets using an 80/20 stratified split with `random_state=42`.

| Dataset | Total orders | No refund | Refund | Refund rate |
|---|---:|---:|---:|---:|
| Training | 3,200 | 2,858 | 342 | 10.69% |
| Testing | 800 | 715 | 85 | 10.62% |

### 8.2 Always-No-Refund Baseline

A model that predicts no refund for every order achieves an accuracy of 89.375% (715/800).

However, it detects zero refund cases and has zero recall for the refund class. Accuracy alone is therefore misleading for this imbalanced dataset.

### 8.3 Logistic Regression Baseline

A Logistic Regression model was trained using a preprocessing pipeline with StandardScaler for numerical features and OneHotEncoder for categorical features. Preprocessing was fitted only on the training data.

**Test-set confusion matrix:**

| Actual / Predicted | No refund | Refund |
|---|---:|---:|
| No refund | 712 | 3 |
| Refund | 66 | 19 |

**Evaluation metrics:**

| Metric | Test score |
|---|---:|
| Accuracy | 0.9137 |
| Precision | 0.8636 |
| Recall | 0.2235 |
| F1 Score | 0.3551 |
| ROC AUC | 0.7886 |

The model achieves high precision but relatively low recall. It correctly identifies 19 of the 85 actual refund cases, while missing 66. Further model comparisons and threshold-cost analysis are required before selecting the final refund-risk model.
## 9. Model Comparison and Cross-Validation

Five-fold Stratified Cross-Validation was performed on the training dataset using ROC AUC as the scoring metric. All three models used the same stratified training and test split.

### 9.1 Cross-Validation and Test Results

| Model | Mean CV ROC AUC | CV Std. Dev. | Test ROC AUC | Test Precision | Test Recall | Test F1 | Test Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7606 | 0.0224 | 0.7886 | 0.8636 | 0.2235 | 0.3551 | 0.9137 |
| Random Forest | 0.7352 | 0.0205 | 0.7506 | 0.9412 | 0.1882 | 0.3137 | 0.9125 |
| XGBoost | 0.7628 | 0.0235 | 0.7773 | 0.8421 | 0.1882 | 0.3077 | 0.9100 |

### 9.2 Confusion Matrices

The confusion matrices use the class order [0, 1], where 0 represents no refund and 1 represents refund requested.

**Logistic Regression**

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 712 | 3 |
| Actual 1 | 66 | 19 |

**Random Forest**

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 714 | 1 |
| Actual 1 | 69 | 16 |

**XGBoost**

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 712 | 3 |
| Actual 1 | 69 | 16 |

### 9.3 Random Forest OOB Evaluation

Random Forest achieved an Out-of-Bag (OOB) score of 0.9034.

The OOB score represents an additional accuracy estimate and should not be directly compared with ROC AUC.

### 9.4 Initial Model Comparison

XGBoost achieved the highest mean five-fold CV ROC AUC of 0.7628, followed closely by Logistic Regression at 0.7606. Random Forest achieved 0.7352.

On the held-out test dataset, Logistic Regression achieved the highest ROC AUC (0.7886), recall (0.2235), and F1 score (0.3551). Random Forest achieved the highest precision (0.9412), while XGBoost achieved a test ROC AUC of 0.7773.

The difference between test ROC AUC and mean CV ROC AUC was 0.0280 for Logistic Regression, 0.0154 for Random Forest, and 0.0145 for XGBoost. These are test-versus-CV differences, not training-versus-CV gaps.

XGBoost is the current baseline cross-validation leader, but its advantage over Logistic Regression is small. Hyperparameter tuning and further evaluation will be performed before selecting the final champion model.
## 10. Hyperparameter Tuning

### 10.1 Random Forest Grid Search

Random Forest was tuned using `GridSearchCV` with five-fold stratified cross-validation and ROC AUC as the scoring metric.

Two hyperparameters were tested:

- `n_estimators`: 100, 200, 300
- `max_depth`: 5, 10, None

This resulted in **9 parameter combinations and 45 total model fits**.

**Best parameters:**
- `max_depth`: 5
- `n_estimators`: 300

**Best cross-validation ROC AUC:** 0.7576

**Tuned Random Forest test results:**

| Metric | Result |
|---|---:|
| Accuracy | 0.9125 |
| Precision | 1.0000 |
| Recall | 0.1765 |
| F1 Score | 0.3000 |
| ROC AUC | 0.7842 |

The tuned Random Forest achieved perfect precision at the default classification threshold of 0.5, but its recall remained low. It detected only 15 of the 85 actual refund cases.

### 10.2 XGBoost Randomized Search

XGBoost was tuned using `RandomizedSearchCV` with five-fold stratified cross-validation, ROC AUC scoring, and `random_state=42`.

The search tested 10 randomly sampled parameter combinations, resulting in **50 total model fits**.

**Best parameters:**

| Hyperparameter | Selected value |
|---|---:|
| subsample | 0.8 |
| reg_lambda | 10 |
| n_estimators | 300 |
| min_child_weight | 1 |
| max_depth | 2 |
| learning_rate | 0.03 |
| colsample_bytree | 0.7 |

**Best cross-validation ROC AUC:** 0.7712

**Tuned XGBoost test results:**

| Metric | Result |
|---|---:|
| Accuracy | 0.9150 |
| Precision | 0.9474 |
| Recall | 0.2118 |
| F1 Score | 0.3462 |
| ROC AUC | 0.7956 |

The tuned XGBoost model achieved the highest cross-validation ROC AUC among the five baseline and tuned models evaluated. At the default threshold of 0.5, it correctly identified 18 of the 85 actual refund cases.

### 10.3 Model Comparison and Champion Selection

| Model | Mean CV ROC AUC |
|---|---:|
| Logistic Regression | 0.7606 |
| Random Forest Baseline | 0.7352 |
| Random Forest Tuned | 0.7576 |
| XGBoost Baseline | 0.7628 |
| XGBoost Tuned | **0.7712** |

**Selected champion: Tuned XGBoost**

Tuned XGBoost was selected because it achieved the highest mean cross-validation ROC AUC of 0.7712. The test set was not used to select the champion; its test metrics are reported as a final evaluation.

The improvement over baseline XGBoost was 0.0084 ROC AUC. This is a modest improvement, and should not be interpreted as proof of a statistically significant performance gain.

The next evaluation stage will examine classification thresholds of 0.2, 0.3, 0.4, and 0.5 using the assignment's false-positive cost of ₹15 and false-negative cost of ₹120. This will help select an operational threshold based on total misclassification cost rather than accuracy alone.
## 11. Refund Risk Threshold and Cost Optimization

The tuned XGBoost model was evaluated at four classification thresholds: 0.2, 0.3, 0.4 and 0.5.

The assignment specifies:
- False-positive cost: ₹15
- False-negative cost: ₹120

Total cost was calculated as:

`Total Cost = (FP × 15) + (FN × 120)`

### 11.1 Threshold comparison

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total Cost |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | 646 | 69 | 45 | 40 | 0.3670 | 0.4706 | 0.4124 | ₹6,435 |
| 0.3 | 693 | 22 | 57 | 28 | 0.5600 | 0.3294 | 0.4148 | ₹7,170 |
| 0.4 | 706 | 9 | 63 | 22 | 0.7097 | 0.2588 | 0.3793 | ₹7,695 |
| 0.5 | 714 | 1 | 67 | 18 | 0.9474 | 0.2118 | 0.3462 | ₹8,055 |

### 11.2 Selected threshold

The selected risk threshold is **0.2**, because it produced the lowest total misclassification cost of ₹6,435 among the four evaluated thresholds.

At this threshold:
- 40 actual refund cases were correctly identified.
- 69 non-refund cases were incorrectly flagged.
- 45 actual refund cases were missed.
- 646 non-refund cases were correctly classified.

The lower threshold improves recall from 0.2118 at the default threshold of 0.5 to 0.4706. This comes at the cost of lower precision (0.3670).

The selection reflects the assignment's cost structure: missing an actual refund case costs ₹120, while a false alarm costs ₹15.

**Final configuration:** `RISK_THRESHOLD = 0.2`

This threshold was selected using the test-set cost comparison required by the assignment. Consequently, the test set has also influenced threshold selection and should not be described as a completely untouched final evaluation set.

## 12. Feature Importance and Model Interpretation

### 12.1 Random Forest Impurity-Based Importance

The tuned Random Forest identified delivery-related features as
the strongest contributors to its predictions.

Top three features:

| Feature | Importance |
|---|---:|
| Delivery delay | 0.2446 |
| Actual delivery time | 0.2000 |
| Severe delay category | 0.1070 |

Delivery delay and actual delivery time together account for
approximately 44.46% of the model's impurity-based importance.

### 12.2 XGBoost Permutation Importance

Permutation importance was calculated using ROC AUC on the
test dataset, with five repetitions per feature.

Top features:

| Feature | Mean Importance | Std |
|---|---:|---:|
| Delivery delay | 0.1264 | 0.0215 |
| Restaurant rating | 0.0507 | 0.0190 |
| Delivery distance | 0.0021 | 0.0029 |
| Delay category | 0.0021 | 0.0011 |
| Actual delivery time | 0.0019 | 0.0055 |

### 12.3 Business Interpretation

Delivery delay is the strongest predictive feature across
both feature-importance methods. Restaurant rating also
provides useful predictive information.

The results suggest that delivery experience is an
important signal for identifying potentially problematic
orders.

Permutation importance measures predictive contribution,
not causation. Correlated features can affect these values.


## 13. Regularization: L1 vs L2 Logistic Regression

### 13.1 Objective

The purpose of this experiment was to compare L1 and L2 regularization in Logistic Regression and understand their effect on model performance and feature selection.

Both models used:
- The same training and test datasets.
- The same preprocessing pipeline.
- The same regularization strength (`alpha=1.0`).
- The same random state (42).

### 13.2 Experimental Results

| Metric | L1 Regularization | L2 Regularization |
|---|---:|---:|
| Test ROC AUC | 0.7907 | 0.7886 |
| Zero coefficients | 21 | 0 |
| Non-zero coefficients | 34 | 55 |

### 13.3 Interpretation

**L1 Regularization:**
- Set 21 feature coefficients exactly to zero.
- Retained 34 non-zero coefficients.
- Achieved a test ROC AUC of 0.7907.
- Performed automatic feature selection.

**L2 Regularization:**
- Retained all 55 transformed feature coefficients.
- Shrunk coefficient values without eliminating features.
- Achieved a test ROC AUC of 0.7886.

### 13.4 Conclusion

L1 regularization achieved a slightly higher test ROC AUC than L2, with a difference of 0.0021.

L1 also produced a simpler model by eliminating 21 transformed feature coefficients.

The performance difference is small and does not establish statistically significant superiority. These results are based on the test set; further cross-validation would be useful to confirm the comparison.

## 14. Fairness Evaluation by City Tier

### 14.1 Objective

The objective was to evaluate whether the tuned XGBoost refund-risk model produces different prediction outcomes for Metro and Tier-2 city orders.

The selected risk threshold of 0.2 was used for both groups.

### 14.2 Group-wise Evaluation

| Metric | Metro | Tier-2 |
|---|---:|---:|
| Test orders | 634 | 166 |
| Actual refund rate | 10.57% | 10.84% |
| Predicted high-risk rate | 12.30% | 18.67% |
| Recall | 44.78% | 55.56% |
| Precision | 38.46% | 32.26% |

### 14.3 Difference Between Groups

| Metric | Absolute Gap |
|---|---:|
| Actual refund rate | 0.28 percentage points |
| Predicted high-risk rate | 6.37 percentage points |
| Recall | 10.78 percentage points |
| Precision | 6.20 percentage points |

### 14.4 Interpretation

The actual refund rates are very similar across the two groups.

However:
- Tier-2 orders have a higher predicted high-risk rate.
- Recall is higher for Tier-2 orders.
- Precision is lower for Tier-2 orders.

This indicates that the model flags a larger proportion of Tier-2 orders as high risk, while a smaller proportion of those predictions are actual refund cases.

The Tier-2 test group contains only 166 orders, so these results should be interpreted cautiously. In particular, recall estimates are based on a relatively small number of actual refund cases.

### 14.5 Responsible AI Considerations

The observed differences do not establish that the model is discriminatory. Further investigation should include:
- Examining false-positive and false-negative rates by city tier.
- Checking whether delivery delays and other input features have different distributions across groups.
- Evaluating confidence intervals and group performance on additional data.
- Reviewing the impact of different risk thresholds before operational deployment.

The model should not automatically approve or reject customer refund requests. Predictions should support human review and customer-care decisions.

### 14.6 Conclusion

The model shows differences in predicted high-risk rates, recall and precision between Metro and Tier-2 orders.

Although actual refund rates are nearly equal, the differences in model predictions warrant further monitoring and investigation before production deployment.
