# Exploratory Data Analysis Findings

## 1. Dataset Overview
The raw orders dataset contains 4,080 rows and 21 columns. It contains 80 exact duplicate records.

## 2. Missing Values
- restaurant_rating: 169 missing values
- customer_age: 195 missing values

## 3. Distribution and Skewness
The order_value_inr feature has the highest positive skewness (12.34), followed by actual_delivery_min (2.63). This indicates right-skewed distributions.

## 4. Outlier Analysis
IQR analysis identified:
- order_value_inr: 421 outliers
- delivery_distance_km: 106 outliers
- actual_delivery_min: 108 outliers
- restaurant_rating: 13 outliers

Outliers will be retained during cleaning rather than deleted.

## 5. Refund Correlation
actual_delivery_min has the strongest positive correlation with refund_requested (0.334). restaurant_rating has a negative correlation (-0.120).

Correlation does not imply causation.

## 6. Refund Rate Analysis
- Metro: 10.06%
- Tier-2: 13.13%
- Clear weather: 9.79%
- Rainy weather: 14.47%

Refund rates across payment modes range from approximately 10.01% to 12.07%.

## 7. Refund Rate by Delivery Delay Category

The refund rate increases as delivery delays become more severe.

| Delivery Category | Refund Rate |
|---|---:|
| On Time | 2.80% |
| Slight Delay | 5.28% |
| Moderate Delay | 14.60% |
| Severe Delay | 42.47% |

Key observations:
- On-time orders have the lowest refund rate.
- Slightly delayed orders have a refund rate of 5.28%.
- Moderately delayed orders have a refund rate of 14.60%.
- Severely delayed orders have the highest refund rate at 42.47%.

This suggests a strong relationship between delivery delays and refund requests in the synthetic dataset. However, correlation does not establish causation.

## 8. Key Findings

1. High order values and long delivery times have strongly right-skewed distributions.
2. Delivery time is the strongest numerical correlate of refund requests.
3. Tier-2 cities and rainy weather show higher observed refund rates.
4. Refund rates increase substantially with delivery-delay severity.
5. Missing values and duplicate records must be handled before modelling.
6. Statistical outlier flags will be retained as features rather than deleting observations.

