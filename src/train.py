import joblib
from pathlib import Path

import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    GridSearchCV,
    RandomizedSearchCV
)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


if __name__ == "__main__":

    # 1. Load dataset
    df = pd.read_csv("data/processed/orders_model.csv")

    # 2. Separate features and target
    X = df.drop(
        columns=["refund_requested", "order_id", "customer_id", "order_date"]
    )

    y = df["refund_requested"]

    # 3. Identify feature types
    numerical_features = [
        "order_hour",
        "items_count",
        "order_value_inr",
        "delivery_distance_km",
        "promised_eta_min",
        "actual_delivery_min",
        "restaurant_rating",
        "customer_age",
        "customer_tenure_days",
        "orders_last_90d",
        "avg_order_value_inr",
        "is_delayed",
        "delivery_delay_min"
    ]

    categorical_features = [
        "city",
        "city_tier",
        "cuisine_category",
        "membership_level",
        "payment_mode",
        "weather",
        "is_high_value_order",
        "delay_category",
        "customer_activity",
        "order_time_category",
        "segment"
    ]

    # 4. Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # 5. Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ]
    )

    # 6. Define models
    logistic_model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000))
        ]
    )

    random_forest_model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42,
                    oob_score=True,
                    n_jobs=-1
                )
            )
        ]
    )

    xgboost_model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=150,
                    max_depth=3,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=1
                )
            )
        ]
    )

    models = {
        "Logistic Regression": logistic_model,
        "Random Forest": random_forest_model,
        "XGBoost": xgboost_model
    }

    # 7. Five-fold stratified cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    print("\n========== FIVE-FOLD CROSS-VALIDATION ==========")

    for name, model in models.items():

        cv_scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="roc_auc",
            n_jobs=1
        )

        print(f"\n{name}")
        print("Fold ROC AUC scores:", cv_scores.round(4))
        print("Mean ROC AUC:", round(cv_scores.mean(), 4))
        print("Standard deviation:", round(cv_scores.std(), 4))

    # 8. Train and evaluate each model on test data
    print("\n========== TEST SET MODEL RESULTS ==========")

    for name, model in models.items():

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        print(f"\n========== {name} ==========")

        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

        print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
        print("Precision:", round(precision_score(y_test, y_pred, zero_division=0), 4))
        print("Recall:", round(recall_score(y_test, y_pred, zero_division=0), 4))
        print("F1 Score:", round(f1_score(y_test, y_pred, zero_division=0), 4))
        print("ROC AUC:", round(roc_auc_score(y_test, y_prob), 4))

        if name == "Random Forest":
            rf_classifier = model.named_steps["classifier"]
            print("OOB Score:", round(rf_classifier.oob_score_, 4))

    # 9. Random Forest Hyperparameter Tuning
    print("\n========== RANDOM FOREST GRID SEARCH ==========")

    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    random_state=42,
                    n_jobs=1
                )
            )
        ]
    )

    rf_param_grid = {
        "classifier__n_estimators": [100, 200, 300],
        "classifier__max_depth": [5, 10, None]
    }

    rf_grid_search = GridSearchCV(
        estimator=rf_pipeline,
        param_grid=rf_param_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=1,
        verbose=1
    )

    rf_grid_search.fit(X_train, y_train)

    print("\nTotal parameter combinations:", len(rf_grid_search.cv_results_["params"]))
    print("Best parameters:", rf_grid_search.best_params_)
    print("Best CV ROC AUC:", round(rf_grid_search.best_score_, 4))

    best_rf_model = rf_grid_search.best_estimator_

    rf_tuned_pred = best_rf_model.predict(X_test)
    rf_tuned_prob = best_rf_model.predict_proba(X_test)[:, 1]

    print("\nTuned Random Forest Test Results")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, rf_tuned_pred, labels=[0, 1]))

    print("Accuracy:", round(accuracy_score(y_test, rf_tuned_pred), 4))
    print("Precision:", round(precision_score(y_test, rf_tuned_pred, zero_division=0), 4))
    print("Recall:", round(recall_score(y_test, rf_tuned_pred, zero_division=0), 4))
    print("F1 Score:", round(f1_score(y_test, rf_tuned_pred, zero_division=0), 4))
    print("ROC AUC:", round(roc_auc_score(y_test, rf_tuned_prob), 4))

    # 10. XGBoost Hyperparameter Tuning
    print("\n========== XGBOOST RANDOMIZED SEARCH ==========")

    xgb_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=1
                )
            )
        ]
    )

    xgb_param_distributions = {
        "classifier__n_estimators": [100, 150, 200, 300],
        "classifier__max_depth": [2, 3, 4, 5],
        "classifier__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "classifier__subsample": [0.7, 0.8, 1.0],
        "classifier__colsample_bytree": [0.7, 0.8, 1.0],
        "classifier__min_child_weight": [1, 3, 5],
        "classifier__reg_lambda": [1, 5, 10]
    }

    xgb_random_search = RandomizedSearchCV(
        estimator=xgb_pipeline,
        param_distributions=xgb_param_distributions,
        n_iter=10,
        scoring="roc_auc",
        cv=cv,
        random_state=42,
        n_jobs=1,
        verbose=1
    )

    xgb_random_search.fit(X_train, y_train)

    print(
        "\nTotal parameter combinations tested:",
        len(xgb_random_search.cv_results_["params"])
    )

    print("Best parameters:", xgb_random_search.best_params_)
    print("Best CV ROC AUC:", round(xgb_random_search.best_score_, 4))

    best_xgb_model = xgb_random_search.best_estimator_

    xgb_tuned_pred = best_xgb_model.predict(X_test)
    xgb_tuned_prob = best_xgb_model.predict_proba(X_test)[:, 1]

    print("\nTuned XGBoost Test Results")

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, xgb_tuned_pred, labels=[0, 1]))

    print("Accuracy:", round(accuracy_score(y_test, xgb_tuned_pred), 4))
    print("Precision:", round(precision_score(y_test, xgb_tuned_pred, zero_division=0), 4))
    print("Recall:", round(recall_score(y_test, xgb_tuned_pred, zero_division=0), 4))
    print("F1 Score:", round(f1_score(y_test, xgb_tuned_pred, zero_division=0), 4))
    print("ROC AUC:", round(roc_auc_score(y_test, xgb_tuned_prob), 4))
    
    # 11. Refund Risk Threshold and Cost Evaluation

    print("\n========== THRESHOLD COST EVALUATION ==========")

    thresholds = [0.2, 0.3, 0.4, 0.5]

    false_positive_cost = 15
    false_negative_cost = 120

    threshold_results = []

    for threshold in thresholds:

        y_pred_threshold = (
            xgb_tuned_prob >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            y_pred_threshold,
            labels=[0, 1]
        ).ravel()

        precision = precision_score(
            y_test,
            y_pred_threshold,
            zero_division=0
        )

        recall = recall_score(
            y_test,
            y_pred_threshold,
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            y_pred_threshold,
            zero_division=0
        )

        total_cost = (
            fp * false_positive_cost
            + fn * false_negative_cost
        )

        threshold_results.append({
            "threshold": threshold,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "total_cost_inr": total_cost
        })

    threshold_df = pd.DataFrame(threshold_results)

    print(threshold_df.round(4).to_string(index=False))

    best_threshold_row = threshold_df.loc[
        threshold_df["total_cost_inr"].idxmin()
    ]

    RISK_THRESHOLD = float(best_threshold_row["threshold"])

    print("\nSelected Risk Threshold:", RISK_THRESHOLD)
    print(
        "Minimum Total Cost (INR):",
        best_threshold_row["total_cost_inr"]
    )

    # 11A. Random Forest Feature Importance

    print("\n========== RANDOM FOREST FEATURE IMPORTANCE ==========")

    rf_classifier = best_rf_model.named_steps["classifier"]
    rf_preprocessor = best_rf_model.named_steps["preprocessor"]

    feature_names = rf_preprocessor.get_feature_names_out()

    rf_importance = pd.DataFrame({
        "feature": feature_names,
        "importance": rf_classifier.feature_importances_
    })

    rf_importance = rf_importance.sort_values(
        by="importance",
        ascending=False
    )

    print("\nTop 10 Random Forest Features:")
    print(rf_importance.head(10).to_string(index=False))


    # 11B. XGBoost Permutation Importance

    print("\n========== XGBOOST PERMUTATION IMPORTANCE ==========")

    permutation_result = permutation_importance(
        best_xgb_model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=5,
        random_state=42,
        n_jobs=1
    )

    permutation_df = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mean": permutation_result.importances_mean,
        "importance_std": permutation_result.importances_std
    })

    permutation_df = permutation_df.sort_values(
        by="importance_mean",
        ascending=False
    )

    print("\nTop 10 XGBoost Permutation Features:")
    print(
        permutation_df.head(10).round(4).to_string(index=False)
    )


    # 11C. L1 vs L2 Logistic Regression Regularization

    print("\n========== L1 vs L2 REGULARIZATION ==========")

    
    regularized_models = {
        "L1": LogisticRegression(
            alpha=1.0,
            l1_ratio=1.0,
            solver="auto",
            max_iter=1000,
            random_state=42
        ),
        "L2": LogisticRegression(
            alpha=1.0,
            l1_ratio=0.0,
            solver="auto",
            max_iter=1000,
            random_state=42
        )
    }

    regularization_results = []

    for name, classifier in regularized_models.items():

        experiment_model = Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                ("classifier", classifier)
            ]
        )

        experiment_model.fit(X_train, y_train)

        probabilities = experiment_model.predict_proba(X_test)[:, 1]

        test_auc = roc_auc_score(y_test, probabilities)

        fitted_preprocessor = experiment_model.named_steps["preprocessor"]
        fitted_classifier = experiment_model.named_steps["classifier"]

        feature_names = fitted_preprocessor.get_feature_names_out()
        coefficients = fitted_classifier.coef_[0]

        coefficient_df = pd.DataFrame({
            "feature": feature_names,
            "coefficient": coefficients
        })

        zero_count = (coefficients == 0).sum()
        nonzero_count = (coefficients != 0).sum()

        regularization_results.append({
            "regularization": name,
            "test_roc_auc": test_auc,
            "zero_coefficients": zero_count,
            "nonzero_coefficients": nonzero_count
        })

        print(f"\n{name} Regularization")
        print("Test ROC AUC:", round(test_auc, 4))
        print("Zero coefficients:", zero_count)
        print("Non-zero coefficients:", nonzero_count)

    regularization_df = pd.DataFrame(regularization_results)

    print("\nL1 vs L2 Comparison:")
    print(regularization_df.round(4).to_string(index=False))

    
    # 11D. Fairness Evaluation by City Tier

    print("\n========== FAIRNESS EVALUATION ==========")

    fairness_results = []

    test_probabilities = pd.Series(
        xgb_tuned_prob,
        index=X_test.index
    )

    for group in sorted(X_test["city_tier"].dropna().unique()):

        group_mask = X_test["city_tier"] == group

        group_y_test = y_test.loc[group_mask]
        group_probabilities = test_probabilities.loc[group_mask]

        group_predictions = (
            group_probabilities >= RISK_THRESHOLD
        ).astype(int)

        actual_refund_rate = group_y_test.mean()
        predicted_high_risk_rate = group_predictions.mean()

        group_recall = recall_score(
            group_y_test,
            group_predictions,
            zero_division=0
        )

        group_precision = precision_score(
            group_y_test,
            group_predictions,
            zero_division=0
        )

        fairness_results.append({
            "city_tier": group,
            "test_orders": len(group_y_test),
            "actual_refund_rate": actual_refund_rate,
            "predicted_high_risk_rate": predicted_high_risk_rate,
            "recall": group_recall,
            "precision": group_precision
        })

    fairness_df = pd.DataFrame(fairness_results)

    print("\nFairness Metrics by City Tier:")
    print(fairness_df.round(4).to_string(index=False))

    print("\nDifference Between Groups:")

    for metric in [
        "actual_refund_rate",
        "predicted_high_risk_rate",
        "recall",
        "precision"
    ]:
        gap = (
            fairness_df[metric].max()
            - fairness_df[metric].min()
        )

        print(f"{metric} gap: {gap:.4f}")

    # 12. Save trained models

    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)

    # Save baseline XGBoost
    joblib.dump(
        xgboost_model,
        models_dir / "model_v1.pkl"
    )

    # Save tuned XGBoost champion and threshold
    joblib.dump(
        {
            "model": best_xgb_model,
            "risk_threshold": RISK_THRESHOLD,
            "model_name": "Tuned XGBoost"
        },
        models_dir / "model_v2.pkl"
    )

    print("\nModels saved successfully.")
    print("Baseline: models/model_v1.pkl")
    print("Champion: models/model_v2.pkl")