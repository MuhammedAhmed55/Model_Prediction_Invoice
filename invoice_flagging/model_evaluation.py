# model_evaluation.py
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, make_scorer, f1_score
import joblib

def split_and_scale(X, y):
    """Split data into train/test and scale features."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def evaluate_model(model, X_test, y_test, model_name):
    """Evaluate model performance."""
    y_pred = model.predict(X_test)
    print(f"Model: {model_name}")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("------------------------------------\n")

def train_baseline_models(X_train_scaled, y_train):
    """Train Logistic Regression, Decision Tree, and Random Forest."""
    model1 = LogisticRegression()
    model2 = DecisionTreeClassifier(random_state=42)
    model3 = RandomForestClassifier(max_depth=3, random_state=42)

    model1.fit(X_train_scaled, y_train)
    model2.fit(X_train_scaled, y_train)
    model3.fit(X_train_scaled, y_train)

    return model1, model2, model3

def tune_random_forest(X_train_scaled, y_train):
    """Hyperparameter tuning for Random Forest using GridSearchCV."""
    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 4, 5, 6],
        "min_samples_split": [2, 3, 5],
        "min_samples_leaf": [1, 2, 5],
        "criterion": ["gini", "entropy"]
    }

    rf = RandomForestClassifier(random_state=42, n_jobs=-1)
    scorer = make_scorer(f1_score)

    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        scoring=scorer,
        cv=5,
        verbose=2,
        n_jobs=-1
    )

    grid_search.fit(X_train_scaled, y_train)
    return grid_search.best_estimator_