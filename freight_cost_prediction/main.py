import joblib
from pathlib import Path

from data_preprocessing import load_vendor_invoice_data, prepare_features, split_data
from model_evaluation import (
    train_linear_regression,
    train_decision_tree,
    train_random_forest,
    evaluate_model
)


def main():

    db_path = "./inventory.db"
    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)

    # Load Data
    df = load_vendor_invoice_data(db_path)

    # Prepare Features
    X, y = prepare_features(df)

    # Split Data
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Train Models
    lr_model = train_linear_regression(X_train, y_train)
    dt_model = train_decision_tree(X_train, y_train)
    rf_model = train_random_forest(X_train, y_train)

    # Evaluate Models
    results = []

    results.append({
        "model": lr_model,
        **evaluate_model(lr_model, X_test, y_test, "Linear Regression")
    })

    results.append({
        "model": dt_model,
        **evaluate_model(dt_model, X_test, y_test, "Decision Tree")
    })

    results.append({
        "model": rf_model,
        **evaluate_model(rf_model, X_test, y_test, "Random Forest")
    })

    # Select Best Model (Highest R2)
    best_model_result = max(results, key=lambda x: x["r2"])

    best_model = best_model_result["model"]
    best_model_name = best_model_result["model_name"]

    print(f"\nBest Model Selected: {best_model_name}")

    # Save Best Model
    model_path = model_dir / "best_model.pkl"
    joblib.dump(best_model, model_path)

    print(f"Best model saved at: {model_path}")


if __name__ == "__main__":
    main()