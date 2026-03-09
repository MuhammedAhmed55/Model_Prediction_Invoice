# main.py
import os
from data_preprocessing import load_aggregated_data, create_invoice_risk_label
from model_evaluation import split_and_scale, train_baseline_models, evaluate_model, tune_random_forest
import joblib

# Load and prepare data
df = load_aggregated_data()
df = create_invoice_risk_label(df)

# Select features and target
X = df[['invoice_Quantity', 'invoice_Dollars', 'Freight', 'days_po_to_invoice', 
        'total_item_quantity', 'total_brand', 'total_item_dollars']]
y = df['flag_invoice']

# Split and scale
X_train_scaled, X_test_scaled, y_train, y_test, scaler = split_and_scale(X, y)

# Train baseline models
model1, model2, model3 = train_baseline_models(X_train_scaled, y_train)

# Evaluate baseline models
evaluate_model(model1, X_test_scaled, y_test, "Logistic Regression")
evaluate_model(model2, X_test_scaled, y_test, "Decision Tree Classifier")
evaluate_model(model3, X_test_scaled, y_test, "Random Forest Classifier")

# Hyperparameter tuning for Random Forest
best_rf = tune_random_forest(X_train_scaled, y_train)
evaluate_model(best_rf, X_test_scaled, y_test, "Tuned Random Forest Classifier")

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(best_rf, "models/invoice_freight.pkl")
print("Model saved to models/invoice_freight.pkl")