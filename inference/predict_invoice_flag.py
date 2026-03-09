# inference.py
import joblib
import pandas as pd

MODEL_PATH = "models/invoice_freight.pkl"  # Adjust path if needed

def load_model(model_path: str = MODEL_PATH):
    """Load the trained model from file."""
    with open(model_path, "rb") as f:
        model = joblib.load(f)
    return model

def predict_invoice_flag(input_data):
    """Predict invoice risk flag for input data."""
    model = load_model()
    input_df = pd.DataFrame(input_data)
    
    # Ensure all required columns exist
    required_cols = [
        'invoice_Quantity', 'invoice_Dollars', 'Freight', 
        'days_po_to_invoice', 'total_item_quantity', 
        'total_brand', 'total_item_dollars'
    ]
    
    missing_cols = set(required_cols) - set(input_df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    input_df['Predicted_Flag'] = model.predict(input_df)
    return input_df

if __name__ == "__main__":
    # Sample input (all required features must be provided)
    sample_data = {
        'invoice_Quantity': [10, 5],
        'invoice_Dollars': [18500, 9000],
        'Freight': [200, 150],
        'days_po_to_invoice': [5, 3],
        'total_item_quantity': [12, 7],
        'total_brand': [3, 2],
        'total_item_dollars': [18490, 9020]
    }

    prediction = predict_invoice_flag(sample_data)
    print(prediction)