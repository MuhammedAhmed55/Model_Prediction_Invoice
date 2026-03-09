# data_processing.py
import pandas as pd
import sqlite3

DB_PATH = "./inventory.db"

def get_connection():
    """Connect to the SQLite database."""
    return sqlite3.connect(DB_PATH)

def load_tables():
    """Load table names from the database."""
    conn = get_connection()
    tables = pd.read_sql_query(
        "SELECT name FROM sqlite_master WHERE type='table'", conn
    )
    conn.close()
    return tables['name'].tolist()

def load_sample_data(table, limit=5):
    """Load sample data from a table."""
    conn = get_connection()
    df = pd.read_sql_query(f"SELECT * FROM {table} LIMIT {limit}", conn)
    conn.close()
    return df

def load_aggregated_data():
    """Load aggregated purchase and invoice data."""
    conn = get_connection()
    
    # Aggregate purchases
    purchase_agg_df = pd.read_sql_query("""
        SELECT 
            p.PONumber, 
            COUNT(DISTINCT p.Brand) AS total_brand,
            SUM(p.Quantity) AS total_item_quantity,
            SUM(p.Dollars) AS total_item_dollars,
            AVG(julianday(p.ReceivingDate) - julianday(p.PODate)) AS avg_receiving_delay
        FROM purchases p
        GROUP BY p.PONumber
    """, conn)
    
    # Combine with vendor invoices
    df = pd.read_sql_query("""
        WITH purchase_agg AS (
            SELECT 
                p.PONumber, 
                COUNT(DISTINCT p.Brand) AS total_brand,
                SUM(p.Quantity) AS total_item_quantity,
                SUM(p.Dollars) AS total_item_dollars,
                AVG(julianday(p.ReceivingDate) - julianday(p.PODate)) AS avg_receiving_delay
            FROM purchases p
            GROUP BY p.PONumber
        )
        SELECT 
            vi.Quantity AS invoice_Quantity,
            vi.Dollars AS invoice_Dollars,
            vi.Freight,
            (julianday(vi.InvoiceDate) - julianday(vi.PODate)) AS days_po_to_invoice,
            (julianday(vi.PayDate) - julianday(vi.InvoiceDate)) AS days_to_pay,
            pa.total_brand,
            pa.total_item_quantity,
            pa.total_item_dollars,
            pa.avg_receiving_delay
        FROM vendor_invoice vi
        LEFT JOIN purchase_agg pa
            ON vi.PONumber = pa.PONumber
    """, conn)
    
    conn.close()
    return df

def create_invoice_risk_label(df):
    """Create a flag for invoice risk."""
    def label(row):
        if abs(row['invoice_Dollars'] - row['total_item_dollars']) > 5:
            return 1
        if row['avg_receiving_delay'] > 10:
            return 1
        return 0

    df['flag_invoice'] = df.apply(label, axis=1)
    return df