import os
import zipfile
import shutil
import pandas as pd

def extract_zip(uploaded_file):
    """Save/extract uploaded zip to ./extracted_data and return path."""
    extract_path = "extracted_data"
    if os.path.exists(extract_path):
        shutil.rmtree(extract_path)
    os.makedirs(extract_path, exist_ok=True)

    with zipfile.ZipFile(uploaded_file, "r") as zip_ref:
        zip_ref.extractall(extract_path)
    return extract_path

def load_csvs(path):
    """Return paths of transaction, customer, fraud CSVs."""
    transaction_file = customer_file = fraud_file = None
    for root, dirs, files in os.walk(path):
        for f in files:
            fname = f.lower()
            if fname == "transaction_records.csv":
                transaction_file = os.path.join(root, f)
            elif fname == "customer_data.csv":
                customer_file = os.path.join(root, f)
            elif fname == "fraud_indicators.csv":
                fraud_file = os.path.join(root, f)
    return transaction_file, customer_file, fraud_file

def merge_data(trans_file, cust_file, fraud_file):
    df_transactions = pd.read_csv(trans_file)
    df_customers = pd.read_csv(cust_file)
    df_fraud = pd.read_csv(fraud_file)

    # Strip whitespace
    df_transactions.columns = df_transactions.columns.str.strip()
    df_customers.columns = df_customers.columns.str.strip()
    df_fraud.columns = df_fraud.columns.str.strip()

    # Merge
    df = df_transactions.merge(df_customers, on="CustomerID", how="left")
    df = df.merge(df_fraud, on="TransactionID", how="left")

    # Ensure numeric
    df["Amount"] = pd.to_numeric(df.get("Amount", 0), errors="coerce").fillna(0.0)
    df["FraudIndicator"] = pd.to_numeric(df.get("FraudIndicator", 0), errors="coerce").fillna(0).astype(int)
    return df
