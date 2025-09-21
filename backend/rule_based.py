import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy.spatial.distance import euclidean

def detect_rule_based(df):
    if "Amount" not in df.columns:
        raise ValueError("Column 'Amount' missing from DataFrame!")

    amounts = df["Amount"].fillna(0.0).values
    mean_amount = np.mean(amounts)

    df["Euclidean"] = [euclidean([x], [mean_amount]) for x in amounts]
    df["Cosine"] = cosine_similarity(amounts.reshape(-1, 1), [[mean_amount]]).flatten()
    try:
        pearson_val = np.corrcoef(amounts, range(len(df)))[0, 1]
    except Exception:
        pearson_val = 0.0
    df["Pearson"] = pearson_val

    cutoff = np.percentile(df["Euclidean"], 90)
    df["Fraudulent_Rule"] = (df["Euclidean"] > cutoff) | (df["Cosine"] < 0.5)
    return df
