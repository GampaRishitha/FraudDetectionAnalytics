from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
import pandas as pd

def supervised_ml(df):
    X = df[["Amount"]].fillna(0.0).astype(float)
    y = df["FraudIndicator"].fillna(0).astype(int)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    df_test = df.iloc[y_test.index].copy()

    # Standardize
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Logistic Regression
    lr = LogisticRegression(class_weight='balanced', max_iter=500)
    lr.fit(X_train_scaled, y_train)
    y_pred_lr = lr.predict(X_test_scaled)

    # Random Forest
    rf = RandomForestClassifier(n_estimators=50, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)

    df_test["Fraudulent_RF"] = y_pred_rf
    df_test["Fraudulent_LR"] = y_pred_lr

    return df_test, y_test.reset_index(drop=True), y_pred_rf, y_pred_lr

def unsupervised_iso(df, contamination=0.05):
    X = df[["Amount"]].fillna(0.0).astype(float)
    iso = IsolationForest(n_estimators=50, contamination=contamination, random_state=42)
    iso.fit(X)
    y_pred_iso = iso.predict(X)
    y_pred_iso = [0 if i == 1 else 1 for i in y_pred_iso]
    df_iso = df.copy()
    df_iso["Fraudulent_ISO"] = y_pred_iso
    return df_iso
