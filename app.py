import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from backend.data_loader import extract_zip, load_csvs, merge_data
from backend.rule_based import detect_rule_based
from backend.ml_detection import supervised_ml, unsupervised_iso
from backend.db_handler import get_db_connection, save_results_to_db
from frontend.display import display_table, download_button, display_accuracy

# === Fraud detection helpers ===
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

MODEL_FILENAME = "rf_fraud_model.joblib"
SCALER_FILENAME = "scaler.joblib"

REALTIME_FEATURES = [
    "amount", "hour", "customer_age", "distance_from_home_km",
    "num_prev_24h", "avg_amount_30d", "is_foreign",
    "card_present", "device_trusted", "merchant_risk_score"
]

# ---------------- Rule-based detector ----------------
def rule_based_detector(tx: dict):
    score, reasons = 0.0, []
    if tx["amount"] > 2000:
        score += 0.35; reasons.append("very large amount")
    elif tx["amount"] > 500:
        score += 0.12; reasons.append("large amount")

    if tx["distance_from_home_km"] > 500:
        score += 0.20; reasons.append("transaction far from home")
    elif tx["distance_from_home_km"] > 100:
        score += 0.07

    if tx["is_foreign"]: score += 0.25; reasons.append("foreign transaction")
    if tx["num_prev_24h"] > 20: score += 0.18; reasons.append("too many transactions")
    if not tx["device_trusted"]: score += 0.07; reasons.append("untrusted device")
    if not tx["card_present"]: score += 0.06; reasons.append("card-not-present")
    score += tx["merchant_risk_score"] * 0.2
    if tx["merchant_risk_score"] > 0.6: reasons.append("high merchant risk")
    if tx["hour"] < 6 or tx["hour"] > 23: score += 0.03

    decision = "Fraud" if score >= 0.35 else "Legit"
    return {"decision": decision, "score": score, "reasons": reasons}

# ---------------- Random Forest ----------------
def load_or_train_rf():
    try:
        model = joblib.load(MODEL_FILENAME)
        scaler = joblib.load(SCALER_FILENAME)
    except:
        df_train = pd.DataFrame({
            "amount": np.random.uniform(10, 5000, 5000),
            "hour": np.random.randint(0, 24, 5000),
            "customer_age": np.random.randint(18, 70, 5000),
            "distance_from_home_km": np.random.uniform(0, 1000, 5000),
            "num_prev_24h": np.random.poisson(2, 5000),
            "avg_amount_30d": np.random.uniform(10, 1000, 5000),
            "is_foreign": np.random.binomial(1, 0.05, 5000),
            "card_present": np.random.binomial(1, 0.8, 5000),
            "device_trusted": np.random.binomial(1, 0.85, 5000),
            "merchant_risk_score": np.random.rand(5000),
        })
        y = np.random.binomial(1, 0.1, 5000)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(df_train[REALTIME_FEATURES])
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_scaled, y)
        joblib.dump(model, MODEL_FILENAME)
        joblib.dump(scaler, SCALER_FILENAME)
    return model, scaler

def rf_predict(tx: dict):
    model, scaler = load_or_train_rf()
    X = pd.DataFrame([tx])[REALTIME_FEATURES]
    X_scaled = scaler.transform(X)
    prob = model.predict_proba(X_scaled)[0][1]
    decision = "Fraud" if prob >= 0.5 else "Legit"
    return {"decision": decision, "prob_fraud": prob}

# ==============================================================

st.set_page_config(page_title="Fraud Analytics Dashboard", layout="wide", page_icon="💳")
st.title("💳 Fraud Analytics Dashboard")

# ---------------- Sidebar ----------------
st.sidebar.markdown("### 💳 Input Type")
input_type = st.sidebar.selectbox(
    "Select Input Type",
    ["Select", "Upload ZIP", "MongoDB Database"]
)

st.sidebar.markdown("### 🧠 Method / Algorithm")
method = st.sidebar.selectbox(
    "Select Method",
    [
        "Select", "Overview", "Rule-based Detection", "ML Models",
        "Analytics", "Combined Fraud"
    ]
)

# st.sidebar.markdown("### ⚡ Real-time Analysis")
# realtime_analysis = st.sidebar.button("Real-time Fraud Transaction Check")
st.sidebar.markdown("### ⚡ Real-time Analysis")
realtime_analysis = st.sidebar.selectbox(
    "Real-time Options",
    ["Select", "Real-time Fraud Transaction Check"]
)
df = None

# ---------------- Real-time Fraud Transaction Check ----------------
# if realtime_analysis:
#     st.subheader("⚡ Real-time Fraud Transaction Check")
#     st.markdown("Enter transaction details manually:")
#
#     tx = {}
#     tx["amount"] = st.number_input("Transaction Amount", min_value=0.0, value=120.0)
#     tx["hour"] = st.slider("Hour of Transaction (0-23)", 0, 23, 14)
#     tx["customer_age"] = st.number_input("Customer Age", 18, 100, 35)
#     tx["distance_from_home_km"] = st.number_input("Distance from Home (km)", 0.0, 2000.0, 10.0)
#     tx["num_prev_24h"] = st.number_input("Transactions in last 24h", 0, 100, 1)
#     tx["avg_amount_30d"] = st.number_input("Avg Transaction Amount (30d)", 0.0, 10000.0, 500.0)
#     tx["is_foreign"] = st.selectbox("Is Foreign Transaction?[0:No, 1:Yes]", [0, 1])
#     tx["card_present"] = st.selectbox("Card Present?[0:No, 1:Yes]", [1, 0])
#     tx["device_trusted"] = st.selectbox("Trusted Device?[0:No, 1:Yes]", [1, 0])
#     tx["merchant_risk_score"] = 0.2
#
#     if st.button("🔍 Predict Fraud", key="realtime_predict"):
#         rule = rule_based_detector(tx)
#         rf = rf_predict(tx)
#         combined_score = 0.6 * rf["prob_fraud"] + 0.4 * rule["score"]
#         combined = "Fraud" if combined_score >= 0.4 else "Legit"
#
#         st.markdown("### Results")
#         st.write(f"**Rule-based:** {rule['decision']} (score={rule['score']:.2f})")
#         if rule["reasons"]:
#             st.write("Reasons:", ", ".join(rule["reasons"]))
#         st.write(f"**Random Forest:** {rf['decision']} (fraud_prob={rf['prob_fraud']:.2f})")
#
#         if combined == "Fraud":
#             st.markdown(
#                 f"<h3 style='color:red; font-weight:bold;'>🚨 COMBINED DECISION: FRAUD</h3>",
#                 unsafe_allow_html=True,
#             )
#         else:
#             st.markdown(
#                 f"<h3 style='color:green; font-weight:bold;'>✅ COMBINED DECISION: LEGIT</h3>",
#                 unsafe_allow_html=True,
#             )
#         st.write(f"(combined_score={combined_score:.2f})")
if realtime_analysis == "Real-time Fraud Transaction Check":
    st.subheader("⚡ Real-time Fraud Transaction Check")
    st.markdown("Enter transaction details manually:")

    tx = {}
    tx["amount"] = st.number_input("Transaction Amount", min_value=0.0, value=120.0)
    tx["hour"] = st.slider("Hour of Transaction (0-23)", 0, 23, 14)
    tx["customer_age"] = st.number_input("Customer Age", 18, 100, 35)
    tx["distance_from_home_km"] = st.number_input("Distance from Home (km)", 0.0, 2000.0, 10.0)
    tx["num_prev_24h"] = st.number_input("Transactions in last 24h", 0, 100, 1)
    tx["avg_amount_30d"] = st.number_input("Avg Transaction Amount (30d)", 0.0, 10000.0, 500.0)
    tx["is_foreign"] = st.selectbox("Is Foreign Transaction?[0:No, 1:Yes]", [0, 1])
    tx["card_present"] = st.selectbox("Card Present?[0:No, 1:Yes]", [1, 0])
    tx["device_trusted"] = st.selectbox("Trusted Device?[0:No, 1:Yes]", [1, 0])
    tx["merchant_risk_score"] = 0.2

    if st.button("🔍 Predict Fraud"):
        rule = rule_based_detector(tx)
        rf = rf_predict(tx)
        combined_score = 0.6 * rf["prob_fraud"] + 0.4 * rule["score"]
        combined = "Fraud" if combined_score >= 0.4 else "Legit"

        st.markdown("### Results")
        st.write(f"**Rule-based:** {rule['decision']} (score={rule['score']:.2f})")
        if rule["reasons"]:
            st.write("Reasons:", ", ".join(rule["reasons"]))
        st.write(f"**Random Forest:** {rf['decision']} (fraud_prob={rf['prob_fraud']:.2f})")

        if combined == "Fraud":
            st.markdown(
                f"<h3 style='color:red; font-weight:bold;'>🚨 COMBINED DECISION: FRAUD</h3>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<h3 style='color:green; font-weight:bold;'>✅ COMBINED DECISION: LEGIT</h3>",
                unsafe_allow_html=True,
            )
        st.write(f"(combined_score={combined_score:.2f})")
# ---------------- Batch Data Processing ----------------
elif input_type in ["Upload ZIP", "MongoDB Database"]:
    if input_type == "Upload ZIP":
        uploaded_file = st.sidebar.file_uploader("Upload ZIP File", type=["zip"])
        if uploaded_file:
            extract_path = extract_zip(uploaded_file)
            trans_file, cust_file, fraud_file = load_csvs(extract_path)
            if trans_file and cust_file and fraud_file:
                df = merge_data(trans_file, cust_file, fraud_file)

    elif input_type == "MongoDB Database":
        db = get_db_connection()
        df = pd.DataFrame(list(db["transactions"].find()))

    # ---------------- Pages / Methods ----------------
    if df is not None and not df.empty:
        if method == "Overview":
            st.subheader("📂 Overview Metrics")
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Transactions", len(df))
            col2.metric("Unique Customers", df.CustomerID.nunique())
            col3.metric("Fraudulent Transactions", df.FraudIndicator.sum())
            display_table(df.head(15), "Preview (first 15 rows)")

        elif method == "Rule-based Detection":
            st.subheader("🚨 Rule-based Fraud Detection")
            df_rule = detect_rule_based(df.copy())
            fraud_df_rule = df_rule[df_rule["Fraudulent_Rule"] == True]
            display_table(fraud_df_rule, "Rule-based Fraud Transactions")
            download_button(fraud_df_rule, "fraud_rule.csv", "Download Rule-based CSV")
            fig = px.histogram(fraud_df_rule, x="Amount", nbins=20, color_discrete_sequence=["#ff4b4b"],
                               title="Fraud Amount Distribution")
            st.plotly_chart(fig, use_container_width=True)

        elif method == "ML Models":
            st.subheader("🤖 Machine Learning Detection")
            if df["FraudIndicator"].nunique() < 2:
                st.warning("Data does not contain both fraud and non-fraud transactions. Cannot train models.")
            else:
                df_test, y_test, y_pred_rf, y_pred_lr = supervised_ml(df.copy())

                df_rf_fraud = df_test[df_test["Fraudulent_RF"] == 1]
                display_table(df_rf_fraud[["TransactionID", "CustomerID", "Amount", "Fraudulent_RF"]],
                              "Random Forest Fraud Predictions")
                display_accuracy("Random Forest", y_test, y_pred_rf)

                df_lr_fraud = df_test[df_test["Fraudulent_LR"] == 1]
                display_table(df_lr_fraud[["TransactionID", "CustomerID", "Amount", "Fraudulent_LR"]],
                              "Logistic Regression Fraud Predictions")
                display_accuracy("Logistic Regression", y_test, y_pred_lr)

                df_iso = unsupervised_iso(df.copy())
                df_iso_fraud = df_iso[df_iso["Fraudulent_ISO"] == 1]
                if not df_iso_fraud.empty:
                    display_table(df_iso_fraud[["TransactionID", "CustomerID", "Amount", "Fraudulent_ISO"]],
                                  "Isolation Forest Fraud Predictions")
                    if "FraudIndicator" in df_iso_fraud.columns:
                        display_accuracy("Isolation Forest", df_iso_fraud["FraudIndicator"],
                                         df_iso_fraud["Fraudulent_ISO"])
                else:
                    st.info("No fraud predicted by Isolation Forest in this dataset.")

        elif method == "Analytics":
            st.subheader("📈 Analytics & Visualizations")
            from frontend.display import show_summary_charts
            show_summary_charts(df, label_col="FraudIndicator")

        elif method == "Combined Fraud":
            st.subheader("🧩 Combined Rule-based + Random Forest Fraud")
            df_rule = detect_rule_based(df.copy())
            df_test, _, y_pred_rf, _ = supervised_ml(df.copy())
            df_combined = df_test.merge(df_rule[["TransactionID", "Fraudulent_Rule"]], on="TransactionID", how="inner")
            df_combined = df_combined[(df_combined["Fraudulent_RF"] == 1) | (df_combined["Fraudulent_Rule"] == True)]
            df_combined["Combined_Fraud"] = df_combined.apply(
                lambda x: "Both" if x["Fraudulent_RF"] and x["Fraudulent_Rule"]
                else ("Rule Only" if x["Fraudulent_Rule"] else "RF Only"), axis=1
            )
            display_table(df_combined, "Combined Fraud Detection Table")
            fig_comb = px.histogram(df_combined, x="Amount", color="Combined_Fraud",
                                    title="Combined Fraud Distribution")
            st.plotly_chart(fig_comb, use_container_width=True)

            db = get_db_connection()
            save_results_to_db(db, "frauddata", df_combined)
            st.success("Combined Fraud Data saved to MongoDB (collection: frauddata)")

else:
    st.info("Select an Input Type, Method, or Real-time Analysis to get started.")
