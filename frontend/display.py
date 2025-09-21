import streamlit as st
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import plotly.express as px

def display_table(df, title="Data Table"):
    st.subheader(title)
    st.dataframe(df)

def download_button(df, filename, label="Download CSV"):
    st.download_button(label, data=df.to_csv(index=False), file_name=filename)

def display_accuracy(title, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    st.write(f"**{title} Accuracy:** {acc*100:.2f}%")
    st.text(f"Confusion Matrix:\n{cm}")

# def show_summary_charts(df, label_col="Fraudulent_Rule"):
#     st.markdown("**Summary Charts**")
#     if label_col not in df.columns: return
#     counts = df[label_col].value_counts().rename_axis('label').reset_index(name='counts')
#     st.bar_chart(counts.set_index('label'))
#     if "Amount" in df.columns:
#         fig, ax = plt.subplots()
#         ax.boxplot(df["Amount"].fillna(0.0))
#         ax.set_title("Amount Distribution")
#         st.pyplot(fig)


def show_summary_charts(df, label_col="FraudIndicator"):
    st.markdown("## 📊 Analytics & Summary Charts")

    if label_col not in df.columns:
        st.warning(f"⚠️ Column `{label_col}` not found in dataset.")
        return

    # 1️⃣ Fraud vs Legit (Bar Chart)
    counts = df[label_col].value_counts().reset_index()
    counts.columns = ["Label", "Count"]
    fig_bar = px.bar(
        counts, x="Label", y="Count", color="Label",
        title="Fraud vs Legit Transactions",
        text="Count"
    )
    fig_bar.update_layout(xaxis_title="LEGIT VS FRAUD", yaxis_title="Count")
    st.plotly_chart(fig_bar, use_container_width=True)

    # 2️⃣ Fraud Percentage (Pie Chart)
    fig_pie = px.pie(
        counts, values="Count", names="Label",
        title="Fraud vs Legit % Share",
        hole=0.4
    )
    st.plotly_chart(fig_pie, use_container_width=True)

    # 3️⃣ Transaction Amount Trend (Line Chart)
    if "Amount" in df.columns:
        fig_line = px.line(
            df.reset_index(), x="index", y="Amount",
            color=df[label_col].astype(str),
            title="Transaction Amount Trend Over Records"
        )
        fig_line.update_layout(xaxis_title="Record Index", yaxis_title="Amount")
        st.plotly_chart(fig_line, use_container_width=True)

    # 4️⃣ Geographic Visualization (if lat/lon available)
    if "Latitude" in df.columns and "Longitude" in df.columns:
        fig_geo = px.scatter_geo(
            df, lat="Latitude", lon="Longitude",
            color=df[label_col].astype(str),
            size="Amount" if "Amount" in df.columns else None,
            title="Transaction Locations on Map",
            projection="natural earth",
            hover_name="CustomerID"
        )
        st.plotly_chart(fig_geo, use_container_width=True)


