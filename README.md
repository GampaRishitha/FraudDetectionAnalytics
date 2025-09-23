
---

````markdown
# FraudDetectionAnalytics

An interactive, end-to-end analytics and prediction tool for detecting fraudulent transactions using machine learning.  
Built as part of the BNP Hackathon.

---

## 🔍 Overview

FraudDetectionAnalytics provides:

- Data analytics dashboard + visualizations to explore transaction data.  
- A machine learning model (Random Forest) to predict whether a transaction is fraudulent.  
- Support for uploading sample data to test/score using the trained model.  
- Easy to deploy via Streamlit for interactive web UI.

---

## 📁 Project Structure

```text
FraudDetectionAnalytics/
├── app.py
├── backend/
├── frontend/
├── extracted_data/
├── insert_sample_data.py
├── rf_fraud_model.joblib
├── scaler.joblib
├── requirements.txt
└── .venv/
````

* **app.py** — main Streamlit app file.
* **backend/** — likely contains logic for model, preprocessing etc.
* **frontend/** — UI components, visualizations etc.
* **extracted\_data/** — data used for analysis or example inputs.
* **insert\_sample\_data.py** — script to load or insert sample data.
* **rf\_fraud\_model.joblib** — saved Random Forest model.
* **scaler.joblib** — saved scaler for preprocessing.
* **requirements.txt** — python dependencies.

---

## 🚀 Demo & Video

* [Live Demo](https://gamparishitha-frauddetectionanalytics-app-mvmrkq.streamlit.app/)
* [YouTube Video Walkthrough](https://www.youtube.com/watch?v=JRmMNjcnB4U)

---

## 🛠️ Setup & Running

To run the app locally:

1. Clone the repository

   ```bash
   git clone https://github.com/GampaRishitha/FraudDetectionAnalytics.git
   cd FraudDetectionAnalytics
   ```

2. Create & activate a Python virtual environment (optional but recommended)

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # (Linux/macOS)
   # or
   .venv\Scripts\activate      # (Windows)
   ```

3. Install dependencies

   ```bash
   pip install -r requirements.txt
   ```

4. Run the app with Streamlit

   ```bash
   streamlit run app.py
   ```

---

## ✔️ Features

* Interactive visualizations to explore dataset features and distributions.
* Fraud detection model inference for user-uploaded or sample transaction data.
* Data scaling / preprocessing using saved scaler.
* Sample data insertion script to test functionality without your own dataset.

---

## ⚙️ Model

* Model type: Random Forest classifier
* Saved model file: `rf_fraud_model.joblib`
* Preprocessing: uses `scaler.joblib` to normalize/scale features before passing to model.

---

## 🌐 Technologies

* Python
* Machine Learning (scikit-learn)
* Streamlit for UI
* Joblib for saving/loading model & scaler

---

## 💡 How to Use

1. Explore the dashboard: examine trends and patterns in fraud vs non-fraud transactions.
2. Upload your own transaction data (if supported) or use sample data.
3. Let the model predict fraud / non-fraud for new transactions.
4. Inspect how data preprocessing (scaling, feature selection etc.) is handled before prediction.

---

## 👩‍💻 Contributing

Feel free to fork / clone this repository and:

* Improve model performance (e.g. try different algorithms, hyperparameter tuning).
* Add more data visualizations.
* Add unit tests / validation pipeline.
* Improve deployment (Docker, CI/CD etc.).



## 📬 Contact

Project by: Gampa Rishitha


