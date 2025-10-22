# Smart Lender - Applicant Credibility Prediction for Loan Approval

Smart Lender is an Machine Learning based web application that predicts whether a loan application is likely to be approved or rejected based on user-inputted financial and demographic details. It combines machine learning with a sleek user interface to provide real-time, reliable insights for applicants and lenders alike.

---

## 🔗 Website Link

**[Click here to visit the Smart Lender web app!](https://smart-lender.onrender.com)**

⚠️ Note: Website may take 50–60 seconds to load on the first request as it’s hosted on Render’s free tier.

---

## 🔄 Evolution of Smart Lender

Smart Lender has evolved over two major stages:

### **1️⃣ Initial Release (Main Branch)**
- Built collaboratively using **Random Forest Classifier**
- Delivered reliable predictions with strong accuracy and F1 score
- Implemented via Flask with a clean HTML/CSS frontend
- Hosted on **Render** (Free tier)
- Focused on demonstrating core ML workflow and end-to-end deployment

### **2️⃣ Advanced Version (Advanced-Models Branch)**
- Independently developed and enhanced by **Yash Chugani**
- Upgraded model to **CatBoostClassifier** for better handling of categorical variables and improved accuracy
- Added **SHAP Explainability Visualizations** (feature contribution charts)
- Integrated **Dynamic Confidence Visualization** with color-coded results:
  - 🟢 Green for High Confidence (Approved)
  - 🔴 Red for High Confidence (Rejected)
  - 🟠 Orange for Borderline (Review Required)
- Improved UI for prediction results and model transparency
- Streamlined project structure for direct deployability

---

## 🔍 Key Features

- Real-time **Loan Approval Prediction**
- Dual-model support: Random Forest (baseline) and CatBoost (advanced)
- **Explainable AI (XAI)** integration using SHAP
- Color-coded **Confidence Badges** for user clarity
- Responsive **Flask-based Web Interface**
- Simple yet modern **UI/UX** with visual feedback
- Modular project structure for easy extension and retraining

---

## 🧠 Model Details

### 📊 Model Evolution & Performance Comparison

| Model | F1 Score | Accuracy | AUC (ROC) | CV AUC Mean | Remarks |
|-------|-----------|-----------|------------|--------------|----------|
| **Random Forest (Baseline)** | 0.8221 | 0.8125 | 0.8107 | — | Baseline model used in the initial version |
| **CatBoost (Advanced)** | 0.8216 | 0.8208 | **0.8938** | **0.9075** | Stronger generalization, faster training, and improved explainability |
| **Voting Ensemble (XGBoost + LightGBM + CatBoost)** | 0.8216 | 0.8208 | 0.8902 | 0.8994 | Stable and consistent predictions with marginal gains |

> The **CatBoost Classifier** was selected as the final advanced model due to its superior cross-validation AUC and robust performance across diverse data samples.

---

### 🎯 Earlier Version – Random Forest
- **Algorithm:** `RandomForestClassifier` (Scikit-learn)  
- **Performance:**
  - F1 Score: **0.8221**
  - Accuracy: **0.8125**
  - Cross-validation Accuracy: **0.8107**
- **Strengths:**
  - Robust, simple, and interpretable
  - Handles both numeric and categorical data efficiently
- **Limitations:**
  - Slower inference on larger data
  - Less explainable feature impact compared to modern gradient-boosted methods

---

### 🚀 Advanced Version – CatBoost
- **Algorithm:** `CatBoostClassifier`
- **Performance Highlights:**
  - F1 Score: **0.8216**
  - Accuracy: **0.8208**
  - ROC-AUC: **0.8938**
  - CV AUC Mean: **0.9075**
- **Advantages:**
  - Handles categorical features natively — no need for manual one-hot encoding
  - Faster convergence and better generalization
  - Naturally compatible with **SHAP** for explainability
- **Enhancements in Advanced Branch:**
  - Integration of **SHAP feature contribution plots** for transparency
  - Consistent preprocessing with saved `scaler_advanced.pkl` and `feature_cols.pkl`
  - Improved result visualization and confidence indicators in the web UI

---

## 🛠️ Tech Stack

- **Frontend:** HTML, CSS (modern minimal design), JavaScript  
- **Backend:** Python Flask  
- **ML Libraries:** Scikit-learn, CatBoost, NumPy, Pandas, SHAP, Matplotlib  
- **Model Variants:**
  - `final_model.pkl` → Random Forest (baseline)
  - `final_model_advanced.pkl` → CatBoost (enhanced)
- **Deployment:** Flask + Render (Procfile-based configuration)

---

## 📁 Project Structure

```
Smart-Lender-ML-Project/
│
├── LICENSE
├── README.md
│
└── 5. Project Executable Files/
├── Procfile
├── requirements.txt
├── venv/
├── app/
│ ├── app.py         # Flask backend
│ ├── templates/
│ │ ├── index.html   # Homepage
│ │ ├── form.html    # User form page
│ │ └── submit.html  # Result page with SHAP explainability
│ ├── static/
│ │ ├── styles.css   # Shared CSS styles
│ │ └── assets/      # Images and icons
│
├── model/
│ ├── final_model.pkl   # Random Forest (original)
│ ├── scaler.pkl        # Scaler for base model
│ ├── final_model_advanced.pkl   # CatBoost (advanced)
│ ├── scaler_advanced.pkl        # Scaler for advanced model
│ └── feature_cols.pkl           # Stored feature order
│
├── data/               # Dataset used
├── notebooks/          # Jupyter notebooks (EDA, analysis)
├── src/                # Model training and tuning scripts
├── explainability/     # SHAP plots and visual outputs
├── explainability_v1/
├── explainability_v2/
├── catboost_info/      # CatBoost training logs
└── training_logs/      # Experiment logs
```


## 🚀 How to Run Locally

1. **Clone the repository**:
   ```bash
   git clone https://github.com/YashChugani/Smart-Lender-ML-Project
   cd "Smart-Lender-ML-Project/5. Project Executable Files"
   ```

2. **Create virtual environment**:
   ```bash
   python -m venv venv
   venv\Scripts\activate  # On Windows
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the app**:
   ```bash
   python app/app.py
   ```

5. Open `http://127.0.0.1:5000/` in your browser.


## ✅ Inputs Used for Prediction

- Gender
- Marital Status
- Dependents
- Education
- Self Employment
- Applicant Income
- Co-applicant Income
- Loan Amount & Term
- Credit History
- Property Area

---

## 📊 Explainability (SHAP Integration)

The advanced model provides feature contribution analysis using SHAP values:
- Red bars → Push the prediction towards Approval
- Blue bars → Push the prediction towards Rejection
- The longer the bar, the stronger the influence of that feature
- The “Prediction Explanation” plot on the result page helps users understand why the model made a certain decision
This promotes transparency and trustworthiness in ML predictions.

---

## 📌 Notes

- The web app dynamically switches between baseline and advanced models.
- SHAP plots are generated per prediction and displayed on the results page.
- Ensure model .pkl and scaler files are correctly located inside the model/ folder.
- The project is structured for easy deployment on Render using the included Procfile.

---

## 📄 License

This project is for educational purposes only and protected under MIT License.
© 2025 Yash Chugani. All rights reserved.

Logos, datasets, and external references belong to their respective owners.

---

## 👤 Author
**Developed and Enhanced by:**
Yash Chugani   *[GitHub](https://github.com/YashChugani) • [LinkedIn](https://www.linkedin.com/in/yash-chugani)*
