from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd
import os
import shap
import matplotlib
matplotlib.use('Agg')  # Use a non-interactive backend
import matplotlib.pyplot as plt

app = Flask(__name__)

# Loading the saved model and scaler
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Go up 2 levels
MODEL_VERSION = "advanced"  # options: "basic", "advanced"

if MODEL_VERSION == "advanced":
    model_path = os.path.join(BASE_DIR, "model", "final_model_advanced.pkl")
    scaler_path = os.path.join(BASE_DIR, "model", "scaler_advanced.pkl")
else:
    model_path = os.path.join(BASE_DIR, "model", "final_model.pkl")
    scaler_path = os.path.join(BASE_DIR, "model", "scaler.pkl")


with open(model_path, 'rb') as f:
    model = pickle.load(f)

with open(scaler_path, 'rb') as f:
    scaler = pickle.load(f)


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(BASE_DIR, "model", "feature_cols.pkl"), "rb") as f:
    feature_cols = pickle.load(f)

# ------------------------
# Routes
# ------------------------

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/form')
def form():
    return render_template('form.html')

# @app.route('/submit', methods=['POST'])
# def submit():
#     try:
#         # Extracting form data
#         gender = 1 if request.form['Gender'] == 'Male' else 0
#         married = 1 if request.form['Married'] == 'Yes' else 0
#         dependents = request.form['Dependents'].strip()
#         dependents = 3 if dependents == '3+' else int(dependents)
#         education = 1 if request.form['Education'] == 'Graduate' else 0
#         self_employed = 1 if request.form['Self_Employed'] == 'Yes' else 0
#         applicant_income = float(request.form['ApplicantIncome'])
#         coapplicant_income = float(request.form['CoapplicantIncome'])
#         loan_amount = float(request.form['LoanAmount'])
#         loan_term = float(request.form['Loan_Amount_Term'])
#         credit_history = float(request.form['Credit_History'])

#         prop_area = request.form['Property_Area']
#         # One-hot encoding for Property_Area
#         prop_urban = 1 if prop_area == 'Urban' else 0
#         prop_semiurban = 1 if prop_area == 'Semiurban' else 0
#         # If neither, Rural = [0, 0]

#         # Final feature vector (must match training order!)
#         features = [[
#             gender, married, dependents, education, self_employed,
#             applicant_income, coapplicant_income, loan_amount,
#             loan_term, credit_history,
#             prop_semiurban, prop_urban
#         ]]

#         # Scale the features
#         features_scaled = scaler.transform(features)

#         # Make prediction
#         prediction = model.predict(features_scaled)[0]
#         proba = model.predict_proba(features_scaled)[0]
#         print("Model Prediction:", prediction)
#         print("Prediction Probabilities:", proba)

#         # Choose response content
#         if prediction == 1:
#             return render_template('submit.html', status="Approved")
#         else:
#             return render_template('submit.html', status="Rejected")

#     except Exception as e:
#         print("Error during prediction:", e)
#         return "Something went wrong during prediction. Please try again."

@app.route('/submit', methods=['POST'])
def submit():
    try:
        # --- Extract and encode features ---
        # gender = 1 if request.form['Gender'] == 'Male' else 0
        # married = 1 if request.form['Married'] == 'Yes' else 0
        # dependents = request.form['Dependents'].strip()
        # dependents = 3 if dependents == '3+' else int(dependents)
        # education = 1 if request.form['Education'] == 'Graduate' else 0
        # Education_Not_Graduate = 1 if request.form['Education'] == 'Not Graduate' else 0
        # self_employed = 1 if request.form['Self_Employed'] == 'Yes' else 0
        # applicant_income = float(request.form['ApplicantIncome'])
        # coapplicant_income = float(request.form['CoapplicantIncome'])
        # loan_amount = float(request.form['LoanAmount'])
        # loan_term = float(request.form['Loan_Amount_Term'])
        # credit_history = float(request.form['Credit_History'])
        # prop_area = request.form['Property_Area']
        # prop_urban = 1 if prop_area == 'Urban' else 0
        # prop_semiurban = 1 if prop_area == 'Semiurban' else 0

        gender = 1 if request.form['Gender'] == 'Male' else 0
        married = 1 if request.form['Married'] == 'Yes' else 0
        self_employed = 1 if request.form['Self_Employed'] == 'Yes' else 0
        dependents = 3 if request.form['Dependents'] == '3+' else int(request.form['Dependents'])
        applicant_income = float(request.form['ApplicantIncome'])
        coapplicant_income = float(request.form['CoapplicantIncome'])
        loan_amount = float(request.form['LoanAmount'])
        loan_term = float(request.form['Loan_Amount_Term'])
        credit_history = float(request.form['Credit_History'])
        Education_Not_Graduate = 1 if request.form['Education'] == 'Not Graduate' else 0
        prop_semiurban = 1 if request.form['Property_Area'] == 'Semiurban' else 0
        prop_urban = 1 if request.form['Property_Area'] == 'Urban' else 0

        columns = ['Gender', 'Married', 'Self_Employed','Dependents', 'ApplicantIncome', 'CoapplicantIncome','LoanAmount', 'Loan_Amount_Term', 'Credit_History','Education_Not Graduate','Property_Area_Semiurban', 'Property_Area_Urban']

        input_dict = {
            "Gender": gender,
            "Married": married,
            "Self_Employed": self_employed,
            "Dependents": dependents,
            "ApplicantIncome": applicant_income,
            "CoapplicantIncome": coapplicant_income,
            "LoanAmount": loan_amount,
            "Loan_Amount_Term": loan_term,
            "Credit_History": credit_history,
            "Education_Not Graduate": Education_Not_Graduate,
            "Property_Area_Semiurban": prop_semiurban,
            "Property_Area_Urban": prop_urban
        }

        features = [[
            gender, married, dependents, Education_Not_Graduate, self_employed,applicant_income, coapplicant_income,loan_amount,loan_term, credit_history,prop_semiurban, prop_urban
        ]]

        # features_df = pd.DataFrame(features, columns=columns)
        features_df = pd.DataFrame([[input_dict[col] for col in feature_cols]], columns=feature_cols)
       
        features_scaled = scaler.transform(features_df)
        

        # --- Make prediction ---
        prediction = model.predict(features_scaled)[0]
        proba = model.predict_proba(features_scaled)[0]
        print("Prediction:", prediction, "Probabilities:", proba)

        # # --- Generate SHAP values ---
        # explainer = shap.Explainer(model, features_df)
        # shap_values = explainer(features_df)

        # # Save waterfall plot
        # shap_plot_path = os.path.join(app.root_path, "static", "shap_plot.png")
        # plt.figure(figsize=(15, 6))
        # shap.plots.waterfall(shap_values[0], show=False)
        # plt.tight_layout()
        # plt.savefig(shap_plot_path)
        # plt.close()

        # --- Generate SHAP values ---
        # explainer = shap.Explainer(model, features_df)
        # shap_values = explainer(features_df)
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(features_df)


        # --- Prepare data for cleaner plot ---
        # shap_df = pd.DataFrame({
        #     'Feature': features_df.columns,
        #     'SHAP Value': shap_values.values[0],
        #     'Feature Value': features_df.iloc[0].values
        # })
        shap_df = pd.DataFrame({
            'Feature': features_df.columns,
            'SHAP Value': shap_values[0],
            'Feature Value': features_df.iloc[0].values
        })


        # Replace technical names with readable ones
        feature_labels = {
            'Gender': 'Gender (Male=1)',
            'Married': 'Married (Yes=1)',
            'Self_Employed': 'Self Employed (Yes=1)',
            'Dependents': 'Number of Dependents',
            'ApplicantIncome': 'Applicant Income',
            'CoapplicantIncome': 'Co-applicant Income',
            'LoanAmount': 'Loan Amount',
            'Loan_Amount_Term': 'Loan Term (Days)',
            'Credit_History': 'Credit History (1=Good)',
            'Education_Not Graduate': 'Not Graduate',
            'Property_Area_Semiurban': 'Semiurban Property',
            'Property_Area_Urban': 'Urban Property'
        }

        shap_df['Feature'] = shap_df['Feature'].map(feature_labels)
        shap_df = shap_df.reindex(shap_df['SHAP Value'].abs().sort_values(ascending=False).index)
        shap_df = shap_df.head(8)  # top 8 contributing features

        # --- Create custom horizontal bar chart ---
        plt.figure(figsize=(10, 6))
        colors = ['#28a745' if v > 0 else '#dc3545' for v in shap_df['SHAP Value']]
        plt.barh(shap_df['Feature'], shap_df['SHAP Value'], color=colors)
        plt.xlabel("Impact on Loan Approval Prediction")
        plt.title("Top Factors Influencing This Decision")
        plt.gca().invert_yaxis()  # top = strongest contributor
        plt.grid(alpha=0.3, linestyle='--')
        plt.tight_layout()
        plt.draw()

        # Save plot
        shap_plot_path = os.path.join(app.root_path, "static", "shap_plot.png")
        plt.savefig(shap_plot_path)
        plt.close()


        # --- Phase 1.2: Probability-based decision messaging ---
        approval_prob = proba[1]  # Probability of approval

        # Determine main status
        if approval_prob >= 0.6:
            status_main = "Approved"
        elif approval_prob <= 0.4:
            status_main = "Rejected"
        else:
            status_main = "Review Required"

        # Prepare probability message and color
        if approval_prob >= 0.6:
            probability_text = f"Confidence: {approval_prob*100:.1f}%"
            prob_color = "white"
            prob_bg = "#28a745"  # green
        elif approval_prob <= 0.4:
            probability_text = f"Confidence: {(1-approval_prob)*100:.1f}%"
            prob_color = "white"
            prob_bg = "#dc3545"  # red
        else:
            probability_text = f"Confidence: {approval_prob*100:.1f}% (Borderline)"
            prob_color = "white"
            prob_bg = "#fd7e14"  # orange

        # --- render the submit page ---
        return render_template(
            'submit.html',
            status_main=status_main,
            probability_text=probability_text,
            prob_color=prob_color,
            prob_bg=prob_bg,
            shap_plot="shap_plot.png"
        )

    except Exception as e:
        print("Error during prediction:", e)
        return "Something went wrong during prediction. Please try again."

# Run the app (for local dev only)
if __name__ == '__main__':
    app.run(debug=True)
