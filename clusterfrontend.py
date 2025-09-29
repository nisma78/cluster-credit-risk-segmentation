import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# Increase maximum number of cells Pandas Styler can render
pd.set_option("styler.render.max_elements", 1000000)  # allow up to 1 million cells

st.set_page_config(page_title="Credit Risk Prediction", layout="wide", page_icon="💳")

st.markdown("""
<style>
body, .stApp, .stButton button, .stTextInput input, .css-1d391kg {
    font-family: 'Times New Roman', serif !important;
    background: linear-gradient(-45deg, #fceabb, #f8b500, #fcd5ce, #a1c4fd);
    background-size: 400% 400%;
    animation: gradientBG 15s ease infinite;
}
@keyframes gradientBG {
    0%{background-position:0% 50%}
    50%{background-position:100% 50%}
    100%{background-position:0% 50%}
}
.gradient-title {
    font-size: 42px;
    font-weight: bold;
    background: linear-gradient(to right, #6a11cb, #2575fc, #fcb045);
    -webkit-background-clip: text;
    color: transparent;
    text-align: center;
    margin-bottom: 25px;
}
.low-risk {
    background: linear-gradient(90deg, #a8e6cf, #379683);
    border-radius: 12px;
    padding: 18px;
    color: white;
    font-weight: bold;
    text-align: center;
    font-size: 26px;
}
.moderate-risk {
    background: linear-gradient(90deg, #fff3b0, #ff6f3c);
    border-radius: 12px;
    padding: 18px;
    color: white;
    font-weight: bold;
    text-align: center;
    font-size: 26px;
}
.high-risk {
    background: linear-gradient(90deg, #ff6b6b, #000000);
    border-radius: 12px;
    padding: 18px;
    color: white;
    font-weight: bold;
    text-align: center;
    font-size: 26px;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="gradient-title">💳 Credit Risk Segmentation 💳</h1>', unsafe_allow_html=True)

st.header("Manual Input", anchor=None)

age = st.number_input("Age of Applicant", min_value=18, max_value=100, value=30)
income = st.number_input("Annual Income", min_value=1000, step=1000, value=30000)
home_ownership = st.selectbox("Home Ownership", ["RENT", "OWN", "MORTGAGE", "OTHER"])
emp_length = st.number_input("Employment Length (years)", min_value=0, max_value=50, value=5)
loan_intent = st.selectbox("Loan Intent", ["EDUCATION", "PERSONAL", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION","HOME"])
loan_grade = st.selectbox("Loan Grade", ["A","B","C","D","E","F","G"])
loan_amnt = st.number_input("Loan Amount", min_value=500, step=500, value=5000)
loan_int_rate = st.number_input("Interest Rate (%)", min_value=1.0, max_value=40.0, step=0.1, value=12.0)
loan_percent_income = st.number_input("Loan Percent Income (loan_amnt/income)", min_value=0.0, max_value=1.0, step=0.01, value=0.2)
default_on_file = st.selectbox("Previous Default on File", ["N", "Y"])
cred_hist_len = st.number_input("Credit History Length (years)", min_value=0, max_value=50, value=5)

st.header("Or Upload CSV", anchor=None)
uploaded_file = st.file_uploader("Upload CSV with same columns", type=["csv"])

def grade_to_numeric(grade):
    mapping = {"A":1, "B":2, "C":3, "D":4, "E":5, "F":6, "G":7}
    return mapping.get(grade, 4)

def home_to_numeric(home):
    mapping = {"RENT":0, "OWN":1, "MORTGAGE":2, "OTHER":0}
    return mapping.get(home,0)

def intent_to_numeric(intent):
    mapping = {"EDUCATION":0,"PERSONAL":2,"MEDICAL":1,"VENTURE":1,"HOMEIMPROVEMENT":0,"DEBTCONSOLIDATION":2}
    return mapping.get(intent,1)

def default_to_numeric(val):
    return 1 if val=="Y" else 0

def compute_weighted_risk(df):
    risk_score = (
        df["cb_person_default_on_file"]*0.25 +
        df["loan_percent_income"]*0.20 +
        df["loan_int_rate"]/100*0.15 +
        df["loan_grade_numeric"]/7*0.15 +
        df["person_income"]/df["person_income"].max()*0.10 +
        df["cb_person_cred_hist_length"]/df["cb_person_cred_hist_length"].max()*0.05 +
        df["loan_amnt"]/df["loan_amnt"].max()*0.03 +
        df["person_emp_length"]/df["person_emp_length"].max()*0.02 +
        df["home_numeric"]/2*0.02 +
        df["intent_numeric"]/2*0.02 +
        df["person_age"]/100*0.01
    )
    
    # Updated thresholds for accurate high-risk detection
    conditions = [
        (risk_score < 0.30),                 # Low Risk
        (risk_score >= 0.30) & (risk_score < 0.55),  # Moderate Risk
        (risk_score >= 0.55)                 # High Risk
    ]
    
    choices = ["Low Risk 😊","Moderate Risk 😐 🤔","High Risk 😨 😱"]
    return pd.Series(np.select(conditions, choices, default="Moderate Risk 🟡"))

def display_risk_box(risk_label):
    if "Low" in risk_label:
        st.markdown(f'<div class="low-risk">{risk_label}</div>', unsafe_allow_html=True)
    elif "Moderate" in risk_label:
        st.markdown(f'<div class="moderate-risk">{risk_label}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="high-risk">{risk_label}</div>', unsafe_allow_html=True)

if st.button("Predict Manual Risk"):
    manual_input = pd.DataFrame([{
        "person_age": age,
        "person_income": income,
        "person_home_ownership": home_ownership,
        "person_emp_length": emp_length,
        "loan_intent": loan_intent,
        "loan_grade": loan_grade,
        "loan_amnt": loan_amnt,
        "loan_int_rate": loan_int_rate,
        "loan_percent_income": loan_percent_income,
        "cb_person_default_on_file": default_on_file,
        "cb_person_cred_hist_length": cred_hist_len
    }])
    
    manual_input["loan_grade_numeric"] = manual_input["loan_grade"].apply(grade_to_numeric)
    manual_input["home_numeric"] = manual_input["person_home_ownership"].apply(home_to_numeric)
    manual_input["intent_numeric"] = manual_input["loan_intent"].apply(intent_to_numeric)
    manual_input["cb_person_default_on_file"] = manual_input["cb_person_default_on_file"].apply(default_to_numeric)
    
    manual_input["risk_category"] = compute_weighted_risk(manual_input)
    display_risk_box(manual_input["risk_category"].iloc[0])

if uploaded_file is not None:
    df_csv = pd.read_csv(uploaded_file)
    
    df_csv["loan_grade_numeric"] = df_csv["loan_grade"].apply(grade_to_numeric)
    df_csv["home_numeric"] = df_csv["person_home_ownership"].apply(home_to_numeric)
    df_csv["intent_numeric"] = df_csv["loan_intent"].apply(intent_to_numeric)
    df_csv["cb_person_default_on_file"] = df_csv["cb_person_default_on_file"].apply(default_to_numeric)
    
    df_csv["risk_category"] = compute_weighted_risk(df_csv)
    
    st.subheader("CSV Risk Prediction Preview")
    
    def color_risk(val):
        if "Low" in val:
            return 'background: linear-gradient(90deg, #a8e6cf, #379683); color:white; font-weight:bold; text-align:center'
        elif "Moderate" in val:
            return 'background: linear-gradient(90deg, #fff3b0, #ff6f3c); color:white; font-weight:bold; text-align:center'
        else:
            return 'background: linear-gradient(90deg, #ff6b6b, #000000); color:white; font-weight:bold; text-align:center'
    
    st.dataframe(df_csv.style.applymap(color_risk, subset=["risk_category"]))
    
    fig = px.pie(df_csv, names="risk_category", title="Risk Level Distribution", color="risk_category",
                 color_discrete_map={"Low Risk 🟢":"green","Moderate Risk 🟡":"orange","High Risk 🔴":"red"})
    st.plotly_chart(fig, use_container_width=True)
    
    csv = df_csv.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download CSV with Risk", csv, "credit_risk_with_risk.csv", "text/csv")
