import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "wellness_purchase_model.joblib"
META_PATH = ROOT / "models" / "model_metadata.json"

st.set_page_config(page_title="Visit with Us | Wellness Package", page_icon="🌿", layout="centered")
st.title("🌿 Wellness Tourism Package — Buyer Prediction")
st.write("Enter a prospective customer's details to estimate the likelihood of purchasing the Wellness Tourism Package.")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error("Model file is missing. Run the training pipeline first.")
    st.stop()

model = load_model()
with open(META_PATH) as f:
    metadata = json.load(f)

with st.form("customer_form"):
    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Age", 18, 100, 35)
        contact = st.selectbox("Type of contact", ["Self Enquiry", "Company Invited"])
        city_tier = st.selectbox("City tier", [1, 2, 3], index=1)
        occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
        gender = st.selectbox("Gender", ["Male", "Female"])
        visitors = st.number_input("Number of people visiting", 1, 10, 2)
        property_star = st.selectbox("Preferred property star", [3, 4, 5], index=0)
        marital = st.selectbox("Marital status", ["Single", "Married", "Divorced"])
        trips = st.number_input("Number of trips per year", 0, 30, 3)
    with c2:
        passport = st.selectbox("Has passport?", [0, 1], format_func=lambda x: "Yes" if x else "No")
        own_car = st.selectbox("Owns a car?", [0, 1], format_func=lambda x: "Yes" if x else "No")
        children = st.number_input("Children below age 5", 0, 10, 0)
        designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
        income = st.number_input("Monthly income", 0, 1000000, 25000, step=1000)
        satisfaction = st.selectbox("Pitch satisfaction score", [1, 2, 3, 4, 5], index=2)
        product = st.selectbox("Product pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
        followups = st.number_input("Number of follow-ups", 0, 20, 3)
        duration = st.number_input("Duration of pitch (minutes)", 0.0, 120.0, 10.0, step=1.0)
    submitted = st.form_submit_button("Predict purchase likelihood")

if submitted:
    row = pd.DataFrame([{
        "Age": age, "TypeofContact": contact, "CityTier": city_tier,
        "DurationOfPitch": duration, "Occupation": occupation, "Gender": gender,
        "NumberOfPersonVisiting": visitors, "NumberOfFollowups": followups,
        "ProductPitched": product, "PreferredPropertyStar": property_star,
        "MaritalStatus": marital, "NumberOfTrips": trips, "Passport": passport,
        "PitchSatisfactionScore": satisfaction, "OwnCar": own_car,
        "NumberOfChildrenVisiting": children, "Designation": designation,
        "MonthlyIncome": income
    }])
    probability = float(model.predict_proba(row)[0, 1])
    prediction = int(probability >= metadata.get("threshold", 0.5))
    st.metric("Estimated purchase probability", f"{probability:.1%}")
    if prediction:
        st.success("High likelihood segment: consider prioritising this customer for a wellness package campaign.")
    else:
        st.info("Lower likelihood segment: consider a nurture campaign or further qualification before outreach.")
    st.caption("This is a model-based estimate, not a guarantee. Use fair, compliant marketing practices and validate campaign outcomes.")
