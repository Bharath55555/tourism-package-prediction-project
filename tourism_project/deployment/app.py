from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
model = joblib.load(HERE / "best_model.joblib")
feature_columns = joblib.load(HERE / "feature_columns.joblib")

# Same ordinal mappings used in data_prep.py
PRODUCT_ORDER = {"Basic": 0, "Standard": 1, "Deluxe": 2, "Super Deluxe": 3, "King": 4}
DESIGNATION_ORDER = {"Executive": 0, "Manager": 1, "Senior Manager": 2, "AVP": 3, "VP": 4}

st.set_page_config(page_title="Wellness Tourism Package Prediction", page_icon="🧳")
st.title("Wellness Tourism Package Prediction")
st.write("Enter the customer details to predict whether they will purchase the package.")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=100, value=35)
    city_tier = st.selectbox("City Tier", [1, 2, 3])
    type_of_contact = st.selectbox("Type of Contact", ["Company Invited", "Self Enquiry"])
    occupation = st.selectbox(
        "Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"]
    )
    gender = st.selectbox("Gender", ["Female", "Male"])
    marital_status = st.selectbox("Marital Status", ["Married", "Unmarried", "Divorced"])
    designation = st.selectbox("Designation", list(DESIGNATION_ORDER))
    monthly_income = st.number_input("Monthly Income", min_value=1000, max_value=200000, value=20000, step=500)
    passport = st.selectbox("Has Passport", ["No", "Yes"])
    own_car = st.selectbox("Owns Car", ["No", "Yes"])

with col2:
    num_persons = st.number_input("Number of Persons Visiting", min_value=1, max_value=10, value=3)
    num_children = st.number_input("Number of Children Visiting (under 5)", min_value=0, max_value=5, value=0)
    preferred_star = st.selectbox("Preferred Property Star", [3, 4, 5])
    num_trips = st.number_input("Number of Trips per Year", min_value=1, max_value=30, value=3)
    product_pitched = st.selectbox("Product Pitched", list(PRODUCT_ORDER))
    pitch_duration = st.number_input("Duration of Pitch (minutes)", min_value=1, max_value=150, value=15)
    num_followups = st.number_input("Number of Follow-ups", min_value=0, max_value=10, value=3)
    pitch_score = st.slider("Pitch Satisfaction Score", 1, 5, 3)

# Build the raw input row
input_df = pd.DataFrame([{
    "Age": age,
    "CityTier": city_tier,
    "DurationOfPitch": pitch_duration,
    "NumberOfPersonVisiting": num_persons,
    "NumberOfFollowups": num_followups,
    "ProductPitched": PRODUCT_ORDER[product_pitched],
    "PreferredPropertyStar": preferred_star,
    "NumberOfTrips": num_trips,
    "Passport": 1 if passport == "Yes" else 0,
    "PitchSatisfactionScore": pitch_score,
    "OwnCar": 1 if own_car == "Yes" else 0,
    "NumberOfChildrenVisiting": num_children,
    "Designation": DESIGNATION_ORDER[designation],
    "MonthlyIncome": monthly_income,
    "TypeofContact": type_of_contact,
    "Occupation": occupation,
    "Gender": gender,
    "MaritalStatus": marital_status,
}])

# One-hot encode, then align to the exact training columns (missing dummies -> 0)
input_df = pd.get_dummies(input_df, columns=["TypeofContact", "Occupation", "Gender", "MaritalStatus"], dtype=int)
input_df = input_df.reindex(columns=feature_columns, fill_value=0)

if st.button("Predict"):
    proba = model.predict_proba(input_df)[0, 1]
    pred = int(proba >= 0.5)
    if pred == 1:
        st.success(f"Likely to purchase the package (probability {proba:.1%}).")
    else:
        st.warning(f"Unlikely to purchase the package (probability {proba:.1%}).")
    with st.expander("Model input"):
        st.dataframe(input_df)
