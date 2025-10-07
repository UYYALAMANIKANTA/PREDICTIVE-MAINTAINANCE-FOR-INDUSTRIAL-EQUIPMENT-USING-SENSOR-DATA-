import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# --- Load model and scaler ---
model = load_model("dnn_predictive_maintenance.h5")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Predictive Maintenance", layout="centered")
st.title("🔧 Predictive Maintenance Classifier")

st.markdown("""
This app predicts machine failure based on sensor and operational data.
Please enter the machine's conditions below:
""")

# --- Input form ---
with st.form("input_form"):
    type_map = {"L": 0, "M": 1, "H": 2}

    type_input = st.selectbox("Type", options=type_map.keys())
    air_temp = st.number_input("Air temperature [K]")
    process_temp = st.number_input("Process temperature [K]")
    rpm = st.number_input("Rotational speed [rpm]")
    torque = st.number_input("Torque [Nm]")
    tool_wear = st.number_input("Tool wear [min]")

    submitted = st.form_submit_button("Predict")

# --- Prediction ---
if submitted:
    try:
        # Prepare input for prediction
        input_data = np.array([[
            type_map[type_input],
            air_temp,
            process_temp,
            rpm,
            torque,
            tool_wear,
            0  # 'Failure Type' is always 0 (No Failure)
        ]])

        input_scaled = scaler.transform(input_data)
        prediction_proba = model.predict(input_scaled)[0][0]
        prediction = int(prediction_proba > 0.5)

        # --- Output prediction ---
        st.subheader("🧠 Prediction Result")
        if prediction == 1:
            st.error(f"⚠️ FAILURE predicted with probability: **{prediction_proba:.2f}**")
        else:
            st.success(f"✅ NO FAILURE predicted with probability: **{prediction_proba:.2f}**")

    except Exception as e:
        st.error("🚫 Please fill in all fields correctly.")
        st.exception(e)
