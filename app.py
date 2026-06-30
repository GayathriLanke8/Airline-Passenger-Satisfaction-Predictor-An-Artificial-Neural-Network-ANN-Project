import streamlit as st
import numpy as np
import pandas as pd
import pickle
import tensorflow as tf

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Airline Passenger Satisfaction Predictor",
    page_icon="✈️",
    layout="centered",
)

# ── Load artefacts ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open("preprocessor.pkl", "rb") as f:
        preprocessor = pickle.load(f)
    model = tf.keras.models.load_model("model.keras")
    return preprocessor, model

try:
    preprocessor, model = load_artifacts()
    artifacts_loaded = True
except Exception as e:
    artifacts_loaded = False
    load_error = str(e)

# ── UI ─────────────────────────────────────────────────────────────────────────
st.title("✈️ Airline Passenger Satisfaction Predictor")
st.markdown(
    "Enter passenger and flight details below to predict whether the "
    "passenger will be **satisfied** or **neutral/dissatisfied**."
)

if not artifacts_loaded:
    st.error(
        f"⚠️ Could not load model artefacts. "
        f"Make sure `preprocessor.pkl` and `model.keras` are in the same "
        f"directory as this script.\n\n`{load_error}`"
    )
    st.stop()

st.divider()

# ── Input form ─────────────────────────────────────────────────────────────────
with st.form("passenger_form"):
    st.subheader("Passenger Details")

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        customer_type = st.selectbox(
            "Customer Type", ["Loyal Customer", "disloyal Customer"]
        )
        type_of_travel = st.selectbox(
            "Type of Travel", ["Personal Travel", "Business travel"]
        )

    with col2:
        age = st.number_input("Age", min_value=7, max_value=85, value=35, step=1)
        flight_distance = st.number_input(
            "Flight Distance", min_value=31, max_value=4983, value=800, step=1
        )
        st.selectbox(
            "Class (Business / Eco / Eco Plus)",
            ["Business", "Eco", "Eco Plus"],
            help="Not used by the trained model — included for reference only.",
        )

    st.divider()
    st.subheader("Delays (minutes)")
    col3, col4 = st.columns(2)
    with col3:
        departure_delay = st.number_input(
            "Departure Delay in Minutes", min_value=0, value=0, step=1
        )
    with col4:
        arrival_delay = st.number_input(
            "Arrival Delay in Minutes", min_value=0, value=0, step=1
        )

    st.divider()
    st.subheader("Service Ratings (0 = Not Applicable, 1 = Poor, 5 = Excellent)")

    col5, col6 = st.columns(2)
    with col5:
        wifi = st.slider("Inflight wifi service", 0, 5, 3)
        time_convenient = st.slider("Departure/Arrival time convenient", 0, 5, 3)
        online_booking = st.slider("Ease of Online booking", 0, 5, 3)
        gate_location = st.slider("Gate location", 0, 5, 3)
        food_drink = st.slider("Food and drink", 0, 5, 3)
        online_boarding = st.slider("Online boarding", 0, 5, 3)
        seat_comfort = st.slider("Seat comfort", 0, 5, 3)

    with col6:
        entertainment = st.slider("Inflight entertainment", 0, 5, 3)
        onboard_service = st.slider("On-board service", 0, 5, 3)
        legroom = st.slider("Leg room service", 0, 5, 3)
        baggage_handling = st.slider("Baggage handling", 0, 5, 3)
        checkin_service = st.slider("Checkin service", 0, 5, 3)
        inflight_service = st.slider("Inflight service", 0, 5, 3)
        cleanliness = st.slider("Cleanliness", 0, 5, 3)

    threshold = st.slider(
        "Decision Threshold",
        min_value=0.1, max_value=0.9, value=0.5, step=0.05,
        help="Lower threshold → more sensitive (predicts 'satisfied' more easily)"
    )

    submitted = st.form_submit_button("🔍 Predict Satisfaction", use_container_width=True)

# ── Prediction ──────────────────────────────────────────────────────────────────
if submitted:
    row = pd.DataFrame([{
        "Gender":                              gender,
        "Customer Type":                       customer_type,
        "Age":                                 age,
        "Type of Travel":                      type_of_travel,
        "Flight Distance":                     flight_distance,
        "Inflight wifi service":               wifi,
        "Departure/Arrival time convenient":   time_convenient,
        "Ease of Online booking":              online_booking,
        "Gate location":                       gate_location,
        "Food and drink":                      food_drink,
        "Online boarding":                     online_boarding,
        "Seat comfort":                        seat_comfort,
        "Inflight entertainment":              entertainment,
        "On-board service":                    onboard_service,
        "Leg room service":                    legroom,
        "Baggage handling":                    baggage_handling,
        "Checkin service":                     checkin_service,
        "Inflight service":                    inflight_service,
        "Cleanliness":                         cleanliness,
        "Departure Delay in Minutes":          departure_delay,
        "Arrival Delay in Minutes":             arrival_delay,
    }])

    try:
        X_transformed = preprocessor.transform(row)
        prob = float(model.predict(X_transformed, verbose=0)[0][0])
        prediction = int(prob >= threshold)

        st.divider()
        st.subheader("Result")

        col_r1, col_r2 = st.columns(2)
        with col_r1:
            st.metric("Satisfaction Probability", f"{prob:.1%}")
        with col_r2:
            st.metric("Total Delay", f"{departure_delay + arrival_delay} min")

        if prediction == 1:
            st.success(
                f"😊 **SATISFIED** — This passenger is predicted to be satisfied "
                f"(probability: {prob:.1%}).",
                icon="😊",
            )
        else:
            st.warning(
                f"😐 **NEUTRAL / DISSATISFIED** — This passenger is predicted to be "
                f"neutral or dissatisfied (probability of satisfaction: {prob:.1%}).",
                icon="😐",
            )

        # Feature summary
        with st.expander("View computed features"):
            st.dataframe(row, use_container_width=True)

    except Exception as e:
        st.error(f"Prediction failed: {e}")

# ── Footer ──────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Model: 3-layer neural network (RMSprop, lr≈0.0068, tanh activations, "
    "Optuna-tuned with BatchNorm + Dropout) trained on the Airline Passenger "
    "Satisfaction dataset. Test accuracy ≈ 93.8%."
)
