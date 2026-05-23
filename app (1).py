# =====================================================
# STREAMLIT APP: Taxi Fare Analysis & Prediction
# =====================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import time
import base64

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Taxi Fare Analysis & Prediction",
    layout="wide"
)

# =====================================================
# BACKGROUND IMAGE (BASE64)
# =====================================================
def set_bg(image_file):
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image:
                linear-gradient(rgba(0,0,0,0.75), rgba(0,0,0,0.75)),
                url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

set_bg("bg.jpg")

# =====================================================
# ENHANCED CUSTOM CSS + JS FOR ENTER KEY
# =====================================================
st.markdown("""
<style>
/* Import Google Font */
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;500;700&display=swap');

/* Global Font Settings */
body, .stApp, [data-testid="stMarkdownContainer"] {
    font-family: 'Poppins', sans-serif;
    color: white;
}

/* Streamlit Subheaders */
.stSubheader {
    color: #34D399 !important;
    font-weight: 700;
    font-size: 24px;
    margin-bottom: 20px;
    text-transform: uppercase;
    letter-spacing: 1px;
    border-bottom: 2px solid rgba(52, 211, 153, 0.3);
    padding-bottom: 10px;
}

/* Center main heading with Glow */
.center-title {
    text-align: center;
    font-size: 65px;
    font-weight: 800;
    color: white;
    margin-bottom: 5px;
    text-shadow: 0 4px 15px rgba(0,0,0,0.8);
    background: linear-gradient(to right, #fff, #a7f3d0);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* Feature Labels */
.feature-label {
    font-size: 18px;
    font-weight: 600;
    color: #d1d5db;
    margin-bottom: 8px;
    display: block;
}

/* Glassmorphism for Input Containers */
div[data-testid="stVerticalBlock"] > div[style*="flex-direction"] {
    background-color: rgba(255, 255, 255, 0.05);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border-radius: 20px;
    padding: 25px;
    border: 1px solid rgba(255, 255, 255, 0.1);
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
}

/* Styling Number Inputs */
input[type="number"] {
    background-color: rgba(0, 0, 0, 0.4) !important;
    color: white !important;
    border: 1px solid rgba(52, 211, 153, 0.5) !important;
    border-radius: 10px;
    padding: 10px;
    font-size: 16px;
}

/* Styling Selectbox (Dropdown) */
[data-testid="stSelectbox"] > div > div {
    background-color: rgba(0, 0, 0, 0.4) !important;
    color: white !important;
    border: 1px solid rgba(52, 211, 153, 0.5) !important;
    border-radius: 10px;
}
[data-testid="stSelectbox"] label {
    color: #d1d5db;
}

/* Button Styling - Gradient & Hover */
.stButton > button {
    background: linear-gradient(90deg, #059669, #34D399);
    color: white;
    border: none;
    border-radius: 50px;
    padding: 15px 40px;
    font-size: 18px;
    font-weight: 700;
    width: 100%;
    box-shadow: 0 4px 15px rgba(5, 150, 105, 0.4);
    transition: all 0.3s ease;
    margin-top: 20px;
}

.stButton > button:hover {
    transform: translateY(-3px);
    box-shadow: 0 6px 20px rgba(52, 211, 153, 0.6);
    background: linear-gradient(90deg, #047857, #10b981);
}

.stButton > button:active {
    transform: translateY(1px);
}

/* Prediction Result Card */
.price-text {
    font-size: 48px;
    font-weight: 800;
    color: #34D399;
    text-align: center;
    margin-top: 30px;
    padding: 20px;
    background: rgba(0, 0, 0, 0.6);
    border-radius: 15px;
    border: 2px solid #34D399;
    box-shadow: 0 0 20px rgba(52, 211, 153, 0.3);
    text-shadow: 0 0 10px rgba(52, 211, 153, 0.5);
}

/* Animation */
.fade-in {
    animation: fadeIn 1.0s cubic-bezier(0.22, 1, 0.36, 1);
}

@keyframes fadeIn {
    from { opacity: 0; transform: scale(0.95); }
    to { opacity: 1; transform: scale(1); }
}

/* Plot Figure Background */
figure {
    background-color: rgba(0,0,0,0.3);
    border-radius: 10px;
    padding: 10px;
}

</style>

<script>
    // Script to handle 'Enter' key to submit form
    document.addEventListener('keydown', function(e) {
        if (e.key === 'Enter') {
            // Find the primary button (Predict Fare)
            const buttons = Array.from(document.querySelectorAll('button[kind="primary"]'));
            // Find the specific button containing text "Predict Fare"
            const predictBtn = buttons.find(btn => btn.innerText.includes('Predict Fare'));
            
            if (predictBtn) {
                predictBtn.click();
            }
        }
    });
</script>
""", unsafe_allow_html=True)


# =====================================================
# TITLE (CENTERED)
# =====================================================
st.markdown('<div class="center-title">🚕 Taxi Fare Analysis & Prediction</div>', unsafe_allow_html=True)
st.markdown('<p style="text-align:center; color:#9ca3af; margin-bottom: 30px; font-size: 18px;">Cash vs Card Payment Method Analysis</p>', unsafe_allow_html=True)

# =====================================================
# LOAD DATA
# =====================================================
taxi_data = pd.read_csv("D:\yellow_tripdata_small.csv")

# =====================================================
# LOAD MODEL
# =====================================================
model = joblib.load("best_fare_model.pkl")

# =====================================================
# DASHBOARD LAYOUT
# =====================================================
left_col, right_col = st.columns([1, 3])

# =====================================================
# LEFT: PAYMENT METHOD PIE CHART
# =====================================================
with left_col:
    st.subheader("💳 Payment Preference")

    payment_counts = taxi_data['payment_type'].value_counts().sort_index()
    labels = ["Card", "Cash"]

    # Create figure with transparent background
    fig, ax = plt.subplots(figsize=(4, 4))
    fig.patch.set_facecolor('none') 
    ax.set_facecolor('none')
    
    wedges, texts, autotexts = ax.pie(
        payment_counts,
        labels=labels,
        autopct="%1.1f%%",
        startangle=90,
        colors=['#34D399', '#fbbf24'], # Green for Card, Amber for Cash
        textprops={'color':"white", 'weight': 'bold'}
    )
    
    # Style percentage text
    for autotext in autotexts:
        autotext.set_color('black')

    ax.axis("equal")
    st.pyplot(fig)

# =====================================================
# RIGHT: TAXI FARE PREDICTION
# =====================================================
with right_col:
    st.subheader("🎯 Taxi Fare Prediction")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="feature-label">Trip Distance (km)</div>', unsafe_allow_html=True)
        # ADDED step=0.10
        trip_distance = st.number_input("", min_value=0.0, value=2.0, step=0.10, key="dist", label_visibility="collapsed")

        st.markdown('<div class="feature-label">Trip Duration (minutes)</div>', unsafe_allow_html=True)
        # ADDED step=0.10
        duration = st.number_input("", min_value=1.0, value=10.0, step=0.10, key="dur", label_visibility="collapsed")

    with col2:
        st.markdown('<div class="feature-label">Passenger Count</div>', unsafe_allow_html=True)
        passenger_count = st.number_input("", min_value=1, max_value=6, value=1, key="pass", label_visibility="collapsed")

        st.markdown('<div class="feature-label">Payment Method</div>', unsafe_allow_html=True)
        payment_method = st.selectbox("", ["Card", "Cash"], key="pay", label_visibility="collapsed")

    payment_encoded = 1 if payment_method == "Card" else 2

    # =====================================================
    # ANIMATED PREDICTION
    # =====================================================
    if st.button("Predict Fare 🚀"):

        with st.spinner("Calculating estimated fare..."):
            progress = st.progress(0)
            for i in range(100):
                time.sleep(0.01)
                progress.progress(i + 1)

        input_data = np.array([[trip_distance, duration, passenger_count, payment_encoded]])
        predicted_fare = model.predict(input_data)

        st.markdown(
            f"""
            <div class="fade-in price-text">
                Estimated Taxi Fare: $ {predicted_fare[0]:.2f}
            </div>
            """,
            unsafe_allow_html=True
        )