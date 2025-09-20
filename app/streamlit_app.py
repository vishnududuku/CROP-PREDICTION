import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier

# ========================
# Load model & scaler
# ========================
@st.cache_resource
def load_artifacts():
    model = pickle.load(open("../saved_models/best_model.pkl", "rb"))
    scaler = pickle.load(open("../saved_models/scaler.pkl", "rb"))
    return model, scaler

model, scaler = load_artifacts()

# ========================
# App Config
# ========================
st.set_page_config(
    page_title="🌱 Smart Crop Recommendation System",
    page_icon="🌾",
    layout="wide"
)

# ========================
# Custom Styles
# ========================
st.markdown("""
    <style>
    .main { background-color: #F8F9FA; }
    .big-font { font-size:28px !important; font-weight:700; color:#2C3E50; }
    .small-font { font-size:16px !important; color:#7F8C8D; }
    .stButton>button { background-color:#27AE60; color:white; border-radius:10px; font-size:18px; }
    </style>
""", unsafe_allow_html=True)

# ========================
# Sidebar
# ========================
st.sidebar.title("🔧 Input Parameters")
st.sidebar.markdown("Adjust the soil & climate values below:")

N = st.sidebar.slider("Nitrogen (N)", 0, 140, 90)
P = st.sidebar.slider("Phosphorus (P)", 5, 145, 40)
K = st.sidebar.slider("Potassium (K)", 5, 205, 40)
temperature = st.sidebar.slider("Temperature (°C)", 8, 45, 25)
humidity = st.sidebar.slider("Humidity (%)", 10, 100, 80)
ph = st.sidebar.slider("Soil pH", 3.5, 9.5, 6.5)
rainfall = st.sidebar.slider("Rainfall (mm)", 20, 300, 200)

# ========================
# Prediction Function
# ========================
def predict_crop(features):
    features = np.array([features])
    features = scaler.transform(features)
    return model.predict(features)[0]

if st.sidebar.button("🌾 Recommend Crop"):
    crop = predict_crop([N, P, K, temperature, humidity, ph, rainfall])
    st.success(f"🌱 Recommended Crop: **{crop.upper()}**")

# ========================
# Dashboard Layout
# ========================
st.title("🌱 Smart Crop Recommendation Dashboard")
st.markdown("### An ML-powered system to guide farmers in choosing the right crop.")

# Metrics Section
col1, col2, col3 = st.columns(3)
col1.metric("Model Used", "Random Forest")


# Visual Insights (Sample charts)
df = pd.read_csv("../data/Crop_recommendation.csv")

# Crop distribution
st.markdown("### 📊 Crop Distribution in Dataset")
fig, ax = plt.subplots(figsize=(8,4))
df['label'].value_counts().plot(kind="bar", ax=ax)
ax.set_title("Number of Samples per Crop")
st.pyplot(fig)

# Correlation Heatmap
st.markdown("### 🔎 Feature Correlation Heatmap")
numeric_df = df.drop("label", axis=1)  # drop categorical target
fig2, ax2 = plt.subplots(figsize=(10,6))
corr = numeric_df.corr()
im = ax2.imshow(corr, cmap="coolwarm")
plt.colorbar(im, ax=ax2)
ax2.set_xticks(np.arange(len(corr.columns)))
ax2.set_yticks(np.arange(len(corr.columns)))
ax2.set_xticklabels(corr.columns, rotation=45)
ax2.set_yticklabels(corr.columns)
st.pyplot(fig2)
