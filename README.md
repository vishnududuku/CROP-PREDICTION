# 🌱 Smart Crop Recommendation System

An **ML-powered crop recommendation system** that predicts the most suitable crop for cultivation based on **soil nutrients and climatic conditions**.

---

## 🚀 Features
- 📊 **Exploratory Data Analysis (EDA)** with interactive visualizations.
- 🤖 Multiple ML models: Logistic Regression, Random Forest, and SVM.
- 🎯 Achieved **92%+ accuracy** using Random Forest Classifier.
- 🌐 **Streamlit Web App** for real-time user-friendly predictions.
- 📦 Modular project structure (production-ready).
- 💾 Model & scaler saved for deployment.

---

## 📂 Project Structure
crop_prediction_project/
│── data/ # Dataset
│── notebooks/ # Jupyter notebook (EDA + Modeling)
│── src/ # Modular Python code
│── app/ # Streamlit web app
│── saved_models/ # Trained model & scaler
│── requirements.txt
│── README.md


---

## ⚙️ Installation
```bash
git clone https://github.com/yourusername/crop_prediction_project.git
cd crop_prediction_project
pip install -r requirements.txt

▶️ Usage
Run Jupyter Notebook
jupyter notebook notebooks/eda_and_modeling.ipynb

Run Streamlit App
cd app
streamlit run streamlit_app.py

🔮 Future Enhancements

Integration with IoT sensors for real-time soil & weather data.

Deployment on Streamlit Cloud / HuggingFace Spaces.

Add Deep Learning models for improved accuracy.