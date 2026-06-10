# 🫀 HeartGuard AI — Heart Disease Prediction Chatbot

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32-red)
![ML](https://img.shields.io/badge/ML-Ensemble%20Model-green)
![Accuracy](https://img.shields.io/badge/Accuracy-80.33%25-brightgreen)

> An AI-powered conversational chatbot that predicts heart disease risk using an Ensemble Machine Learning model (Random Forest + Logistic Regression + SVM), built with Streamlit.

---

## 🎯 Features

- 🤖 **Conversational Q&A Interface** — step-by-step chat-based data collection
- 🧠 **Ensemble ML Model** — combines RF + LR + SVM for higher accuracy
- 📊 **Risk Gauge Meter** — visual risk score (0–100%)
- 🔍 **Feature Importance Chart** — explains which factors influenced the prediction
- 💡 **Personalized Health Tips** — based on user's input data
- ⚠️ **Medical Disclaimer** — clearly states educational purpose

---

## 🧠 ML Model Details

| Model                  | Type               |
| ---------------------- | ------------------ |
| Random Forest          | Base Estimator     |
| Logistic Regression    | Base Estimator     |
| Support Vector Machine | Base Estimator     |
| **Voting Classifier**  | **Final Ensemble** |

| Metric               | Score              |
| -------------------- | ------------------ |
| Test Accuracy        | **80.33%**         |
| CV Accuracy (5-fold) | **82.66% ± 2.70%** |

---

## 📁 Project Structure

heart-disease-chatbot/
├── app.py # Streamlit chatbot UI
├── model.py # ML model training & prediction
├── train_model.py # One-time training script
├── requirements.txt # Dependencies
└── model/
├── heart_model.pkl # Trained ensemble model
└── scaler.pkl # StandardScaler

---

## 📊 Dataset

- **Source:** Cleveland Heart Disease Dataset (UCI ML Repository)
- **Samples:** 303 patients
- **Features:** 13 clinical attributes
- **Target:** Binary (0 = No Disease, 1 = Disease)

---

## 🚀 How to Run

```bash
# 1. Clone the repo
git clone https://github.com/ritikatripathi11111/heart-disease-chatbot.git
cd heart-disease-chatbot

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the model
python train_model.py

# 4. Run the chatbot
python -m streamlit run app.py
```

---

## 🖥️ Screenshots

> Conversational chatbot interface with risk gauge and feature importance chart.

---

## ⚠️ Disclaimer

This tool is for **educational purposes only** and should not be used as a substitute for professional medical advice.

---

## 👩‍💻 Author

**Ritika Tripathi**  
B.Tech CSE | Allenhouse Institute of Technology, Kanpur  
[GitHub](https://github.com/ritikatripathi11111)
