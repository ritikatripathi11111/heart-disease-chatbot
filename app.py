import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from model import predict, get_feature_importance, FEATURE_DESCRIPTIONS
import time

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🫀 Heart Disease Prediction Chatbot",
    page_icon="🫀",
    layout="centered"
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .chat-msg-user {
        background: #1e3a5f;
        border-radius: 15px 15px 3px 15px;
        padding: 12px 16px;
        margin: 8px 0;
        color: white;
        text-align: right;
    }
    .chat-msg-bot {
        background: #1a1a2e;
        border-radius: 15px 15px 15px 3px;
        padding: 12px 16px;
        margin: 8px 0;
        color: white;
        border-left: 3px solid #e74c3c;
    }
    .risk-high { color: #e74c3c; font-size: 1.5rem; font-weight: bold; }
    .risk-low  { color: #2ecc71; font-size: 1.5rem; font-weight: bold; }
    .stButton>button {
        background-color: #e74c3c;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 8px 20px;
    }
</style>
""", unsafe_allow_html=True)

# ─── Questions Flow ──────────────────────────────────────────────────────────
QUESTIONS = [
    {"key": "name",      "q": "👋 Hello! I'm **HeartGuard AI** 🫀\n\nI'll help assess your heart disease risk through a quick conversation.\n\n**What's your name?**",
     "type": "text"},
    {"key": "age",       "q": "Nice to meet you, {name}! 😊\n\n**How old are you?** (Enter age in years)",
     "type": "number", "min": 1, "max": 120},
    {"key": "sex",       "q": "**What is your biological sex?**",
     "type": "select", "options": ["Male", "Female"]},
    {"key": "cp",        "q": "**Do you experience chest pain?**",
     "type": "select", "options": [
         "No chest pain",
         "Mild chest pain (atypical angina)",
         "Non-anginal chest pain",
         "Typical angina (severe chest pain)"]},
    {"key": "trestbps",  "q": "**What is your resting blood pressure?** (mm Hg)\n\n💡 Normal is around 120 mm Hg",
     "type": "number", "min": 80, "max": 220},
    {"key": "chol",      "q": "**What is your serum cholesterol level?** (mg/dl)\n\n💡 Normal is below 200 mg/dl",
     "type": "number", "min": 100, "max": 600},
    {"key": "fbs",       "q": "**Is your fasting blood sugar greater than 120 mg/dl?**",
     "type": "select", "options": ["No", "Yes"]},
    {"key": "restecg",   "q": "**What are your resting ECG results?**",
     "type": "select", "options": [
         "Normal",
         "ST-T wave abnormality",
         "Left ventricular hypertrophy"]},
    {"key": "thalach",   "q": "**What is your maximum heart rate achieved?** (bpm)\n\n💡 Typical range: 60–202 bpm",
     "type": "number", "min": 60, "max": 210},
    {"key": "exang",     "q": "**Do you experience chest pain/angina during exercise?**",
     "type": "select", "options": ["No", "Yes"]},
    {"key": "oldpeak",   "q": "**ST depression value from your ECG report?**\n\n💡 Enter 0 if not known",
     "type": "float", "min": 0.0, "max": 7.0},
    {"key": "slope",     "q": "**Slope of peak exercise ST segment?**",
     "type": "select", "options": [
         "Upsloping (good)",
         "Flat",
         "Downsloping (concerning)"]},
    {"key": "ca",        "q": "**Number of major vessels colored by fluoroscopy?** (0–3)\n\n💡 Enter 0 if not known",
     "type": "number", "min": 0, "max": 3},
    {"key": "thal",      "q": "**Thalassemia type?**",
     "type": "select", "options": [
         "Normal",
         "Fixed Defect",
         "Reversible Defect"]},
]

# ─── Value Mappings ──────────────────────────────────────────────────────────
MAPPINGS = {
    "sex":     {"Male": 1, "Female": 0},
    "cp":      {"No chest pain": 0, "Mild chest pain (atypical angina)": 1,
                "Non-anginal chest pain": 2, "Typical angina (severe chest pain)": 3},
    "fbs":     {"No": 0, "Yes": 1},
    "restecg": {"Normal": 0, "ST-T wave abnormality": 1, "Left ventricular hypertrophy": 2},
    "exang":   {"No": 0, "Yes": 1},
    "slope":   {"Upsloping (good)": 0, "Flat": 1, "Downsloping (concerning)": 2},
    "thal":    {"Normal": 1, "Fixed Defect": 2, "Reversible Defect": 3},
}

# ─── Health Tips ─────────────────────────────────────────────────────────────
def get_health_tips(answers, risk_score):
    tips = []
    if answers.get("chol", 0) > 200:
        tips.append("🥗 Reduce saturated fats — your cholesterol is high")
    if answers.get("trestbps", 0) > 130:
        tips.append("🧘 Manage stress and reduce sodium — blood pressure is elevated")
    if answers.get("fbs_raw") == "Yes":
        tips.append("🍎 Monitor blood sugar levels and reduce sugar intake")
    if answers.get("exang_raw") == "Yes":
        tips.append("🚶 Consult a doctor before intense exercise")
    if risk_score > 60:
        tips.append("🏥 Please consult a cardiologist soon")
        tips.append("💊 Consider regular heart health check-ups")
    else:
        tips.append("🏃 Keep up regular physical activity (30 min/day)")
        tips.append("😴 Maintain 7–8 hours of quality sleep")
    tips.append("🚭 Avoid smoking and limit alcohol consumption")
    return tips

# ─── Risk Gauge Chart ────────────────────────────────────────────────────────
def plot_gauge(risk_score):
    fig, ax = plt.subplots(figsize=(5, 3), subplot_kw={'projection': 'polar'})
    fig.patch.set_facecolor('#0f1117')
    ax.set_facecolor('#0f1117')

    theta = np.linspace(np.pi, 0, 100)
    ax.plot(theta[:33],  [0.8]*33,  color='#2ecc71', linewidth=8)
    ax.plot(theta[33:66],[0.8]*33,  color='#f39c12', linewidth=8)
    ax.plot(theta[66:],  [0.8]*34,  color='#e74c3c', linewidth=8)

    needle_angle = np.pi - (risk_score / 100) * np.pi
    ax.annotate("", xy=(needle_angle, 0.75), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color="white", lw=2))

    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.text(np.pi/2, 0.3, f"{risk_score}%", ha='center', va='center',
            fontsize=22, fontweight='bold',
            color='#e74c3c' if risk_score > 50 else '#2ecc71')
    ax.text(np.pi/2, 0.1, "Risk Score", ha='center', va='center',
            fontsize=10, color='white')

    plt.tight_layout()
    return fig

# ─── Feature Importance Chart ─────────────────────────────────────────────────
def plot_feature_importance():
    importance = get_feature_importance()
    sorted_imp = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True)[:8])

    fig, ax = plt.subplots(figsize=(6, 4))
    fig.patch.set_facecolor('#0f1117')
    ax.set_facecolor('#1a1a2e')

    bars = ax.barh(list(sorted_imp.keys()), list(sorted_imp.values()),
                   color=['#e74c3c' if v > 0.1 else '#3498db' for v in sorted_imp.values()])
    ax.set_xlabel("Importance", color='white')
    ax.set_title("Top Features Influencing Prediction", color='white', fontweight='bold')
    ax.tick_params(colors='white')
    for spine in ax.spines.values():
        spine.set_color('#333')
    plt.tight_layout()
    return fig

# ─── Session State Init ───────────────────────────────────────────────────────
if "step" not in st.session_state:
    st.session_state.step = 0
if "answers" not in st.session_state:
    st.session_state.answers = {}
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "result" not in st.session_state:
    st.session_state.result = None

# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown("## 🫀 HeartGuard AI")
st.markdown("*AI-Powered Heart Disease Risk Assessment Chatbot*")
st.divider()

# ─── Chat History Display ─────────────────────────────────────────────────────
for msg in st.session_state.chat_history:
    if msg["role"] == "bot":
        st.markdown(f'<div class="chat-msg-bot">🤖 {msg["content"]}</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="chat-msg-user">👤 {msg["content"]}</div>',
                    unsafe_allow_html=True)

# ─── Result Display ───────────────────────────────────────────────────────────
if st.session_state.result:
    result = st.session_state.result
    answers = st.session_state.answers
    risk = result['risk_score']

    st.divider()
    st.markdown("### 📊 Your Heart Health Report")

    col1, col2 = st.columns(2)
    with col1:
        st.pyplot(plot_gauge(risk))
    with col2:
        if result['prediction'] == 1:
            st.markdown(f'<p class="risk-high">⚠️ High Risk Detected</p>', unsafe_allow_html=True)
        else:
            st.markdown(f'<p class="risk-low">✅ Low Risk Detected</p>', unsafe_allow_html=True)
        st.metric("Risk Score", f"{risk}%")
        st.metric("Model Confidence", f"{result['confidence']}%")

    st.divider()
    st.markdown("### 🔍 Feature Importance")
    st.pyplot(plot_feature_importance())

    st.divider()
    st.markdown("### 💡 Personalized Health Tips")
    tips = get_health_tips(answers, risk)
    for tip in tips:
        st.markdown(f"- {tip}")

    st.divider()
    st.warning("⚠️ **Disclaimer:** This tool is for educational purposes only. Always consult a qualified medical professional for actual diagnosis.")

    if st.button("🔄 Start New Assessment"):
        for key in ['step', 'answers', 'chat_history', 'result']:
            del st.session_state[key]
        st.rerun()

# ─── Conversation Flow ────────────────────────────────────────────────────────
elif st.session_state.step < len(QUESTIONS):
    q = QUESTIONS[st.session_state.step]
    question_text = q["q"].replace("{name}", st.session_state.answers.get("name", ""))

    # Show current question
    st.markdown(f'<div class="chat-msg-bot">🤖 {question_text}</div>', unsafe_allow_html=True)

    with st.form(key=f"form_{st.session_state.step}"):
        val = None

        if q["type"] == "text":
            val = st.text_input("Your answer:", placeholder="Type here...")

        elif q["type"] == "number":
            val = st.number_input("Your answer:", min_value=q["min"], max_value=q["max"],
                                  value=q["min"], step=1)

        elif q["type"] == "float":
            val = st.number_input("Your answer:", min_value=q["min"], max_value=q["max"],
                                  value=q["min"], step=0.1, format="%.1f")

        elif q["type"] == "select":
            val = st.selectbox("Select:", q["options"])

        submitted = st.form_submit_button("➡️ Next")

        if submitted and val is not None:
            if q["type"] == "text" and not str(val).strip():
                st.error("Please enter a valid answer!")
            else:
                # Save raw answer for tips
                st.session_state.answers[f"{q['key']}_raw"] = val

                # Map value if needed
                if q["key"] in MAPPINGS:
                    mapped_val = MAPPINGS[q["key"]][val]
                else:
                    mapped_val = val

                st.session_state.answers[q["key"]] = mapped_val
                st.session_state.chat_history.append({"role": "bot", "content": question_text})
                st.session_state.chat_history.append({"role": "user", "content": str(val)})
                st.session_state.step += 1

                # If all questions done — predict
                if st.session_state.step == len(QUESTIONS):
                    input_data = {k: v for k, v in st.session_state.answers.items()
                                  if not k.endswith('_raw') and k != 'name'}
                    with st.spinner("🧠 Analyzing your heart health data..."):
                        time.sleep(1.5)
                        st.session_state.result = predict(input_data)

                st.rerun()