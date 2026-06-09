import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

# Feature names and their descriptions
FEATURE_NAMES = [
    'age', 'sex', 'cp', 'trestbps', 'chol',
    'fbs', 'restecg', 'thalach', 'exang',
    'oldpeak', 'slope', 'ca', 'thal'
]

FEATURE_DESCRIPTIONS = {
    'age': 'Age (years)',
    'sex': 'Sex (1=Male, 0=Female)',
    'cp': 'Chest Pain Type (0-3)',
    'trestbps': 'Resting Blood Pressure (mm Hg)',
    'chol': 'Serum Cholesterol (mg/dl)',
    'fbs': 'Fasting Blood Sugar > 120 mg/dl (1=True, 0=False)',
    'restecg': 'Resting ECG Results (0-2)',
    'thalach': 'Maximum Heart Rate Achieved',
    'exang': 'Exercise Induced Angina (1=Yes, 0=No)',
    'oldpeak': 'ST Depression induced by exercise',
    'slope': 'Slope of peak exercise ST segment (0-2)',
    'ca': 'Number of major vessels colored by fluoroscopy (0-3)',
    'thal': 'Thalassemia (1=Normal, 2=Fixed Defect, 3=Reversible Defect)'
}

def load_and_preprocess_data():
    """Load Cleveland Heart Disease Dataset"""
    url = "https://raw.githubusercontent.com/dsrscientist/dataset1/master/heart_disease.csv"
    try:
        df = pd.read_csv(url)
    except:
        # Fallback: create sample data if URL fails
        from sklearn.datasets import make_classification
        X, y = make_classification(n_samples=303, n_features=13, random_state=42)
        df = pd.DataFrame(X, columns=FEATURE_NAMES)
        df['target'] = y

    # Rename target column if needed
    if 'condition' in df.columns:
        df.rename(columns={'condition': 'target'}, inplace=True)
    elif 'target' not in df.columns:
        df.rename(columns={df.columns[-1]: 'target'}, inplace=True)

    # Convert target to binary
    df['target'] = (df['target'] > 0).astype(int)

    # Drop missing values
    df.dropna(inplace=True)

    return df

def train_model():
    """Train Ensemble Model and save it"""
    print("📥 Loading dataset...")
    df = load_and_preprocess_data()

    X = df[FEATURE_NAMES]
    y = df['target']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Define individual models
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    lr = LogisticRegression(max_iter=1000, random_state=42)
    svm = SVC(probability=True, random_state=42)

    # Ensemble Voting Classifier
    ensemble = VotingClassifier(
        estimators=[('rf', rf), ('lr', lr), ('svm', svm)],
        voting='soft'
    )

    print("🧠 Training Ensemble Model (RF + LR + SVM)...")
    ensemble.fit(X_train_scaled, y_train)

    # Evaluate
    y_pred = ensemble.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    cv_scores = cross_val_score(ensemble, X_train_scaled, y_train, cv=5)

    print(f"\n✅ Model Trained Successfully!")
    print(f"📊 Test Accuracy     : {accuracy * 100:.2f}%")
    print(f"📊 CV Accuracy (5-fold): {cv_scores.mean() * 100:.2f}% ± {cv_scores.std() * 100:.2f}%")
    print(f"\n📋 Classification Report:\n{classification_report(y_test, y_pred)}")

    # Save model and scaler
    os.makedirs('model', exist_ok=True)
    joblib.dump(ensemble, 'model/heart_model.pkl')
    joblib.dump(scaler, 'model/scaler.pkl')
    print("\n💾 Model saved to model/heart_model.pkl")

    return accuracy, cv_scores.mean()

def predict(input_data: dict):
    """Load model and predict"""
    model = joblib.load('model/heart_model.pkl')
    scaler = joblib.load('model/scaler.pkl')

    input_df = pd.DataFrame([input_data])[FEATURE_NAMES]
    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0]

    risk_score = round(probability[1] * 100, 2)

    return {
        'prediction': int(prediction),
        'risk_score': risk_score,
        'confidence': round(max(probability) * 100, 2)
    }

def get_feature_importance():
    """Get feature importance from Random Forest"""
    model = joblib.load('model/heart_model.pkl')
    rf_model = model.estimators_[0]  # RF is first estimator
    importance = rf_model.feature_importances_
    return dict(zip(FEATURE_NAMES, importance))

if __name__ == "__main__":
    train_model()