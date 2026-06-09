from model import train_model

if __name__ == "__main__":
    print("🫀 Heart Disease Prediction Model Training")
    print("=" * 45)
    accuracy, cv_accuracy = train_model()
    print("\n" + "=" * 45)
    print(f"🎯 Final Test Accuracy  : {accuracy * 100:.2f}%")
    print(f"🎯 Final CV Accuracy    : {cv_accuracy * 100:.2f}%")
    print("\n✅ Training Complete! Model ready to use.")