import joblib

# Load trained model
model = joblib.load('../models/spam_classifier.pkl')

# Test message
message = input("Enter a message: ")

# Predict
prediction = model.predict([message])[0]

# Confidence
confidence = model.predict_proba([message]).max() * 100

# Output
if prediction == 1:
    print(f"\nSPAM detected with {confidence:.2f}% confidence")
else:
    print(f"\nHAM detected with {confidence:.2f}% confidence")