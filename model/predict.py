import joblib
import pandas as pd

with open("model/model.pkl", 'rb') as f:
    model = joblib.load(f)

Model_VERSION = '1.0.0'

def predict_output(user_input: dict):
    # Convert dict to DataFrame
    input_df = pd.DataFrame([user_input])
    
    # Get class labels
    class_labels = model.classes_.tolist()

    # Make prediction
    output = model.predict(input_df)
    predicted_category = str(output[0])

    # Get probabilities for all classes
    probabilities = model.predict_proba(input_df)[0]
    confidence = max(probabilities)

    # Create mapping of class -> probability
    class_probs = dict(zip(class_labels, map(lambda p: round(p, 4), probabilities)))

    return {
        "predicted_category": predicted_category,
        "confidence": round(confidence, 4),
        "class_probabilities": class_probs
    }