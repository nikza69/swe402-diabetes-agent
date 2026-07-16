import joblib
import pandas as pd


model = joblib.load("diabetes_model.joblib")

sample = pd.DataFrame(
    [
        {
            "age": 58,
            "gender": "Male",
            "polyuria": "Yes",
            "polydipsia": "Yes",
            "sudden_weight_loss": "Yes",
            "weakness": "Yes",
            "polyphagia": "Yes",
            "genital_thrush": "No",
            "visual_blurring": "Yes",
            "itching": "Yes",
            "irritability": "Yes",
            "delayed_healing": "Yes",
            "partial_paresis": "Yes",
            "muscle_stiffness": "Yes",
            "alopecia": "No",
            "obesity": "Yes",
        }
    ]
)

print("Prediction:", model.predict(sample))
print("Probabilities:", model.predict_proba(sample))