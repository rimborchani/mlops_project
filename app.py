
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

# Charger le modèle sauvegardé
saved_objects = joblib.load("weather_decision_tree.joblib")

model = saved_objects["model"]
label_encoder = saved_objects["label_encoder"]
feature_names = saved_objects["feature_names"]

# Créer l'application FastAPI
app = FastAPI()


# Définir les caractéristiques météo
class WeatherFeatures(BaseModel):
    precipitation: float
    temp_max: float
    temp_min: float
    wind: float


# Route de prédiction
@app.post("/predict")
def predict_weather(features: WeatherFeatures):

    # Préparer les nouvelles données
    X_new = pd.DataFrame(
        [[
            features.precipitation,
            features.temp_max,
            features.temp_min,
            features.wind
        ]],
        columns=feature_names
    )

    # Effectuer la prédiction
    prediction = model.predict(X_new)

    # Convertir le résultat numérique en catégorie météo
    weather_name = label_encoder.inverse_transform(prediction)[0]

    return {
        "predicted_weather": weather_name
    }
