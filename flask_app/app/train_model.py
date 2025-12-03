import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

MODEL_PATH = "C:/Users/Lenovo/flask_app/app/model/rice_model.h5"

# Load trained model
model = load_model(MODEL_PATH)

# Class labels (must match directory names)
CLASS_NAMES = ["bacterial_leaf_blight", "brown_spot", "leaf_smut"]

def predict_disease(image_path):
    """Return predicted disease + confidence."""
    img = load_img(image_path, target_size=(224, 224))
    img_arr = img_to_array(img) / 255.0
    img_arr = np.expand_dims(img_arr, axis=0)

    preds = model.predict(img_arr)[0]
    index = np.argmax(preds)
    confidence = float(preds[index])

    return CLASS_NAMES[index], confidence


def analyze_damage(disease, confidence):
    """Simple rule-based logic to estimate recovery + treatments."""

    if disease == "bacterial_leaf_blight":
        severity = "High"
        recoverable = False
        recommendation = "Not recoverable. Suggest planting Corn or Mungbean next season."
        recovery_days = None
        fertilizer = None

    elif disease == "brown_spot":
        severity = "Medium"
        recoverable = True
        recovery_days = 18
        fertilizer = "Apply Nitrogen-rich fertilizer and improve field drainage."
        recommendation = "Crop can recover with treatment."

    elif disease == "leaf_smut":
        severity = "Low"
        recoverable = True
        recovery_days = 12
        fertilizer = "Apply balanced NPK fertilizer."
        recommendation = "Recovery expected."

    else:
        severity = "Unknown"
        recoverable = None
        recovery_days = None
        fertilizer = None
        recommendation = "Unable to analyze."

    return {
        "disease": disease,
        "confidence": confidence,
        "severity": severity,
        "recoverable": recoverable,
        "recovery_days": recovery_days,
        "fertilizer": fertilizer,
        "recommendation": recommendation
    }