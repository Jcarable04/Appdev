import os
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array

# ==================================================
# LOAD HYBRID DAMAGE RECOVERY MODEL
# ==================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "damage_recovery_hybrid_model.h5")
ENCODER_PATH = os.path.join(BASE_DIR, "damage_encoders.pkl")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at: {MODEL_PATH}")
if not os.path.exists(ENCODER_PATH):
    raise FileNotFoundError(f"Encoders not found at: {ENCODER_PATH}")

model = load_model(MODEL_PATH)
encoder, scaler, numeric_cols, cat_cols = joblib.load(ENCODER_PATH)

print("Hybrid model and encoders loaded ✔\n")


# ==================================================
# PROCESS IMAGE + FIELD DATA
# ==================================================
FORCED_RECOVERABLE = ["flattened", "dry", "shallow flooding"]

def process_crop_image(file_path, numeric_data=None, categorical_data=None):
    """
    Returns:
        dict with keys:
        - damage_type: detected from image (flattened, dry, etc.)
        - calamity_type: user input (Typhon, Flood, etc.)
        - recoverable
        - confidence
        - advice
        - recommended_crops
    """

    # --- IMAGE ---
    img = load_img(file_path, target_size=(224, 224))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # --- DEFAULT INPUTS ---
    if numeric_data is None:
        numeric_data = {c: 0 for c in numeric_cols}
    if categorical_data is None:
        categorical_data = {c: "unknown" for c in cat_cols}

    # --- NUMERIC ---
    numeric_values = np.array([[numeric_data.get(c, 0) for c in numeric_cols]])
    scaled_numeric = scaler.transform(numeric_values)

    # --- CATEGORICAL ---
    cat_values = np.array([[categorical_data.get(c, "unknown") for c in cat_cols]])
    encoded_cat = encoder.transform(cat_values)

    # --- HYBRID INPUT ---
    hybrid_input = np.concatenate([scaled_numeric, encoded_cat], axis=1)

    # --- PREDICTION ---
    pred = model.predict([img_array, hybrid_input])
    confidence = float(pred[0][0])
    recoverable = confidence >= 0.5

    # --- DAMAGE TYPE ---
    # Use categorical_data["class"] or a ML-based detection for actual damage type
    damage_type = categorical_data.get("class", "Unknown")  # flattened, dry, etc.
    calamity_type = categorical_data.get("calamity_type", "Unknown")  # user input

    result = {
        "damage_type": damage_type,
        "calamity_type": calamity_type,
        "recoverable": recoverable,
        "confidence": confidence
    }

    # --- ADVICE ---
    if recoverable:
        result["advice"] = [
            "Remove debris",
            "Straighten and support partially damaged crops",
            "Apply nitrogen-rich fertilizer",
            "Replant missing patches",
            "Monitor crop condition for 7–14 days"
        ]
        result["recommended_crops"] = ["Rice", "Corn", "Vegetables"]
    else:
        result["advice"] = [
            "Recovery difficult",
            "Consider soil restoration",
            "Prepare field for replanting"
        ]
        result["recommended_crops"] = []

    return result


# ==================================================
# SIMPLE CROP RECOMMENDER (RULE-BASED)
# ==================================================
def predict_best_crop(soil_type, season):
    """
    Returns a recommended crop based on soil type + season.
    No ML, simple rules.
    """
    soil_type = (soil_type or "unknown").lower()
    season = (season or "unknown").lower()

    if soil_type == "clay" and season == "wet":
        return "Rice"
    if soil_type == "sandy" and season == "dry":
        return "Corn"
    if soil_type == "loam":
        return "Vegetables"
    if season == "wet":
        return "Rice"
    if season == "dry":
        return "Corn"
    return "Rice"  # default


# ==================================================
# TEST RUN
# ==================================================
if __name__ == "__main__":
    image_file = os.path.join(BASE_DIR, "static/uploads/damage1.jpg")
    numeric_data = {"land_area_ha": 1.5, "severity": 2, "avg_temp_C": 28, "annual_rainfall_mm": 1200}
    categorical_data = {"soil_type": "clay", "season": "wet", "calamity_type": "flattened", "class": "Recoverable"}

    result = process_crop_image(image_file, numeric_data, categorical_data)
    print("Damage Prediction Result:", result)

    crop = predict_best_crop("clay", "wet")
    print("Recommended Crop:", crop)