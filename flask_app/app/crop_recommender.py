import os
import sys
import numpy as np
import joblib
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array

# -----------------------------
# 1. PATHS
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "damage_recovery_hybrid_model.h5")
ENCODER_PATH = os.path.join(BASE_DIR, "damage_encoders.pkl")

# -----------------------------
# 2. LOAD MODEL & ENCODERS
# -----------------------------
if not os.path.exists(MODEL_PATH):
    print("❌ Model not found:", MODEL_PATH)
    sys.exit()

if not os.path.exists(ENCODER_PATH):
    print("❌ Encoders not found:", ENCODER_PATH)
    sys.exit()

model = load_model(MODEL_PATH)
encoder, scaler, numeric_cols, cat_cols = joblib.load(ENCODER_PATH)

print("Model and encoders loaded ✔\n")

# -----------------------------
# 3. USER INPUT
# -----------------------------
image_file = input("Enter image file path: ").strip()

# Check if image exists
if not os.path.exists(image_file):
    print("❌ Image not found:", image_file)
    sys.exit()

# Collect numeric inputs
field_info = {}
for col in numeric_cols:
    while True:
        try:
            val = float(input(f"Enter {col}: "))
            field_info[col] = val
            break
        except ValueError:
            print("Please enter a valid number.")

# Collect categorical inputs
for col in cat_cols:
    val = input(f"Enter {col}: ").strip()
    field_info[col] = val

# -----------------------------
# 4. PREPROCESS INPUT
# -----------------------------
# Image
img = load_img(image_file, target_size=(224,224))
img_array = img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)  # batch dimension

# Numeric data
numeric_values = np.array([field_info[c] for c in numeric_cols]).reshape(1, -1)
scaled_numeric = scaler.transform(numeric_values)

# Categorical data
cat_values = np.array([[field_info[c] for c in cat_cols]])
encoded_cat = encoder.transform(cat_values)

# Combine numeric + categorical as used in training
numeric_input = np.concatenate([scaled_numeric, encoded_cat], axis=1)

# -----------------------------
# 5. PREDICT
# -----------------------------
pred = model.predict([img_array, numeric_input])
pred_class = "Recoverable" if pred[0][0] >= 0.5 else "Not Recoverable"
confidence = pred[0][0]

print(f"\nPredicted Recovery Status: {pred_class} (Confidence: {confidence:.2f})")

# -----------------------------
# 6. CROP RECOMMENDER FUNCTION
# -----------------------------
def get_recommendations(damage_type, severity=0):
    damage_type = damage_type.lower()
    severity = float(severity)

    recoverable_actions = {
        "flattened": [
            "Remove debris",
            "Straighten and support partially damaged crops",
            "Apply nitrogen-rich fertilizer",
            "Replant missing patches"
        ],
        "shallow_flooding": [
            "Drain excess water from the field",
            "Check soil nitrogen & apply urea if needed",
            "Remove mud deposits around crop base",
            "Monitor for fungal infections"
        ]
    }

    not_recoverable = {
        "dry": {
            "crops": ["Sorghum", "Cassava", "Sweet Potato", "Cowpea", "Rice", "Corn"],
            "preparation": [
                "Deep tilling and soil moisture restoration",
                "Install drip or furrow irrigation",
                "Mulching to retain soil moisture"
            ]
        },
        "prolonged_flooding": {
            "crops": ["Flood-tolerant Rice varieties", "Duckweed", "Water Spinach"],
            "preparation": [
                "Drain standing water",
                "Apply lime to balance pH",
                "Restore soil nutrients (NPK)"
            ]
        },
        "mudslide": {
            "crops": ["Banana", "Cassava", "Root vegetables", "Pineapple"],
            "preparation": [
                "Remove and clear mud deposits",
                "Reconstruct terrace/land contour",
                "Mix organic matter to improve soil structure"
            ]
        }
    }

    if damage_type in recoverable_actions:
        actions = recoverable_actions[damage_type].copy()
        if severity > 75:
            actions.append("Consider additional crop support or replant more areas")
        return {
            "type": "recoverable",
            "damage_type": damage_type,
            "severity": severity,
            "actions": actions,
            "recommended_crops": []
        }

    elif damage_type in not_recoverable:
        recommendations = not_recoverable[damage_type].copy()
        if severity > 80:
            recommendations["crops"].append("Fast-growing cover crops to restore soil")
        elif severity < 50:
            recommendations["preparation"].append("Minimal soil intervention needed")
        return {
            "type": "not_recoverable",
            "damage_type": damage_type,
            "severity": severity,
            "recommended_crops": recommendations["crops"],
            "land_preparation": recommendations["preparation"]
        }

    else:
        return {
            "type": "unknown",
            "damage_type": damage_type,
            "severity": severity,
            "recommended_crops": [],
            "land_preparation": [],
            "message": "Damage type not recognized"
        }

# -----------------------------
# 7. RUN RECOMMENDATION
# -----------------------------
# Use predicted class to choose damage type
damage_type_input = input("Enter damage type (e.g., flattened, dry, mudslide): ").strip()
severity_input = input("Enter damage severity (0-100): ").strip()

recommendation = get_recommendations(damage_type_input, severity_input)

print("\n=== RECOMMENDATION ===")
print("Damage Type:", recommendation["damage_type"])
print("Recovery Status:", recommendation["type"])
if recommendation["recommended_crops"]:
    print("Recommended Crops:", ", ".join(recommendation["recommended_crops"]))
if recommendation.get("land_preparation"):
    print("Land Preparation Steps:", ", ".join(recommendation["land_preparation"]))
if recommendation.get("actions"):
    print("Immediate Actions:", ", ".join(recommendation["actions"]))