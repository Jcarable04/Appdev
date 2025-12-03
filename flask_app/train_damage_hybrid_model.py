import tensorflow as tf
from tensorflow.keras import layers, models, Input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import os
import sys

print("\n===== DAMAGE HYBRID TRAINING START =====\n")

# --------------------------------------------------
# 1. FIXED PATH HANDLING
# --------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGE_DIR = os.path.join(BASE_DIR, "app", "static", "damage_images")

print("Looking for images here:")
print(IMAGE_DIR)

if not os.path.exists(IMAGE_DIR):
    print("\n❌ ERROR: damage_images folder NOT FOUND!")
    print("Expected path:", IMAGE_DIR)
    sys.exit()

# --------------------------------------------------
# 2. LOAD CSV
# --------------------------------------------------
CSV_PATH = os.path.join(BASE_DIR, "app", "damage_dataset.csv")

if not os.path.exists(CSV_PATH):
    print("\n❌ ERROR: damage_dataset.csv NOT FOUND!")
    print("Expected path:", CSV_PATH)
    sys.exit()

print("\nLoading CSV:", CSV_PATH)
df = pd.read_csv(CSV_PATH)

# --------------------------------------------------
# 3. VERIFY IMAGES IN CSV EXIST
# --------------------------------------------------
missing_images = []

for path in df["image_path"]:
    img_path = os.path.join(IMAGE_DIR, path)
    if not os.path.exists(img_path):
        missing_images.append(img_path)

if missing_images:
    print("\n❌ ERROR: Missing image files detected!")
    for m in missing_images[:10]:
        print(" -", m)
    print("Total missing images:", len(missing_images))
    sys.exit()
else:
    print("All CSV image paths verified. ✔")

# --------------------------------------------------
# 4. PREPARE NUMERIC & CATEGORICAL DATA
# --------------------------------------------------
numeric_cols = ['land_area_ha', 'severity', 'avg_temp_C', 'annual_rainfall_mm']
numeric_data = df[numeric_cols]

cat_cols = ['soil_type','season','calamity_type','class']
cat_data = df[cat_cols]

target = df["class"].map({"Recoverable": 1, "Not Recoverable": 0}).values

encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
encoded_cat = encoder.fit_transform(cat_data)

scaler = StandardScaler()
scaled_numeric = scaler.fit_transform(numeric_data)

numeric_features = np.concatenate([scaled_numeric, encoded_cat], axis=1)

joblib.dump((encoder, scaler, numeric_cols, cat_cols), os.path.join(BASE_DIR, "damage_encoders.pkl"))
print("\nEncoders saved ✔")

# --------------------------------------------------
# 5. TRAIN/TEST SPLIT
# --------------------------------------------------
df["image_path_full"] = df["image_path"].apply(lambda x: os.path.join(IMAGE_DIR, x))

X_train_img, X_test_img, X_train_num, X_test_num, y_train, y_test = train_test_split(
    df["image_path_full"], numeric_features, target, test_size=0.2, random_state=42
)

# --------------------------------------------------
# 6. IMAGE GENERATOR
# --------------------------------------------------
batch_size = 8
image_size = (224,224)

def img_generator(image_paths, numeric_data, targets, batch_size=8):
    image_paths = list(image_paths)
    numeric_data = np.array(numeric_data)
    targets = np.array(targets)

    num_samples = len(image_paths)
    while True:
        for offset in range(0, num_samples, batch_size):
            batch_imgs, batch_numeric, batch_targets = [], [], []

            end = min(offset + batch_size, num_samples)
            for i in range(offset, end):
                img = tf.keras.utils.load_img(image_paths[i], target_size=(224,224))
                img_array = tf.keras.utils.img_to_array(img) / 255.0

                batch_imgs.append(img_array)
                batch_numeric.append(numeric_data[i])
                batch_targets.append(targets[i])

            batch_imgs = tf.convert_to_tensor(np.array(batch_imgs), dtype=tf.float32)
            batch_numeric = tf.convert_to_tensor(np.array(batch_numeric), dtype=tf.float32)
            batch_targets = tf.convert_to_tensor(np.array(batch_targets), dtype=tf.float32)

            yield ((batch_imgs, batch_numeric), batch_targets)

# --------------------------------------------------
# 7. MODEL ARCHITECTURE
# --------------------------------------------------
image_input = Input(shape=(224, 224, 3))
x = layers.Conv2D(32, 3, activation="relu")(image_input)
x = layers.MaxPooling2D()(x)
x = layers.Conv2D(64, 3, activation="relu")(x)
x = layers.MaxPooling2D()(x)
x = layers.Flatten()(x)
cnn_out = layers.Dense(128, activation="relu")(x)

num_input = Input(shape=(numeric_features.shape[1],))
y = layers.Dense(64, activation="relu")(num_input)
num_out = layers.Dense(32, activation="relu")(y)

merged = layers.concatenate([cnn_out, num_out])
z = layers.Dense(64, activation="relu")(merged)
z = layers.Dense(32, activation="relu")(z)
output = layers.Dense(1, activation="sigmoid")(z)

model = models.Model(inputs=[image_input, num_input], outputs=output)
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

model.summary()

# --------------------------------------------------
# 8. TRAIN MODEL
# --------------------------------------------------
train_steps = max(1, len(X_train_img) // batch_size)
test_steps   = max(1, len(X_test_img) // batch_size)

print("\nTraining model...")
history = model.fit(
    img_generator(X_train_img, X_train_num, y_train, batch_size=batch_size),
    validation_data=img_generator(X_test_img, X_test_num, y_test, batch_size=batch_size),
    steps_per_epoch=train_steps,
    validation_steps=test_steps,
    epochs=10
)

# --------------------------------------------------
# 9. SAVE MODEL
# --------------------------------------------------
MODEL_PATH = os.path.join(BASE_DIR, "damage_recovery_hybrid_model.h5")
model.save(MODEL_PATH)

print("\nMODEL SAVED TO:", MODEL_PATH)

# --------------------------------------------------
# 10. EVALUATION — PRECISION, RECALL, F1, CONFUSION MATRIX
# --------------------------------------------------
from sklearn.metrics import classification_report

print("\nGenerating classification report...")

# Make predictions
test_gen = img_generator(X_test_img, X_test_num, y_test, batch_size=1)

y_pred_prob = model.predict(
    test_gen,
    steps=len(X_test_img)
)

# Convert probabilities → binary output
y_pred = (y_pred_prob > 0.5).astype(int)

# Convert to numpy arrays
y_true = np.array(y_test).reshape(-1)

print("\n===== CLASSIFICATION REPORT =====\n")
report = classification_report(
    y_true,
    y_pred,
    target_names=["Not Recoverable", "Recoverable"]
)

print(report)

# Save the report to a text file (optional)
REPORT_PATH = os.path.join(BASE_DIR, "damage_classification_report.txt")
with open(REPORT_PATH, "w") as f:
    f.write(report)

print("\nClassification report saved to:", REPORT_PATH)



# 11. CONFUSION MATRIX + ROC CURVE + METRICS TABLE
# --------------------------------------------------
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_score, recall_score, f1_score

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6,5))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix (Recoverable vs Not Recoverable)")
plt.colorbar()

classes = ["Not Recoverable", "Recoverable"]
tick_marks = range(len(classes))
plt.xticks(tick_marks, classes, rotation=45)
plt.yticks(tick_marks, classes)

# Label each cell with numbers
for i in range(len(cm)):
    for j in range(len(cm[i])):
        plt.text(j, i, cm[i][j], ha="center", va="center", color="black")

plt.tight_layout()
plt.ylabel("Actual")
plt.xlabel("Predicted")

CM_PATH = os.path.join(BASE_DIR, "confusion_matrix.png")
plt.savefig(CM_PATH, dpi=300)
plt.close()


# --------------------------------------------------
# ROC CURVE
# --------------------------------------------------
fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1], [0,1], linestyle="--")

plt.title("ROC Curve (Recoverable vs Not Recoverable)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")

ROC_PATH = os.path.join(BASE_DIR, "roc_curve.png")
plt.savefig(ROC_PATH, dpi=300)
plt.close()


# --------------------------------------------------
# PRECISION, RECALL, F1 TABLE
# --------------------------------------------------
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

metrics_table = f"""
================ PERFORMANCE METRICS ================

Precision: {precision:.4f}   ({precision*100:.1f}% of predicted recoverable are correct)
Recall:    {recall:.4f}   ({recall*100:.1f}% of actual recoverable are detected)
F1-Score:  {f1:.4f}   (Balance of precision and recall)

=====================================================
"""

print(metrics_table)

METRICS_PATH = os.path.join(BASE_DIR, "metrics_report.txt")
with open(METRICS_PATH, "w") as f:
    f.write(metrics_table)

print("\nSaved:")
print("-", CM_PATH)
print("-", ROC_PATH)
print("-", METRICS_PATH)