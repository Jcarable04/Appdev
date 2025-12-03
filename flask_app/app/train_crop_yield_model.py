# train_crop_yield_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder
import joblib
import os

# ---------------------------
# File paths
# ---------------------------
project_folder = os.path.dirname(os.path.abspath(__file__))
data_file = os.path.join(project_folder, "crop_dataset", "feature_engineered_crop_data.csv")
model_file = os.path.join(project_folder, "crop_dataset", "crop_yield_model.pkl")

# ---------------------------
# Load dataset
# ---------------------------
df = pd.read_csv(data_file)
print("Columns in dataset:", df.columns.tolist())

# ---------------------------
# Clean and prepare features
# ---------------------------
# Drop duplicate columns (_x, _y) after merging
df = df.loc[:, ~df.columns.str.endswith(('_x', '_y'))]

# Identify target, categorical, and numeric columns
target_col = 'hg/ha_yield'
categorical_cols = [col for col in ['Area', 'Item_x', 'Item_y'] if col in df.columns]
numeric_cols = [col for col in df.columns if col not in categorical_cols + [target_col]]

# Encode categorical features
encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
encoded_cat = pd.DataFrame(
    encoder.fit_transform(df[categorical_cols]),
    columns=encoder.get_feature_names_out(categorical_cols),
    index=df.index
)

# Combine numeric and encoded categorical features
X = pd.concat([df[numeric_cols], encoded_cat], axis=1)
y = df[target_col]

# ---------------------------
# Train/test split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------------------------
# Train model
# ---------------------------
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Predict on test set
y_pred = model.predict(X_test)

# ---------------------------
# Evaluation
# ---------------------------
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Feature importances
importances = pd.Series(model.feature_importances_, index=X.columns)
print("Top 10 Feature Importances:\n", importances.sort_values(ascending=False).head(10))

# ---------------------------
# Save model
# ---------------------------
joblib.dump((model, encoder, numeric_cols, categorical_cols), model_file)
print(f"Model saved as {model_file}")

# ---------------------------
# Helper function for Flask
# ---------------------------
def predict_best_crop(area, item_x, item_y, numeric_values=None):
    """
    Predict crop yield for given features.
    
    Parameters:
        area (str): Area name
        item_x (str): Crop/Item type X
        item_y (str): Crop/Item type Y
        numeric_values (dict, optional): numeric features, e.g., {'Year': 2025, 'pesticides_tonnes': 10}
        
    Returns:
        float: predicted yield (hg/ha)
    """
    # Prepare input DataFrame
    data = {col: [val] for col, val in zip(categorical_cols, [area, item_x, item_y])}

    # Add numeric values if provided
    if numeric_values:
        for key, val in numeric_values.items():
            if key in numeric_cols:
                data[key] = [val]
            else:
                # Optional: add missing numeric columns as 0
                data[key] = [val]

    # Fill missing numeric columns with 0
    for col in numeric_cols:
        if col not in data:
            data[col] = [0]

    df_input = pd.DataFrame(data)

    # Encode categorical
    encoded_cat_input = pd.DataFrame(
        encoder.transform(df_input[categorical_cols]),
        columns=encoder.get_feature_names_out(categorical_cols),
        index=df_input.index
    )

    # Combine numeric and encoded categorical
    X_input = pd.concat([df_input[numeric_cols], encoded_cat_input], axis=1)

    # Predict
    pred_yield = model.predict(X_input)[0]
    return pred_yield