import os
import re
import json
import joblib
import nltk
import pandas as pd

from scipy.sparse import hstack, csr_matrix
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ---------------------------------------------------
# STEP 0: DOWNLOAD NLTK RESOURCES
# ---------------------------------------------------
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("wordnet")
nltk.download("omw-1.4")

lemmatizer = WordNetLemmatizer()

# ---------------------------------------------------
# STEP 1: PATHS
# ---------------------------------------------------
TEST_DATA_PATH = r"C:\Projects\drugRecoSystem\data\testing\filtered_conditions.csv"
MODEL_DIR = r"C:\Projects\drugRecoSystem\models"
OUTPUT_DIR = r"C:\Projects\drugRecoSystem\virtualizing"

os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "drug_random_forest.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")
METADATA_PATH = os.path.join(MODEL_DIR, "model_metadata.json")

# ---------------------------------------------------
# STEP 2: PREPROCESSING FUNCTION
# MUST MATCH TRAINING
# ---------------------------------------------------
def clean_and_lemmatize(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    lemmatized_tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return " ".join(lemmatized_tokens)

# ---------------------------------------------------
# STEP 3: LOAD SAVED MODEL FILES
# ---------------------------------------------------
rf_model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)
label_encoder = joblib.load(ENCODER_PATH)

if os.path.exists(METADATA_PATH):
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        model_metadata = json.load(f)
    print("Model metadata loaded successfully.")
else:
    model_metadata = {}
    print("Model metadata file not found. Continuing without it.")

print("Saved model files loaded successfully.")

# ---------------------------------------------------
# STEP 4: LOAD TEST DATASET
# ---------------------------------------------------
df_test = pd.read_csv(TEST_DATA_PATH)

print("\nFirst 5 rows of test dataset:")
print(df_test.head())

print("\nTest dataset info:")
print(df_test.info())

print("\nMissing values in test dataset:")
print(df_test.isnull().sum())

# ---------------------------------------------------
# STEP 5: KEEP NEEDED COLUMNS
# ---------------------------------------------------
required_cols = ["drugName", "review", "rating", "date", "usefulCount"]
missing_required = [col for col in required_cols if col not in df_test.columns]

if missing_required:
    raise ValueError(f"Missing required columns in test dataset: {missing_required}")

has_labels = "condition" in df_test.columns

if has_labels:
    df_test = df_test[["drugName", "review", "rating", "date", "usefulCount", "condition"]].copy()
    df_test.dropna(subset=["drugName", "review", "rating", "date", "usefulCount", "condition"], inplace=True)
else:
    df_test = df_test[["drugName", "review", "rating", "date", "usefulCount"]].copy()
    df_test.dropna(subset=["drugName", "review", "rating", "date", "usefulCount"], inplace=True)

# ---------------------------------------------------
# STEP 6: CLEAN DATA
# ---------------------------------------------------
df_test["drugName"] = df_test["drugName"].astype(str).str.strip()
df_test["review"] = df_test["review"].astype(str).str.strip()

df_test["rating"] = pd.to_numeric(df_test["rating"], errors="coerce")
df_test["usefulCount"] = pd.to_numeric(df_test["usefulCount"], errors="coerce")
df_test["date"] = pd.to_datetime(df_test["date"], errors="coerce")

if has_labels:
    df_test["condition"] = df_test["condition"].astype(str).str.strip()
    df_test.dropna(subset=["rating", "usefulCount", "date", "condition"], inplace=True)
else:
    df_test.dropna(subset=["rating", "usefulCount", "date"], inplace=True)

print("\nShape after cleaning test data:")
print(df_test.shape)

# ---------------------------------------------------
# STEP 7: CREATE DATE FEATURES
# ---------------------------------------------------
df_test["review_year"] = df_test["date"].dt.year
df_test["review_month"] = df_test["date"].dt.month
df_test["review_day"] = df_test["date"].dt.day

print("\nDate feature sample:")
print(df_test[["date", "review_year", "review_month", "review_day"]].head())

# ---------------------------------------------------
# STEP 8: CREATE TAG COLUMN
# ---------------------------------------------------
df_test["tag"] = df_test["drugName"] + " " + df_test["review"]

# ---------------------------------------------------
# STEP 9: APPLY SAME PREPROCESSING
# ---------------------------------------------------
df_test["tag"] = df_test["tag"].apply(clean_and_lemmatize)

print("\nSample processed test text:")
print(df_test["tag"].head())

# ---------------------------------------------------
# STEP 10: BUILD TEST FEATURE MATRIX
# ---------------------------------------------------
# text features
X_text_test = vectorizer.transform(df_test["tag"])

# numeric features
X_numeric_test = df_test[[
    "rating",
    "usefulCount",
    "review_year",
    "review_month",
    "review_day"
]].copy()

X_numeric_test_sparse = csr_matrix(X_numeric_test.values)

# combine text + numeric
X_test_combined = hstack([X_text_test, X_numeric_test_sparse])

print("\nShape of combined test feature matrix:")
print(X_test_combined.shape)

# convert to dense because model was trained on dense arrays after SMOTE
X_test_dense = X_test_combined.toarray()

# ---------------------------------------------------
# STEP 11: PREDICT
# ---------------------------------------------------
pred_encoded = rf_model.predict(X_test_dense)
pred_labels = label_encoder.inverse_transform(pred_encoded)

df_test["predicted_condition"] = pred_labels

# probabilities
if hasattr(rf_model, "predict_proba"):
    pred_probs = rf_model.predict_proba(X_test_dense)
    class_names = label_encoder.classes_

    for i, cls in enumerate(class_names):
        safe_cls = str(cls).replace(" ", "_").replace(",", "").replace("/", "_")
        df_test[f"prob_{safe_cls}"] = pred_probs[:, i]

# ---------------------------------------------------
# STEP 12: SAVE PREDICTIONS
# ---------------------------------------------------
predictions_path = os.path.join(OUTPUT_DIR, "test_predictions.csv")
df_test.to_csv(predictions_path, index=False)

print(f"\nPredictions saved to: {predictions_path}")

# ---------------------------------------------------
# STEP 13: EVALUATE IF TRUE LABELS EXIST
# ---------------------------------------------------
if has_labels:
    known_mask = df_test["condition"].isin(label_encoder.classes_)
    df_eval = df_test[known_mask].copy()

    if len(df_eval) == 0:
        print("\nNo matching known labels found in the testing dataset for evaluation.")
    else:
        y_true = label_encoder.transform(df_eval["condition"])
        y_pred = label_encoder.transform(df_eval["predicted_condition"])

        acc = accuracy_score(y_true, y_pred)
        cm = confusion_matrix(y_true, y_pred)
        report = classification_report(
            y_true,
            y_pred,
            target_names=label_encoder.classes_,
            zero_division=0
        )

        print("\n--- TEST SET RESULTS ---")
        print("Accuracy:", acc)
        print("\nConfusion Matrix:")
        print(cm)
        print("\nClassification Report:")
        print(report)

        metrics_path = os.path.join(OUTPUT_DIR, "test_metrics.txt")
        with open(metrics_path, "w", encoding="utf-8") as f:
            f.write("TEST SET RESULTS\n")
            f.write("=" * 60 + "\n\n")
            f.write("FEATURES USED:\n")
            f.write("- Text: drugName + review\n")
            f.write("- Numeric: rating + usefulCount + review_year + review_month + review_day\n")
            f.write("- Target: condition\n\n")
            f.write(f"Accuracy:\n{acc}\n\n")
            f.write(f"Confusion Matrix:\n{cm}\n\n")
            f.write("Classification Report:\n")
            f.write(report)

        print(f"\nMetrics saved to: {metrics_path}")
else:
    print("\nNo 'condition' column found in the testing dataset.")
    print("Predictions were generated, but no accuracy evaluation was done.")