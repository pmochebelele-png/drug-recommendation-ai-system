import os
import re
import json
import joblib
import nltk
import pandas as pd
import numpy as np

from scipy.sparse import hstack, csr_matrix
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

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
DATA_PATH = r"C:\Projects\drugRecoSystem\data\training\filtered_conditions.csv"
MODEL_DIR = r"C:\Projects\drugRecoSystem\models"

os.makedirs(MODEL_DIR, exist_ok=True)

# ---------------------------------------------------
# STEP 2: TEXT CLEANING + LEMMATIZATION FUNCTION
# ---------------------------------------------------
def clean_and_lemmatize(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    lemmatized_tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return " ".join(lemmatized_tokens)

# ---------------------------------------------------
# STEP 3: LOAD DATASET
# ---------------------------------------------------
df = pd.read_csv(DATA_PATH)

print("First 5 rows:")
print(df.head())

print("\nDataset info:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

# ---------------------------------------------------
# STEP 4: KEEP ONLY NEEDED COLUMNS
# ---------------------------------------------------
needed_cols = ["drugName", "condition", "review", "rating", "date", "usefulCount"]
df = df[needed_cols].copy()

# ---------------------------------------------------
# STEP 5: CLEAN DATA
# ---------------------------------------------------
df.dropna(subset=["drugName", "condition", "review", "rating", "date", "usefulCount"], inplace=True)

df["drugName"] = df["drugName"].astype(str).str.strip()
df["condition"] = df["condition"].astype(str).str.strip()
df["review"] = df["review"].astype(str).str.strip()

df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
df["usefulCount"] = pd.to_numeric(df["usefulCount"], errors="coerce")

# Convert date properly
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# Drop rows that became invalid after conversion
df.dropna(subset=["rating", "usefulCount", "date"], inplace=True)

print("\nShape after dropping missing/invalid values:")
print(df.shape)

# ---------------------------------------------------
# STEP 6: CREATE DATE FEATURES
# ---------------------------------------------------
df["review_year"] = df["date"].dt.year
df["review_month"] = df["date"].dt.month
df["review_day"] = df["date"].dt.day

print("\nDate feature sample:")
print(df[["date", "review_year", "review_month", "review_day"]].head())

# ---------------------------------------------------
# STEP 7: CREATE TAG COLUMN
# ---------------------------------------------------
df["tag"] = df["drugName"] + " " + df["review"]

# ---------------------------------------------------
# STEP 8: APPLY CLEANING + LEMMATIZATION
# ---------------------------------------------------
df["tag"] = df["tag"].apply(clean_and_lemmatize)

print("\nSample processed text:")
print(df["tag"].head())

# ---------------------------------------------------
# STEP 9: DEFINE X AND y
# ---------------------------------------------------
X_text = df["tag"]

X_numeric = df[[
    "rating",
    "usefulCount",
    "review_year",
    "review_month",
    "review_day"
]].copy()

y = df["condition"]

print("\nClass distribution before encoding:")
print(y.value_counts())

print("\nNumeric feature sample:")
print(X_numeric.head())

# ---------------------------------------------------
# STEP 10: ENCODE TARGET LABELS
# ---------------------------------------------------
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print("\nEncoded class labels:")
for label, code in zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)):
    print(f"{label} -> {code}")

# ---------------------------------------------------
# STEP 11: CONVERT TEXT TO NUMERIC FEATURES
# ---------------------------------------------------
vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
X_text_vectorized = vectorizer.fit_transform(X_text)

print("\nShape of vectorized text features:")
print(X_text_vectorized.shape)

# ---------------------------------------------------
# STEP 12: COMBINE TEXT + NUMERIC FEATURES
# ---------------------------------------------------
X_numeric_sparse = csr_matrix(X_numeric.values)
X_combined = hstack([X_text_vectorized, X_numeric_sparse])

print("\nShape of combined feature matrix:")
print(X_combined.shape)

# ---------------------------------------------------
# STEP 13: SPLIT DATA FIRST
# ---------------------------------------------------
X_train, X_val, y_train, y_val = train_test_split(
    X_combined,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

print("\nTraining set shape:", X_train.shape)
print("Validation set shape:", X_val.shape)

# ---------------------------------------------------
# STEP 14: APPLY SMOTE ONLY ON TRAINING DATA
# ---------------------------------------------------
X_train_dense = X_train.toarray()
X_val_dense = X_val.toarray()

smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train_dense, y_train)

print("\nTraining set shape after SMOTE:", X_train_smote.shape)

print("\nClass distribution after SMOTE:")
print(pd.Series(y_train_smote).value_counts())

# ---------------------------------------------------
# STEP 15: TRAIN DECISION TREE
# ---------------------------------------------------
dt_model = DecisionTreeClassifier(
    min_samples_leaf=5,
    random_state=42
)

dt_model.fit(X_train_smote, y_train_smote)
dt_preds = dt_model.predict(X_val_dense)

dt_accuracy = accuracy_score(y_val, dt_preds)
dt_conf_matrix = confusion_matrix(y_val, dt_preds)
dt_class_report = classification_report(
    y_val,
    dt_preds,
    target_names=label_encoder.classes_,
    zero_division=0
)

print("\n--- Decision Tree Results ---")
print("Accuracy:", dt_accuracy)
print("Confusion Matrix:")
print(dt_conf_matrix)
print("Classification Report:")
print(dt_class_report)

# ---------------------------------------------------
# STEP 16: TRAIN RANDOM FOREST
# ---------------------------------------------------
rf_model = RandomForestClassifier(
    n_estimators=100,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_smote, y_train_smote)
rf_preds = rf_model.predict(X_val_dense)

rf_accuracy = accuracy_score(y_val, rf_preds)
rf_conf_matrix = confusion_matrix(y_val, rf_preds)
rf_class_report = classification_report(
    y_val,
    rf_preds,
    target_names=label_encoder.classes_,
    zero_division=0
)

print("\n--- Random Forest Results ---")
print("Accuracy:", rf_accuracy)
print("Confusion Matrix:")
print(rf_conf_matrix)
print("Classification Report:")
print(rf_class_report)

# ---------------------------------------------------
# STEP 17: FEATURE IMPORTANCE
# ---------------------------------------------------
text_feature_names = list(vectorizer.get_feature_names_out())
numeric_feature_names = ["rating", "usefulCount", "review_year", "review_month", "review_day"]
all_feature_names = text_feature_names + numeric_feature_names

importances = rf_model.feature_importances_

importance_df = pd.DataFrame({
    "feature": all_feature_names,
    "importance": importances
}).sort_values(by="importance", ascending=False)

print("\nTop 20 important features:")
print(importance_df.head(20))

# ---------------------------------------------------
# STEP 18: SAVE MODEL FILES
# ---------------------------------------------------
joblib.dump(rf_model, os.path.join(MODEL_DIR, "drug_random_forest.pkl"))
joblib.dump(vectorizer, os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
joblib.dump(label_encoder, os.path.join(MODEL_DIR, "label_encoder.pkl"))

print("\nSaved:")
print("- drug_random_forest.pkl")
print("- tfidf_vectorizer.pkl")
print("- label_encoder.pkl")

# ---------------------------------------------------
# STEP 19: SAVE FEATURE IMPORTANCE
# ---------------------------------------------------
importance_df.to_csv(
    os.path.join(MODEL_DIR, "feature_importance.csv"),
    index=False
)

print("- feature_importance.csv")

# ---------------------------------------------------
# STEP 20: SAVE LABEL MAPPING
# ---------------------------------------------------
label_mapping = {
    int(code): label
    for code, label in enumerate(label_encoder.classes_)
}

with open(os.path.join(MODEL_DIR, "label_mapping.json"), "w", encoding="utf-8") as f:
    json.dump(label_mapping, f, indent=4)

print("- label_mapping.json")

# ---------------------------------------------------
# STEP 21: SAVE MODEL METADATA
# ---------------------------------------------------
model_metadata = {
    "text_columns": ["drugName", "review"],
    "numeric_columns": ["rating", "usefulCount", "review_year", "review_month", "review_day"],
    "original_date_column": "date",
    "target_column": "condition",
    "tfidf_max_features": 5000,
    "classes": list(label_encoder.classes_)
}

with open(os.path.join(MODEL_DIR, "model_metadata.json"), "w", encoding="utf-8") as f:
    json.dump(model_metadata, f, indent=4)

print("- model_metadata.json")

# ---------------------------------------------------
# STEP 22: SAVE METRICS
# ---------------------------------------------------
with open(os.path.join(MODEL_DIR, "model_metrics.txt"), "w", encoding="utf-8") as f:
    f.write("DRUG RECOMMENDATION SYSTEM MODEL RESULTS\n")
    f.write("=" * 60 + "\n\n")

    f.write("FEATURES USED:\n")
    f.write("- Text: drugName + review\n")
    f.write("- Numeric: rating + usefulCount + review_year + review_month + review_day\n")
    f.write("- Target: condition\n\n")

    f.write("Decision Tree Accuracy:\n")
    f.write(f"{dt_accuracy}\n\n")

    f.write("Decision Tree Confusion Matrix:\n")
    f.write(f"{dt_conf_matrix}\n\n")

    f.write("Decision Tree Classification Report:\n")
    f.write(dt_class_report + "\n\n")

    f.write("Random Forest Accuracy:\n")
    f.write(f"{rf_accuracy}\n\n")

    f.write("Random Forest Confusion Matrix:\n")
    f.write(f"{rf_conf_matrix}\n\n")

    f.write("Random Forest Classification Report:\n")
    f.write(rf_class_report + "\n")

print("- model_metrics.txt")

print("\n✅ Training complete and all files saved successfully.")