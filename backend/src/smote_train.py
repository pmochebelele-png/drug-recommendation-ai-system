import pandas as pd
import joblib
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE

# Load cleaned training dataset
df = pd.read_csv("data/training/lowercased.csv")

# Safety checks
df["tags"] = df["tags"].fillna("").astype(str)
df["condition"] = df["condition"].fillna("").astype(str)

# Features and target
X_text = df["tags"]
y = df["condition"]

# Encode target labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

print("Original class distribution:")
print(pd.Series(y).value_counts())

print("\nEncoded label mapping:")
for label, code in zip(encoder.classes_, encoder.transform(encoder.classes_)):
    print(f"{label} -> {code}")

# Vectorize text
vectorizer = CountVectorizer(max_features=500, stop_words="english")
X_vectorized = vectorizer.fit_transform(X_text)

# Apply SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_vectorized, y_encoded)

print("\nResampled class distribution:")
decoded_resampled = encoder.inverse_transform(y_resampled)
print(pd.Series(decoded_resampled).value_counts())

# Convert resampled features to DataFrame
X_resampled_df = pd.DataFrame(
    X_resampled.toarray(),
    columns=vectorizer.get_feature_names_out()
)

# Save target as encoded numeric labels
y_resampled_df = pd.DataFrame({
    "condition": y_resampled
})

# Optional combined dataset
smote_output = pd.concat([X_resampled_df, y_resampled_df], axis=1)

# Save outputs
X_resampled_df.to_csv("data/training/X_train_smote.csv", index=False)
y_resampled_df.to_csv("data/training/y_train_smote.csv", index=False)
smote_output.to_csv("data/training/train_smote_output.csv", index=False)

# Save fitted objects for test-time use
joblib.dump(vectorizer, "model/vectorizer.pkl")
joblib.dump(encoder, "model/label_encoder.pkl")

print("\nSMOTE completed successfully.")
print("Saved files:")
print("- data/training/X_train_smote.csv")
print("- data/training/y_train_smote.csv")
print("- data/training/train_smote_output.csv")
print("- models/vectorizer.pkl")
print("- models/label_encoder.pkl")