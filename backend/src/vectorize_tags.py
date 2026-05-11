import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

# -----------------------------
# Load test dataset
# -----------------------------
df = pd.read_csv("data/testing/with_most_reviewed.csv")

# Safety: ensure text
df["tags"] = df["tags"].fillna("").astype(str)

# -----------------------------
# Load trained vectorizer
# -----------------------------
vectorizer = joblib.load("model/vectorizer.pkl")

# Transform ONLY (no fit!)
X_test = vectorizer.transform(df["tags"])

# Convert to DataFrame
X_test_df = pd.DataFrame(
    X_test.toarray(),
    columns=vectorizer.get_feature_names_out()
)

# -----------------------------
# Encode target labels
# -----------------------------
# IMPORTANT: use SAME encoder from training

encoder = joblib.load("model/label_encoder.pkl")

y_test = encoder.transform(df["condition"])

y_test_df = pd.DataFrame(y_test, columns=["condition"])

# -----------------------------
# Save outputs
# -----------------------------
X_test_df.to_csv("data/testing/X_test_vectorized.csv", index=False)
y_test_df.to_csv("data/testing/y_test.csv", index=False)

# -----------------------------
# Display info
# -----------------------------
print("X_test shape:", X_test_df.shape)
print("y_test shape:", y_test_df.shape)

print("\nFirst 5 rows of X_test:")
print(X_test_df.head())

print("\nFirst 5 rows of y_test:")
print(y_test_df.head())

print("\nTest data successfully vectorized and saved.")