import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Load vectorized features
X = pd.read_csv("data/vectorized_tags.csv")

# Load original dataset to get labels
df = pd.read_csv("data/lemmatized_tags.csv")

# Extract target column
y = df["condition"]

# Initialize encoder
encoder = LabelEncoder()

# Fit and transform labels
y_encoded = encoder.fit_transform(y)

# Show mapping
print("Label Mapping:")
for label, value in zip(encoder.classes_, encoder.transform(encoder.classes_)):
    print(f"{label} -> {value}")

# Convert to DataFrame
y_df = pd.DataFrame(y_encoded, columns=["condition_encoded"])

# Save encoded labels
y_df.to_csv("data/encoded_labels.csv", index=False)

print("\nEncoding completed and saved.")