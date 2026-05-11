import pandas as pd

# Load dataset
df = pd.read_csv("data/testing/lowercased.csv")

# -----------------------------
# Convert columns to numeric
# -----------------------------
df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
df["usefulCount"] = pd.to_numeric(df["usefulCount"], errors="coerce")

# Check data types
print("\nData types after conversion:")
print(df.dtypes)

# -----------------------------
# Create "most_reviewed" column
# -----------------------------
# Simple logic: use usefulCount as indicator
df["most_reviewed"] = df["usefulCount"]

# Sort to see top reviewed drugs
top_reviews = df.sort_values(by="most_reviewed", ascending=False)

print("\nTop 10 most reviewed entries:")
print(top_reviews[["drugName", "condition", "most_reviewed"]].head(10))

# Save updated dataset
df.to_csv("data/testing/with_most_reviewed.csv", index=False)

print("\nNumeric conversion and 'most_reviewed' column created.")