import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/testing/cleaned_reviews.csv")

# Ensure no null values (safety)
df["drugName"] = df["drugName"].fillna("")
df["condition"] = df["condition"].fillna("")
df["review"] = df["review"].fillna("")

# Create tags column by concatenating text
df["tags"] = (
    df["drugName"].astype(str) + " " +
    df["condition"].astype(str) + " " +
    df["review"].astype(str)
)

# Optional: convert tags to lowercase (extra consistency)
df["tags"] = df["tags"].str.lower()

# Show sample
print(df[["drugName", "condition", "tags"]].head())

# Save dataset with tags
df.to_csv("data/testing/with_tags.csv", index=False)

print("\nTags column created and saved successfully.")