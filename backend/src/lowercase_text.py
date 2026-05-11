import pandas as pd

# Load dataset
df = pd.read_csv("data/testing/lemmatized_tags.csv")

# Convert relevant text columns to lowercase
text_columns = ["drugName", "condition", "review", "tags"]

for col in text_columns:
    df[col] = df[col].astype(str).str.lower()

# Show sample
print(df[text_columns].head())

# Save updated dataset
df.to_csv("data/testing/lowercased.csv", index=False)

print("\nAll text columns converted to lowercase and saved.")