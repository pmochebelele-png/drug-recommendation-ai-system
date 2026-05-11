import pandas as pd

# Load dataset
file_path = "data/raw/drugsComTest_raw - drugsComTest_raw.csv"
df = pd.read_csv(file_path)

# Clean column names just in case
df.columns = df.columns.str.strip()

print("Columns in dataset:")
print(df.columns.tolist())

# Check all unique condition values
print("\nUnique condition values (sample):")
print(sorted(df["condition"].dropna().unique())[:50])

# Target classes for the assignment
target_classes = [
    "Depression",
    "High Blood Pressure",
    "Diabetes, Type 2"
]

# Keep only rows with the required classes
filtered_df = df[df["condition"].isin(target_classes)].copy()

# Show result
print("\nOriginal dataset shape:", df.shape)
print("Filtered dataset shape:", filtered_df.shape)

print("\nRemaining classes:")
print(filtered_df["condition"].value_counts())

# Save filtered dataset
output_path = "data/testing/filtered_conditions.csv"
filtered_df.to_csv(output_path, index=False)

print(f"\nFiltered dataset saved to: {output_path}")