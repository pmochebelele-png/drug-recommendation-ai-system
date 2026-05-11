import pandas as pd

# Load filtered dataset
file_path = "data/testing/filtered_conditions.csv"
df = pd.read_csv(file_path)

print("Dataset shape:", df.shape)

# 🔹 1. Total missing values per column
print("\nMissing values per column:")
missing = df.isnull().sum()
print(missing)

# 🔹 2. Percentage of missing values
print("\nPercentage of missing values:")
missing_percent = (missing / len(df)) * 100
print(missing_percent)

# 🔹 3. Show rows with missing values (sample)
print("\nSample rows with missing values:")
print(df[df.isnull().any(axis=1)].head())

# 🔹 4. Total rows with any missing value
total_missing_rows = df.isnull().any(axis=1).sum()
print("\nTotal rows with missing values:", total_missing_rows)