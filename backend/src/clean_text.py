import pandas as pd
import re

# Load dataset
df = pd.read_csv("data/testing/filtered_conditions.csv")

# Function to clean text
def clean_review(text):
    text = str(text).lower()  # convert to lowercase
    
    # remove special characters & punctuation
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    
    # remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

# Show before cleaning
print("Before cleaning:")
print(df["review"].iloc[0])

# Apply cleaning directly to the same column
df["review"] = df["review"].apply(clean_review)

# Show after cleaning
print("\nAfter cleaning:")
print(df["review"].iloc[0])

# Save cleaned dataset
df.to_csv("data/testing/cleaned_reviews.csv", index=False)

print("\nText cleaning completed and saved.")