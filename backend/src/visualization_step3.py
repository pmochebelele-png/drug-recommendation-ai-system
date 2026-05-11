import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/virtualizing/with_most_reviewed.csv")

# -----------------------------
# Convert date to datetime
# -----------------------------
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# Extract year
df["year"] = df["date"].dt.year

# -----------------------------
# Count reviews per year
# -----------------------------
reviews_per_year = df["year"].value_counts().sort_index()

# Plot
plt.figure(figsize=(10, 5))
reviews_per_year.plot(kind="line", marker="o")

plt.title("Number of Reviews per Year")
plt.xlabel("Year")
plt.ylabel("Number of Reviews")

plt.tight_layout()
plt.savefig("data/virtualizing/fig4_reviews_per_year.png")
plt.show()

print("Fig 4 created successfully.")