import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/virtualizing/with_most_reviewed.csv")

# -----------------------------
# Convert date to datetime
# -----------------------------
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# Extract year-month
df["year_month"] = df["date"].dt.to_period("M")

# -----------------------------
# Count reviews per month
# -----------------------------
monthly_reviews = df["year_month"].value_counts().sort_index()

# Plot
plt.figure(figsize=(12, 6))
monthly_reviews.plot(kind="line", marker="o")

plt.title("Monthly Review Trends")
plt.xlabel("Year-Month")
plt.ylabel("Number of Reviews")

plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("data/virtualizing/fig5_monthly_reviews.png")
plt.show()

print("Fig 5 created successfully.")