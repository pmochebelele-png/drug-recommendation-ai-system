import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/virtualizing/with_most_reviewed.csv")

# -----------------------------
# Top 10 Most Reviewed Drugs
# -----------------------------
# Count number of reviews per drug
top_drugs = df["drugName"].value_counts().head(10)

# Plot
plt.figure(figsize=(10, 6))
top_drugs.plot(kind="bar")

plt.title("Top 10 Most Reviewed Drugs")
plt.xlabel("Drug Name")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=45, ha="right")

plt.tight_layout()
plt.savefig("data/virtualizing/fig2_top_10_drugs.png")
plt.show()

print("Fig 2 created successfully.")