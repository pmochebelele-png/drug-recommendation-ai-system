import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/virtualizing/with_most_reviewed.csv")

# -----------------------------
# Top 20 Conditions
# -----------------------------
top_conditions = df["condition"].value_counts().head(20)

# Plot
plt.figure(figsize=(10, 6))
top_conditions.plot(kind="bar")

plt.title("Top Conditions by Number of Records")
plt.xlabel("Condition")
plt.ylabel("Number of Records")
plt.xticks(rotation=45, ha="right")

plt.tight_layout()
plt.savefig("data/virtualizing/fig3_top_conditions.png")
plt.show()

print("Fig 3 created successfully.")