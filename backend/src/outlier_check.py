import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/virtualizing/with_most_reviewed.csv")

# -----------------------------
# Boxplot for rating
# -----------------------------
plt.figure(figsize=(6,4))
plt.boxplot(df["rating"])
plt.title("Boxplot of Ratings")
plt.ylabel("Rating")
plt.savefig("data/virtualizing/outlier_rating.png")
plt.show()

# -----------------------------
# Boxplot for usefulCount
# -----------------------------
plt.figure(figsize=(6,4))
plt.boxplot(df["usefulCount"])
plt.title("Boxplot of Useful Count")
plt.ylabel("Useful Count")
plt.savefig("data/virtualizing/outlier_usefulcount.png")
plt.show()