import os
import re
import joblib
import nltk
import pandas as pd
import tkinter as tk
from tkinter import messagebox, scrolledtext

from scipy.sparse import hstack, csr_matrix
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# ---------------------------------------------------
# NLTK SETUP
# ---------------------------------------------------
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("wordnet")
nltk.download("omw-1.4")

lemmatizer = WordNetLemmatizer()

# ---------------------------------------------------
# PATHS
# ---------------------------------------------------
MODEL_DIR = r"C:\Projects\drugRecoSystem\models"
DATA_PATH = r"C:\Projects\drugRecoSystem\data\training\filtered_conditions.csv"

MODEL_PATH = os.path.join(MODEL_DIR, "drug_random_forest.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")

# ---------------------------------------------------
# LOAD MODEL FILES
# ---------------------------------------------------
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)
label_encoder = joblib.load(ENCODER_PATH)

# ---------------------------------------------------
# LOAD DATASET FOR RECOMMENDATIONS
# ---------------------------------------------------
df = pd.read_csv(DATA_PATH)

df = df[["drugName", "condition", "review", "rating", "usefulCount", "date"]].copy()
df.dropna(inplace=True)

df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
df["usefulCount"] = pd.to_numeric(df["usefulCount"], errors="coerce")
df.dropna(subset=["rating", "usefulCount"], inplace=True)

# ---------------------------------------------------
# TEXT CLEANING
# ---------------------------------------------------
def clean_and_lemmatize(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return " ".join(tokens)

# ---------------------------------------------------
# RECOMMENDATION FUNCTION
# ---------------------------------------------------
def recommend_drugs(condition, top_n=5):
    condition_data = df[df["condition"] == condition].copy()

    if condition_data.empty:
        return pd.DataFrame()

    drug_scores = (
        condition_data
        .groupby("drugName")
        .agg(
            avg_rating=("rating", "mean"),
            total_useful_count=("usefulCount", "sum"),
            review_count=("review", "count")
        )
        .reset_index()
    )

    drug_scores = drug_scores[drug_scores["review_count"] >= 3]

    if drug_scores.empty:
        return pd.DataFrame()

    max_useful = drug_scores["total_useful_count"].max()

    drug_scores["recommendation_score"] = (
        drug_scores["avg_rating"] * 0.7 +
        (drug_scores["total_useful_count"] / max_useful) * 3 * 0.3
    )

    drug_scores = drug_scores.sort_values(
        by=["recommendation_score", "avg_rating", "total_useful_count"],
        ascending=False
    )

    return drug_scores.head(top_n)

# ---------------------------------------------------
# PREDICTION FUNCTION
# ---------------------------------------------------
def predict_condition(symptoms, rating=5, useful_count=0):
    processed_text = clean_and_lemmatize(symptoms)

    X_text = vectorizer.transform([processed_text])

    today = pd.Timestamp.today()

    numeric_features = pd.DataFrame([{
        "rating": rating,
        "usefulCount": useful_count,
        "review_year": today.year,
        "review_month": today.month,
        "review_day": today.day
    }])

    X_numeric_sparse = csr_matrix(numeric_features.values)
    X_combined = hstack([X_text, X_numeric_sparse])
    X_dense = X_combined.toarray()

    pred_encoded = model.predict(X_dense)
    predicted_condition = label_encoder.inverse_transform(pred_encoded)[0]
    probabilities = model.predict_proba(X_dense)[0]

    return predicted_condition, probabilities

# ---------------------------------------------------
# GUI ACTION
# ---------------------------------------------------
def run_prediction():
    symptoms = symptoms_box.get("1.0", tk.END).strip()

    if not symptoms:
        messagebox.showwarning("Missing Input", "Please enter symptoms or review text.")
        return

    try:
        rating = float(rating_entry.get())
    except ValueError:
        messagebox.showwarning("Invalid Rating", "Please enter a valid numeric rating.")
        return

    try:
        useful_count = float(useful_entry.get())
    except ValueError:
        messagebox.showwarning("Invalid UsefulCount", "Please enter a valid numeric useful count.")
        return

    predicted_condition, probabilities = predict_condition(symptoms, rating, useful_count)

    pred_index = probabilities.argmax()
    confidence = probabilities[pred_index]

    result_box.config(state="normal")
    result_box.delete("1.0", tk.END)

    result_box.insert(tk.END, "Prediction Analysis\n")
    result_box.insert(tk.END, "-" * 50 + "\n")
    result_box.insert(tk.END, f"Predicted Condition: {predicted_condition}\n")
    result_box.insert(tk.END, f"Confidence: {confidence:.2%}\n\n")

    result_box.insert(tk.END, "Condition Probabilities:\n")
    for cls, prob in zip(label_encoder.classes_, probabilities):
        result_box.insert(tk.END, f"- {cls}: {prob:.2%}\n")

    HIGH_CONF = 0.7
    MED_CONF = 0.4

    if confidence >= HIGH_CONF:
        result_box.insert(tk.END, "\nHigh confidence prediction.\n")
        recommendations = recommend_drugs(predicted_condition)

        if recommendations.empty:
            result_box.insert(tk.END, "\nNo drug recommendations found.\n")
        else:
            result_box.insert(tk.END, "\nRecommended Drugs:\n")
            for _, row in recommendations.iterrows():
                result_box.insert(
                    tk.END,
                    f"- {row['drugName']} | "
                    f"Rating: {row['avg_rating']:.2f}/10 | "
                    f"Useful: {int(row['total_useful_count'])} | "
                    f"Reviews: {int(row['review_count'])}\n"
                )

    elif confidence >= MED_CONF:
        result_box.insert(tk.END, "\nModerate confidence prediction.\n")
        result_box.insert(tk.END, "Results may not be fully reliable.\n")
        result_box.insert(tk.END, "\nTry giving more detailed symptoms.\n")
    else:
        result_box.insert(tk.END, "\nLow confidence prediction.\n")
        result_box.insert(tk.END, "Unable to determine condition reliably.\n")

    result_box.insert(
        tk.END,
        "\n\nNote: This system is for academic/project use only and is not medical advice."
    )

    result_box.config(state="disabled")

def clear_fields():
    symptoms_box.delete("1.0", tk.END)
    rating_entry.delete(0, tk.END)
    rating_entry.insert(0, "5")
    useful_entry.delete(0, tk.END)
    useful_entry.insert(0, "0")

    result_box.config(state="normal")
    result_box.delete("1.0", tk.END)
    result_box.config(state="disabled")

# ---------------------------------------------------
# GUI WINDOW
# ---------------------------------------------------
root = tk.Tk()
root.title("Drug Recommendation System")
root.geometry("850x700")

title = tk.Label(
    root,
    text="Drug Recommendation System",
    font=("Arial", 20, "bold")
)
title.pack(pady=10)

subtitle = tk.Label(
    root,
    text="Enter symptoms or patient review to predict condition and recommend drugs",
    font=("Arial", 11)
)
subtitle.pack(pady=5)

input_frame = tk.Frame(root)
input_frame.pack(pady=10, padx=20, fill="x")

tk.Label(input_frame, text="Symptoms / Review:", font=("Arial", 11, "bold")).pack(anchor="w")

symptoms_box = scrolledtext.ScrolledText(input_frame, height=8, font=("Arial", 11))
symptoms_box.pack(fill="x", pady=5)

small_frame = tk.Frame(input_frame)
small_frame.pack(fill="x", pady=5)

tk.Label(small_frame, text="Rating (0-10):", font=("Arial", 10)).grid(row=0, column=0, padx=5, sticky="w")
rating_entry = tk.Entry(small_frame, width=15)
rating_entry.grid(row=0, column=1, padx=5)
rating_entry.insert(0, "5")

tk.Label(small_frame, text="Useful Count:", font=("Arial", 10)).grid(row=0, column=2, padx=5, sticky="w")
useful_entry = tk.Entry(small_frame, width=15)
useful_entry.grid(row=0, column=3, padx=5)
useful_entry.insert(0, "0")

button_frame = tk.Frame(root)
button_frame.pack(pady=10)

predict_btn = tk.Button(
    button_frame,
    text="Predict & Recommend",
    font=("Arial", 11, "bold"),
    width=20,
    command=run_prediction
)
predict_btn.grid(row=0, column=0, padx=10)

clear_btn = tk.Button(
    button_frame,
    text="Clear",
    font=("Arial", 11),
    width=12,
    command=clear_fields
)
clear_btn.grid(row=0, column=1, padx=10)

tk.Label(root, text="Results:", font=("Arial", 12, "bold")).pack(anchor="w", padx=20)

result_box = scrolledtext.ScrolledText(root, height=18, font=("Consolas", 10))
result_box.pack(padx=20, pady=5, fill="both", expand=True)
result_box.config(state="disabled")

root.mainloop()