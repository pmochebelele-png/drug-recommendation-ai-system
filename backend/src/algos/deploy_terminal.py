import os
import re
import joblib
import nltk
import pandas as pd

from scipy.sparse import hstack, csr_matrix
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# ---------------------------------------------------
# NLTK SETUP
# ---------------------------------------------------
nltk.download("punkt")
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
# LOAD DATASET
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

    drug_scores["recommendation_score"] = (
        drug_scores["avg_rating"] * 0.7 +
        (drug_scores["total_useful_count"] / drug_scores["total_useful_count"].max()) * 3 * 0.3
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
    tag = symptoms
    processed_text = clean_and_lemmatize(tag)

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
# TERMINAL APP WITH CONFIDENCE HANDLING
# ---------------------------------------------------
print("\nDrug Recommendation Terminal System")
print("=" * 50)
print("Type your symptoms or experience.")
print("Type 'exit' to quit.")
print("=" * 50)

# 🔥 Adjustable thresholds (you can tune these later)
HIGH_CONF = 0.7
MED_CONF = 0.4

while True:
    symptoms = input("\nEnter symptoms/review: ").strip()

    if symptoms.lower() == "exit":
        print("Goodbye.")
        break

    if not symptoms:
        print("Please enter some symptoms or review text.")
        continue

    predicted_condition, probabilities = predict_condition(symptoms)

    # 🔑 Get confidence
    pred_index = probabilities.argmax()
    confidence = probabilities[pred_index]

    print("\n--- Prediction Analysis ---")
    print(f"Top Prediction: {predicted_condition}")
    print(f"Confidence: {confidence:.2%}")

    # ---------------------------------------------------
    # HIGH CONFIDENCE
    # ---------------------------------------------------
    if confidence >= HIGH_CONF:
        print("\n✅ High confidence prediction.")

        recommendations = recommend_drugs(predicted_condition)

        if recommendations.empty:
            print("\nNo drug recommendations found.")
        else:
            print("\nRecommended Drugs:")
            for _, row in recommendations.iterrows():
                print(
                    f"- {row['drugName']} | "
                    f"Rating: {row['avg_rating']:.2f}/10 | "
                    f"Useful: {int(row['total_useful_count'])} | "
                    f"Reviews: {int(row['review_count'])}"
                )

    # ---------------------------------------------------
    # MEDIUM CONFIDENCE
    # ---------------------------------------------------
    elif confidence >= MED_CONF:
        print("\n⚠️ Moderate confidence prediction.")
        print("Results may not be fully reliable.")

        # Show top 3 possible conditions
        sorted_indices = probabilities.argsort()[::-1][:3]

        print("\nTop Possible Conditions:")
        for idx in sorted_indices:
            cond = label_encoder.classes_[idx]
            prob = probabilities[idx]
            print(f"- {cond}: {prob:.2%}")

        print("\n💡 Try describing symptoms in more detail for better accuracy.")

    # ---------------------------------------------------
    # LOW CONFIDENCE
    # ---------------------------------------------------
    else:
        print("\n❌ Low confidence prediction.")
        print("Unable to determine condition reliably.")
        print("👉 Please provide clearer or more detailed symptoms.")
