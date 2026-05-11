import os
import csv
from datetime import datetime
import re
import joblib
import nltk
import pandas as pd
import numpy as np
import torch
import uuid

from flask import Flask, request, jsonify
from flask_cors import CORS
from scipy.sparse import hstack, csr_matrix
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

# ---------------------------------------------------
# NLTK SETUP
# ---------------------------------------------------
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("wordnet")
nltk.download("omw-1.4")

# ---------------------------------------------------
# FLASK SETUP
# ---------------------------------------------------
app = Flask(__name__)
CORS(app)

lemmatizer = WordNetLemmatizer()

# ---------------------------------------------------
# PATHS
# ---------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FEEDBACK_FILE = os.path.join(BASE_DIR, "data", "feedback.csv")
FEEDBACK_PATH = os.path.join(BASE_DIR, "data", "feedback.csv")

MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_PATH = os.path.join(BASE_DIR, "data", "training", "filtered_conditions.csv")

MODEL_PATH = os.path.join(MODEL_DIR, "drug_random_forest.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")
DISTILBERT_PATH = os.path.join(MODEL_DIR, "distilbert_model")

# ---------------------------------------------------
# LOAD TRADITIONAL ML MODELS
# ---------------------------------------------------
print("Loading Random Forest model...")
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)
label_encoder = joblib.load(ENCODER_PATH)
print("Random Forest loaded successfully!")

# ---------------------------------------------------
# LOAD DISTILBERT MODEL FOR VALIDATION
# ---------------------------------------------------
print("Loading DistilBERT model for validation...")
try:
    bert_tokenizer = DistilBertTokenizerFast.from_pretrained(DISTILBERT_PATH)
    bert_model = DistilBertForSequenceClassification.from_pretrained(DISTILBERT_PATH)
    bert_model.eval()
    print("DistilBERT loaded for validation!")
except:
    print("DistilBERT not found. Continuing without BERT validation...")
    bert_model = None

# ---------------------------------------------------
# LOAD DATASET FOR RECOMMENDATIONS
# ---------------------------------------------------
print("Loading drug recommendation dataset...")
df = pd.read_csv(DATA_PATH)

df = df[["drugName", "condition", "review", "rating", "usefulCount", "date"]].copy()
df.dropna(inplace=True)

df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
df["usefulCount"] = pd.to_numeric(df["usefulCount"], errors="coerce")
df.dropna(subset=["rating", "usefulCount"], inplace=True)

SUPPORTED_CONDITIONS = sorted(df["condition"].dropna().unique().tolist())

# ---------------------------------------------------
# NEGATION WORDS
# ---------------------------------------------------
NEGATION_WORDS = {
    "not", "no", "never", "don't", "doesn't", "isn't", 
    "wasn't", "without", "nor", "neither", "none", 
    "nobody", "nothing", "barely", "hardly", 
    "rarely", "seldom", "lack", "absence", "deny", "refuse",
    "won't", "wouldn't", "couldn't", "shouldn't", "haven't", "hadn't", "normal"
}

# ---------------------------------------------------
# CONDITION KEYWORDS
# ---------------------------------------------------
CONDITION_KEYWORDS = {
    "Depression": {
        "sad", "sadness", "depressed", "depression", "hopeless", "anxiety",
        "anxious", "panic", "sleep", "insomnia", "fatigue", "tired",
        "mood", "crying", "stress", "stressed", "suicidal", "interest",
        "lost", "worthless", "empty", "guilt", "irritable", "restless"
    },
    "Diabetes, Type 2": {
        "sugar", "glucose", "thirst", "hungry", "hunger", "urination",
        "pee", "peeing", "blurred", "vision", "weight", "fatigue",
        "diabetes", "numbness", "tingling", "frequent", "urinate",
        "insulin", "metformin", "a1c", "blood sugar"
    },
    "High Blood Pressure": {
        "pressure", "hypertension", "dizzy", "dizziness", "headache",
        "headaches", "chest", "palpitations", "heartbeat", "bp",
        "nosebleed", "blurred", "vision", "pain", "shortness",
        "breath", "sweating", "nausea", "confusion"
    }
}

# Medical patterns for validation
MEDICAL_PATTERNS = {
    "pain", "ache", "tired", "fatigue", "sad", "depressed", "anxious",
    "thirst", "hunger", "dizzy", "headache", "pressure", "sugar",
    "glucose", "urination", "sleep", "insomnia", "nausea", "vomiting",
    "fever", "cough", "chest", "heart", "breathing", "vision"
}

# ---------------------------------------------------
# GREETING AND GOODBYE RESPONSES
# ---------------------------------------------------
GREETING_RESPONSES = [
    "Hi! I'm your AI Drug Recommendation Assistant. How can I help you today?",
    "Hello! I'm here to help you find medications based on your symptoms. What seems to be the problem?",
    "Welcome! Please describe your symptoms and I'll recommend suitable medications."
]

GOODBYE_RESPONSES = [
    "Take care! Consult a doctor for proper medical advice.",
    "Goodbye! Stay healthy and remember to consult a healthcare professional.",
    "Feel better soon! Don't forget to seek professional medical advice."
]

FOLLOW_UP_QUESTIONS = {
    "duration": [
        "How long have you been experiencing these symptoms?",
        "When did these symptoms first appear?",
        "How long has this been going on?"
    ],
    "severity": [
        "On a scale of 1-10, how severe are your symptoms?",
        "How much do these symptoms affect your daily life?",
        "Would you describe your symptoms as mild, moderate, or severe?"
    ],
    "additional": [
        "Are you experiencing any other symptoms I should know about?",
        "Do you have any additional symptoms?",
        "Is there anything else you'd like to add about your condition?"
    ],
    "medications": [
        "Are you currently taking any medications?",
        "Have you tried any medications for this before?",
        "Are you allergic to any medications?"
    ]
}

# ---------------------------------------------------
# SESSION MANAGER
# ---------------------------------------------------
sessions = {}

class ConversationState:
    """Manages the state of a conversation session"""
    
    def __init__(self, session_id):
        self.session_id = session_id
        self.stage = "greeting"  # greeting, collecting_symptoms, asking_duration, 
                                  # asking_severity, asking_additional, predicting, 
                                  # recommending, showing_similar, collecting_feedback, completed
        self.symptoms = []
        self.duration = None
        self.severity = None
        self.current_medications = []
        self.allergies = []
        self.predicted_condition = None
        self.confidence = None
        self.recommendations = []
        self.current_drug = None
        self.conversation_history = []
        self.symptom_timeline = {}
        
    def add_to_history(self, role, message):
        """Add message to conversation history"""
        self.conversation_history.append({
            "role": role,
            "message": message,
            "timestamp": datetime.now().isoformat()
        })
    
    def get_symptoms_text(self):
        """Get all symptoms as combined text"""
        return " ".join(self.symptoms)
    
    def to_dict(self):
        """Convert state to dictionary"""
        return {
            "session_id": self.session_id,
            "stage": self.stage,
            "symptoms": self.symptoms,
            "duration": self.duration,
            "severity": self.severity,
            "predicted_condition": self.predicted_condition,
            "confidence": self.confidence,
            "has_recommendations": len(self.recommendations) > 0
        }

# ---------------------------------------------------
# INTENT DETECTION
# ---------------------------------------------------
def detect_intent(message):
    """
    Detects user intent from message
    
    Returns: intent (str), extracted_info (dict)
    """
    message_lower = message.lower().strip()
    
    # Greeting detection
    greeting_words = {"hi", "hello", "hey", "greetings", "good morning", "good afternoon", "good evening"}
    if any(word in message_lower for word in greeting_words) and len(message_lower.split()) < 5:
        return "greeting", {}
    
    # Goodbye detection
    goodbye_words = {"bye", "goodbye", "exit", "quit", "see you", "thanks", "thank you"}
    if any(word in message_lower for word in goodbye_words):
        return "goodbye", {}
    
    # Symptom description detection (contains medical terms)
    medical_terms_found = 0
    for pattern in MEDICAL_PATTERNS:
        if pattern in message_lower:
            medical_terms_found += 1
    
    if medical_terms_found >= 1:
        # Extract symptoms
        symptoms = extract_symptoms_from_text(message)
        return "provide_symptoms", {"symptoms": symptoms, "full_text": message}
    
    # Duration detection
    duration_patterns = [
        r'(\d+)\s*(day|days|week|weeks|month|months|year|years)',
        r'(few|several|couple of)\s*(days|weeks|months)',
        r'(since|for)\s*(yesterday|last week|last month)'
    ]
    
    for pattern in duration_patterns:
        if re.search(pattern, message_lower):
            return "answer_duration", {"duration": message}
    
    # Severity detection
    severity_words = {"mild", "moderate", "severe", "intense", "unbearable", "slight"}
    severity_numbers = re.findall(r'\b([1-9]|10)\b', message_lower)
    
    if any(word in message_lower for word in severity_words) or severity_numbers:
        return "answer_severity", {"severity": message}
    
    # Medical history detection
    medical_history_words = {"taking", "medication", "prescription", "allergic", "allergy"}
    if any(word in message_lower for word in medical_history_words):
        return "provide_medical_history", {"history": message}
    
    # Feedback detection
    feedback_words = {"good", "bad", "helpful", "not helpful", "useful", "not useful"}
    if any(word in message_lower for word in feedback_words):
        return "provide_feedback", {"feedback": message}
    
    # Help request
    help_words = {"help", "what can you do", "how to use", "instructions"}
    if any(word in message_lower for word in help_words):
        return "help", {}
    
    # Default
    return "unknown", {}

def extract_symptoms_from_text(text):
    """
    Extracts potential symptoms from user text
    """
    text_lower = text.lower()
    symptoms = []
    
    # Split into sentences
    sentences = re.split(r'[.!?]+', text_lower)
    
    for sentence in sentences:
        words = word_tokenize(sentence)
        
        # Check for negated symptoms first
        for i, word in enumerate(words):
            if word in NEGATION_WORDS and i + 1 < len(words):
                # This is a negated symptom, skip it
                continue
            
            # Check for medical patterns
            if word in MEDICAL_PATTERNS and word not in symptoms:
                symptoms.append(word)
            
            # Check in condition keywords
            for keywords in CONDITION_KEYWORDS.values():
                if word in keywords and word not in symptoms:
                    symptoms.append(word)
    
    return symptoms

# ---------------------------------------------------
# TEXT CLEANING FUNCTIONS
# ---------------------------------------------------
def clean_and_lemmatize(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    return " ".join(tokens)

def tokenize_text(text):
    cleaned_text = clean_and_lemmatize(text)
    return [token for token in cleaned_text.split() if token]

def remove_negated_symptoms(text):
    """Removes symptoms that are negated in the text."""
    tokens = word_tokenize(text.lower())
    cleaned_tokens = []
    skip_next = False
    
    for i, token in enumerate(tokens):
        if skip_next:
            skip_next = False
            continue
        
        if token in NEGATION_WORDS and i + 1 < len(tokens):
            next_word = tokens[i + 1]
            
            is_symptom = False
            for keywords in CONDITION_KEYWORDS.values():
                if next_word in keywords:
                    is_symptom = True
                    break
            
            if is_symptom:
                skip_next = True
                continue
        
        cleaned_tokens.append(token)
    
    return " ".join(cleaned_tokens)

def extract_negated_symptoms(text):
    """Extract which symptoms are being negated."""
    tokens = word_tokenize(text.lower())
    negated = []
    
    for i, token in enumerate(tokens):
        if token in NEGATION_WORDS and i + 1 < len(tokens):
            next_word = tokens[i + 1]
            for keywords in CONDITION_KEYWORDS.values():
                if next_word in keywords:
                    negated.append(next_word)
                    break
    
    return list(set(negated))

# ---------------------------------------------------
# VALIDATION FUNCTIONS
# ---------------------------------------------------
def is_meaningful_symptom_input(text):
    """Validates if input contains actual medical symptoms."""
    text = text.lower().strip()
    
    if len(text.split()) < 2:
        return False, "Please describe your symptoms in more detail."
    
    medical_matches = 0
    words = set(text.split())
    
    for word in words:
        if word in MEDICAL_PATTERNS:
            medical_matches += 1
        for keywords in CONDITION_KEYWORDS.values():
            if word in keywords:
                medical_matches += 1
    
    if medical_matches == 0:
        return False, "Please describe actual medical symptoms like 'headache', 'fatigue', or 'high blood pressure'."
    
    return True, "Valid symptom input"

def bert_validate_medical_text(text):
    """BERT is used ONLY to validate if text is medically meaningful."""
    if bert_model is None:
        return True, "BERT not available, using rule-based validation", 0.5
    
    text = text.strip()
    
    if len(text.split()) < 2:
        return False, "Please provide more detailed symptom description", 0.0
    
    try:
        inputs = bert_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )
        
        with torch.no_grad():
            outputs = bert_model(**inputs)
        
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1)
        confidence, pred = torch.max(probs, dim=1)
        confidence = confidence.item()
        
        if confidence > 0.7:
            return True, "Valid medical context", confidence
        else:
            return False, "Input lacks clear medical context. Please describe specific symptoms.", confidence
            
    except Exception as e:
        print(f"BERT validation error: {e}")
        return True, "Validation skipped due to error", 0.5

# ---------------------------------------------------
# PREDICTION FUNCTION
# ---------------------------------------------------
def predict_condition_rf(symptoms, rating=5, useful_count=0):
    """Random Forest is the ONLY predictor."""
    cleaned_symptoms = remove_negated_symptoms(symptoms)
    processed_text = clean_and_lemmatize(cleaned_symptoms)
    
    X_text = vectorizer.transform([processed_text])
    
    today = pd.Timestamp.today()
    numeric_features = pd.DataFrame([{
        "rating": float(rating),
        "usefulCount": float(useful_count),
        "review_year": today.year,
        "review_month": today.month,
        "review_day": today.day
    }])
    
    X_numeric_sparse = csr_matrix(numeric_features.values)
    X_combined = hstack([X_text, X_numeric_sparse])
    
    pred_encoded = model.predict(X_combined)
    predicted_condition = label_encoder.inverse_transform(pred_encoded)[0]
    
    probabilities = model.predict_proba(X_combined)[0]
    confidence = max(probabilities)
    
    prob_dict = {
        str(cls): round(float(prob), 4)
        for cls, prob in zip(label_encoder.classes_, probabilities)
    }
    
    return predicted_condition, round(float(confidence), 4), prob_dict

# ---------------------------------------------------
# DRUG RECOMMENDATION FUNCTIONS
# ---------------------------------------------------
def compute_feedback_scores():
    if not os.path.exists(FEEDBACK_PATH):
        return {}
    
    feedback_df = pd.read_csv(FEEDBACK_PATH)
    if feedback_df.empty:
        return {}
    
    grouped = feedback_df.groupby("drugName").agg(
        avg_user_rating=("rating", "mean"),
        feedback_count=("rating", "count")
    ).reset_index()
    
    max_rating = 5.0
    grouped["normalized_rating"] = grouped["avg_user_rating"] / max_rating
    grouped["normalized_count"] = grouped["feedback_count"].apply(lambda x: min(x / 50, 1))
    grouped["feedback_score"] = grouped["normalized_rating"] * 0.7 + grouped["normalized_count"] * 0.3
    
    return {
        row["drugName"].lower(): row["feedback_score"]
        for _, row in grouped.iterrows()
    }

def build_similarity_model(data):
    print("Building drug similarity model...")
    
    drug_text = (
        data.groupby("drugName")["review"]
        .apply(lambda x: " ".join(x))
        .reset_index()
    )
    
    sim_vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
    tfidf_matrix = sim_vectorizer.fit_transform(drug_text["review"])
    similarity_matrix = cosine_similarity(tfidf_matrix)
    
    return drug_text, similarity_matrix

drug_text_df, similarity_matrix = build_similarity_model(df)

drug_index_map = {
    drug_text_df.iloc[i]["drugName"].lower(): i
    for i in range(len(drug_text_df))
}

def recommend_similar_drugs(drug_name, top_n=5):
    drug_name = drug_name.lower()
    idx = drug_index_map.get(drug_name)
    
    if idx is None:
        return []
    
    similarity_scores = list(enumerate(similarity_matrix[idx]))
    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )[1:top_n + 1]
    
    results = []
    for i, score in similarity_scores:
        results.append({
            "drugName": drug_text_df.iloc[i]["drugName"],
            "similarity": round(float(score), 4)
        })
    
    return results

def recommend_drugs(condition, top_n=5, min_reviews=3):
    condition_data = df[df["condition"] == condition].copy()
    
    if condition_data.empty:
        return []
    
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
    
    drug_scores = drug_scores[drug_scores["review_count"] >= min_reviews]
    
    if drug_scores.empty:
        return []
    
    max_useful = drug_scores["total_useful_count"].max()
    drug_scores["useful_norm"] = drug_scores["total_useful_count"] / max_useful if max_useful > 0 else 0
    drug_scores["rating_norm"] = drug_scores["avg_rating"] / 5.0
    drug_scores["recommendation_score"] = drug_scores["rating_norm"] * 0.6 + drug_scores["useful_norm"] * 0.4
    drug_scores["condition_score"] = drug_scores["recommendation_score"] + (drug_scores["review_count"] * 0.01)
    
    similarity_boost = []
    for _, row in drug_scores.iterrows():
        drug_name = row["drugName"].lower()
        sim_score = similarity_matrix[drug_index_map[drug_name]].mean() if drug_name in drug_index_map else 0
        similarity_boost.append(sim_score)
    drug_scores["similarity_score"] = similarity_boost
    
    feedback_scores = compute_feedback_scores()
    drug_scores["feedback_score"] = drug_scores["drugName"].str.lower().map(lambda x: feedback_scores.get(x, 0))
    
    drug_scores["final_score"] = (
        drug_scores["condition_score"] * 0.65 +
        drug_scores["similarity_score"] * 0.20 +
        drug_scores["feedback_score"] * 0.15
    )
    
    drug_scores = drug_scores.sort_values(
        by=["final_score", "avg_rating", "total_useful_count"],
        ascending=False
    )
    
    results = []
    for _, row in drug_scores.head(top_n).iterrows():
        results.append({
            "drugName": row["drugName"],
            "avgRating": round(float(row["avg_rating"]), 2),
            "usefulCount": int(row["total_useful_count"]),
            "reviewCount": int(row["review_count"])
        })
    
    return results

# ---------------------------------------------------
# RESPONSE GENERATOR
# ---------------------------------------------------
def generate_response(state, user_message, intent, intent_data):
    """
    Generates appropriate response based on conversation state and intent
    """
    
    # Handle different intents
    if intent == "greeting":
        import random
        state.stage = "collecting_symptoms"
        response = random.choice(GREETING_RESPONSES)
        state.add_to_history("assistant", response)
        return response, None
    
    elif intent == "goodbye":
        import random
        state.stage = "completed"
        response = random.choice(GOODBYE_RESPONSES)
        state.add_to_history("assistant", response)
        return response, None
    
    elif intent == "help":
        response = """I can help you with:
• Analyzing your symptoms to suggest possible conditions
• Recommending medications based on patient reviews
• Finding similar alternative medications
• Answering questions about drug effectiveness

To get started, please describe your symptoms. For example:
'My head hurts and I feel dizzy'
'I've been feeling sad and tired for two weeks'
'I have high blood pressure'"""
        state.add_to_history("assistant", response)
        return response, None
    
    elif intent == "provide_symptoms":
        new_symptoms = intent_data.get("symptoms", [])
        # Add only new symptoms
        for symptom in new_symptoms:
            if symptom not in state.symptoms:
                state.symptoms.append(symptom)
        
        state.add_to_history("user", user_message)
        
        # Check if we need more info
        if len(state.symptoms) < 2:
            response = "Thanks. Can you tell me more about your symptoms?"
            state.add_to_history("assistant", response)
            return response, None
        
        # Move to duration question
        import random
        state.stage = "asking_duration"
        response = random.choice(FOLLOW_UP_QUESTIONS["duration"])
        state.add_to_history("assistant", response)
        return response, None
    
    elif intent == "answer_duration":
        state.duration = intent_data.get("duration", user_message)
        state.stage = "asking_severity"
        
        import random
        response = random.choice(FOLLOW_UP_QUESTIONS["severity"])
        state.add_to_history("assistant", response)
        return response, None
    
    elif intent == "answer_severity":
        state.severity = intent_data.get("severity", user_message)
        state.stage = "predicting"
        
        # Now we have enough info to predict
        return perform_prediction(state)
    
    elif intent == "provide_medical_history":
        medical_text = intent_data.get("history", user_message)
        # Extract medication names if mentioned
        state.add_to_history("user", user_message)
        
        # Still proceed to prediction if we have symptoms
        if state.symptoms:
            return perform_prediction(state)
        else:
            response = "Please describe your symptoms first so I can help you better."
            state.add_to_history("assistant", response)
            return response, None
    
    else:
        # Unknown intent - try to understand
        if state.stage == "collecting_symptoms":
            # Treat as symptom input
            symptoms = extract_symptoms_from_text(user_message)
            if symptoms:
                for symptom in symptoms:
                    if symptom not in state.symptoms:
                        state.symptoms.append(symptom)
                response = f"I understand you're experiencing {', '.join(symptoms[:3])}. " + \
                          random.choice(FOLLOW_UP_QUESTIONS["duration"])
                state.stage = "asking_duration"
            else:
                response = "I'm not sure I understood. Could you please describe your symptoms? For example: 'I have a headache and feel tired'"
            state.add_to_history("assistant", response)
            return response, None
        
        elif state.stage == "asking_duration":
            state.duration = user_message
            state.stage = "asking_severity"
            response = random.choice(FOLLOW_UP_QUESTIONS["severity"])
            state.add_to_history("assistant", response)
            return response, None
        
        elif state.stage == "asking_severity":
            state.severity = user_message
            return perform_prediction(state)
        
        else:
            response = "I'm not sure how to respond. Would you like to describe your symptoms again?"
            state.add_to_history("assistant", response)
            return response, None

def perform_prediction(state):
    """Performs prediction and generates recommendation response"""
    
    symptoms_text = state.get_symptoms_text()
    
    if not symptoms_text:
        response = "I need more information about your symptoms to make a prediction. Could you please describe what you're experiencing?"
        state.stage = "collecting_symptoms"
        state.add_to_history("assistant", response)
        return response, None
    
    # Validate symptoms
    is_meaningful, msg = is_meaningful_symptom_input(symptoms_text)
    
    if not is_meaningful:
        response = f"I understand, but {msg.lower()} Could you provide more specific symptoms?"
        state.add_to_history("assistant", response)
        return response, None
    
    # Make prediction
    predicted_condition, confidence, probabilities = predict_condition_rf(symptoms_text)
    
    state.predicted_condition = predicted_condition
    state.confidence = confidence
    
    # Check confidence
    if confidence < 0.50:
        response = f"Based on your symptoms, I'm only {confidence*100:.1f}% confident about my prediction. " + \
                   "Could you provide more details about your symptoms to help me be more accurate?"
        state.stage = "collecting_symptoms"
        state.add_to_history("assistant", response)
        return response, None
    
    # Get recommendations
    recommendations = recommend_drugs(predicted_condition, top_n=3)
    state.recommendations = recommendations
    state.stage = "recommending"
    
    # Build response
    response = f"Based on your symptoms, the most likely condition is **{predicted_condition}** " + \
               f"with {confidence*100:.1f}% confidence.\n\n"
    
    if recommendations:
        response += "**Recommended medications:**\n"
        for i, drug in enumerate(recommendations, 1):
            response += f"{i}. **{drug['drugName']}** " + \
                       f"(Rating: {drug['avgRating']}/5.0, {drug['reviewCount']} reviews)\n"
        
        response += "\nWould you like to see similar medications or more details about any of these?"
        state.current_drug = recommendations[0]['drugName'] if recommendations else None
    else:
        response += f"I couldn't find specific medication recommendations for {predicted_condition}. " + \
                   "Please consult a doctor for proper treatment options."
        state.stage = "completed"
    
    state.add_to_history("assistant", response)
    return response, recommendations

def handle_follow_up(state, user_message):
    """Handles follow-up requests after recommendations"""
    
    message_lower = user_message.lower()
    
    if "similar" in message_lower or "alternative" in message_lower:
        if state.current_drug:
            similar = recommend_similar_drugs(state.current_drug, top_n=5)
            if similar:
                response = "**Similar medications you might consider:**\n"
                for i, drug in enumerate(similar[:5], 1):
                    response += f"{i}. **{drug['drugName']}** " + \
                               f"(Similarity: {drug['similarity']*100:.1f}%)\n"
                response += "\nWould you like more information about any of these?"
            else:
                response = "I couldn't find similar medications in our database."
        else:
            response = "Please select a medication first by asking about a specific drug."
        
        state.add_to_history("assistant", response)
        return response
    
    elif "details" in message_lower or "more" in message_lower or "info" in message_lower:
        if state.recommendations:
            response = "**Medication Details:**\n\n"
            for drug in state.recommendations[:3]:
                response += f"**{drug['drugName']}**\n"
                response += f"• Average Rating: {drug['avgRating']}/5.0\n"
                response += f"• Total Reviews: {drug['reviewCount']}\n"
                response += f"• Usefulness Score: {drug['usefulCount']} people found this helpful\n\n"
            response += "Would you like to see similar medications or provide feedback?"
        else:
            response = "No medications to show details for yet. Please make a prediction first."
        
        state.add_to_history("assistant", response)
        return response
    
    elif "feedback" in message_lower or "helpful" in message_lower:
        state.stage = "collecting_feedback"
        response = "Thank you for using our service! Was this recommendation helpful? (Yes/No)"
        state.add_to_history("assistant", response)
        return response
    
    elif any(word in message_lower for word in ["yes", "yeah", "sure", "ok", "helpful"]):
        if state.stage == "collecting_feedback":
            response = "Thank you for your feedback! It helps us improve our recommendations. " + \
                      "Is there anything else I can help you with?"
            state.stage = "completed"
        else:
            response = "Great! Would you like to see similar medications or more details?"
        
        state.add_to_history("assistant", response)
        return response
    
    elif any(word in message_lower for word in ["no", "not helpful", "not useful"]):
        if state.stage == "collecting_feedback":
            response = "I'm sorry to hear that. Could you tell me what would be more helpful?"
            state.stage = "completed"
        else:
            response = "I understand. Would you like to try describing your symptoms again?"
        
        state.add_to_history("assistant", response)
        return response
    
    else:
        response = "Would you like to see similar medications, more details about current recommendations, or provide feedback?"
        state.add_to_history("assistant", response)
        return response

# ---------------------------------------------------
# CHAT ENDPOINT
# ---------------------------------------------------
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Conversational Drug Recommendation System",
        "version": "2.0",
        "architecture": {
            "type": "Conversational AI Chatbot",
            "components": [
                "Conversation Manager",
                "Intent Detection",
                "State Tracker",
                "Symptom Extraction",
                "Follow-up Question Generator",
                "Random Forest Predictor",
                "Drug Recommendation Engine",
                "Response Generator"
            ]
        },
        "features": [
            "Multi-turn conversation",
            "Incremental symptom collection",
            "Follow-up questions",
            "Drug recommendations",
            "Similar medication finder",
            "Feedback collection"
        ],
        "endpoints": {
            "/chat": "Main conversational endpoint",
            "/reset": "Reset conversation session",
            "/status": "Get session status"
        }
    })

@app.route("/chat", methods=["POST"])
def chat():
    """Main conversational endpoint"""
    data = request.get_json()
    
    if not data:
        return jsonify({
            "status": "error",
            "message": "No input received"
        }), 400
    
    session_id = data.get("session_id")
    user_message = data.get("message", "").strip()
    
    # Create new session if needed
    if not session_id or session_id not in sessions:
        session_id = str(uuid.uuid4())
        sessions[session_id] = ConversationState(session_id)
        sessions[session_id].add_to_history("system", "Session created")
    
    state = sessions[session_id]
    
    # Add user message to history
    state.add_to_history("user", user_message)
    
    # Handle empty message
    if not user_message:
        response = "Please enter a message. You can describe your symptoms or ask for help."
        state.add_to_history("assistant", response)
        return jsonify({
            "reply": response,
            "stage": state.stage,
            "session_id": session_id,
            "suggestions": ["I have a headache", "I feel tired", "Help"]
        })
    
    # Check if we're in a follow-up stage
    if state.stage in ["recommending", "showing_similar", "collecting_feedback", "completed"]:
        # Detect if user wants to continue or start over
        if any(word in user_message.lower() for word in ["symptom", "new", "different", "other problem", "start over"]):
            # Reset but keep session
            state.stage = "collecting_symptoms"
            state.symptoms = []
            state.duration = None
            state.severity = None
            state.predicted_condition = None
            state.recommendations = []
            state.current_drug = None
            response = "Let's start over. Please describe your symptoms."
            state.add_to_history("assistant", response)
            return jsonify({
                "reply": response,
                "stage": state.stage,
                "session_id": session_id
            })
        else:
            # Handle follow-up
            response = handle_follow_up(state, user_message)
            return jsonify({
                "reply": response,
                "stage": state.stage,
                "session_id": session_id,
                "has_recommendations": len(state.recommendations) > 0
            })
    
    # Detect intent
    intent, intent_data = detect_intent(user_message)
    
    # Generate response
    response, recommendations = generate_response(state, user_message, intent, intent_data)
    
    # Build response JSON
    response_data = {
        "reply": response,
        "stage": state.stage,
        "session_id": session_id,
        "collected_info": {
            "symptoms": state.symptoms,
            "duration": state.duration,
            "severity": state.severity
        }
    }
    
    # Add recommendations if available
    if recommendations:
        response_data["recommendations"] = recommendations
        response_data["predicted_condition"] = state.predicted_condition
        response_data["confidence"] = state.confidence
    
    # Add suggestions for next steps
    if state.stage == "collecting_symptoms":
        response_data["suggestions"] = ["I have a headache", "I feel tired", "I'm dizzy"]
    elif state.stage == "asking_duration":
        response_data["suggestions"] = ["2 days", "1 week", "3 months"]
    elif state.stage == "asking_severity":
        response_data["suggestions"] = ["Mild", "Moderate", "Severe"]
    elif state.stage == "recommending":
        response_data["suggestions"] = ["Show similar medications", "More details", "Provide feedback"]
    
    return jsonify(response_data)

@app.route("/reset", methods=["POST"])
def reset_session():
    """Reset a conversation session"""
    data = request.get_json()
    session_id = data.get("session_id")
    
    if session_id and session_id in sessions:
        sessions[session_id] = ConversationState(session_id)
        return jsonify({
            "status": "success",
            "message": "Session reset successfully",
            "session_id": session_id
        })
    
    return jsonify({
        "status": "error",
        "message": "Session not found"
    }), 404

@app.route("/status", methods=["GET"])
def get_status():
    """Get status of a session"""
    session_id = request.args.get("session_id")
    
    if session_id and session_id in sessions:
        return jsonify({
            "status": "success",
            "session": sessions[session_id].to_dict()
        })
    
    return jsonify({
        "status": "error",
        "message": "Session not found"
    }), 404

# ---------------------------------------------------
# LEGACY ENDPOINTS (for backward compatibility)
# ---------------------------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    """Legacy prediction endpoint - kept for backward compatibility"""
    data = request.get_json()
    
    if data is None:
        return jsonify({
            "status": "error",
            "message": "No input received. Please describe your symptoms."
        }), 400
    
    symptoms = data.get("symptoms", "")
    
    # Validate
    is_meaningful, validation_msg = is_meaningful_symptom_input(symptoms)
    
    if not is_meaningful:
        return jsonify({
            "status": "error",
            "message": validation_msg
        }), 400
    
    # Predict
    predicted_condition, confidence, probabilities = predict_condition_rf(symptoms)
    
    # Recommend
    recommendations = recommend_drugs(predicted_condition, top_n=3)
    
    return jsonify({
        "status": "success",
        "predictedCondition": predicted_condition,
        "confidence": confidence,
        "recommendations": recommendations,
        "note": "This is a legacy endpoint. For conversational interface, please use /chat"
    })

@app.route("/drug-analysis", methods=["GET"])
def drug_analysis():
    drug_name = request.args.get("drugName", "").strip()
    condition = request.args.get("condition", "").strip()

    data = df.copy()

    if drug_name:
        data = data[data["drugName"].str.lower().str.contains(drug_name.lower(), na=False)]

    if condition:
        data = data[data["condition"].str.lower() == condition.lower()]

    if data.empty:
        return jsonify({
            "status": "not_found",
            "message": "No matching drug records found.",
            "results": []
        })

    grouped = (
        data.groupby(["drugName", "condition"])
        .agg(
            avgRating=("rating", "mean"),
            totalUsefulCount=("usefulCount", "sum"),
            reviewCount=("review", "count")
        )
        .reset_index()
    )

    grouped["avgRating"] = grouped["avgRating"].round(2)

    max_useful = grouped["totalUsefulCount"].max()
    grouped["normalizedUseful"] = grouped["totalUsefulCount"] / max_useful if max_useful > 0 else 0
    grouped["effectivenessScore"] = (grouped["avgRating"] * 0.7 + grouped["normalizedUseful"] * 10 * 0.3).round(2)

    def effectiveness(score):
        if score >= 8:
            return "High"
        elif score >= 5:
            return "Moderate"
        else:
            return "Low"

    grouped["effectiveness"] = grouped["effectivenessScore"].apply(effectiveness)
    grouped = grouped.sort_values(by=["effectivenessScore", "avgRating", "totalUsefulCount"], ascending=False)

    results = []
    for _, row in grouped.iterrows():
        review_rows = data[
            (data["drugName"] == row["drugName"]) &
            (data["condition"] == row["condition"])
        ].sort_values(by=["usefulCount", "rating"], ascending=False)

        sample_reviews = []
        for _, review_row in review_rows.head(3).iterrows():
            sample_reviews.append({
                "review": str(review_row["review"]),
                "rating": float(review_row["rating"]),
                "usefulCount": int(review_row["usefulCount"])
            })

        results.append({
            "drugName": row["drugName"],
            "condition": row["condition"],
            "avgRating": float(row["avgRating"]),
            "totalUsefulCount": int(row["totalUsefulCount"]),
            "reviewCount": int(row["reviewCount"]),
            "effectivenessScore": float(row["effectivenessScore"]),
            "effectiveness": row["effectiveness"],
            "reviews": sample_reviews
        })

    return jsonify({
        "status": "success",
        "results": results
    })

@app.route("/condition-analysis", methods=["GET"])
def condition_analysis():
    condition = request.args.get("condition", "").strip()

    if not condition:
        return jsonify({
            "status": "error",
            "message": "Condition is required"
        }), 400

    data = df[df["condition"].str.lower() == condition.lower()].copy()

    if data.empty:
        return jsonify({
            "status": "not_found",
            "message": "No data found for this condition",
            "results": []
        })

    grouped = (
        data.groupby("drugName")
        .agg(
            avgRating=("rating", "mean"),
            totalUsefulCount=("usefulCount", "sum"),
            reviewCount=("review", "count")
        )
        .reset_index()
    )

    grouped["avgRating"] = grouped["avgRating"].round(2)

    max_useful = grouped["totalUsefulCount"].max()
    grouped["normalizedUseful"] = grouped["totalUsefulCount"] / max_useful if max_useful > 0 else 0
    grouped["effectivenessScore"] = (grouped["avgRating"] * 0.7 + grouped["normalizedUseful"] * 10 * 0.3).round(2)

    def effectiveness(score):
        if score >= 8:
            return "High"
        elif score >= 5:
            return "Moderate"
        else:
            return "Low"

    grouped["effectiveness"] = grouped["effectivenessScore"].apply(effectiveness)
    grouped = grouped.sort_values(by=["effectivenessScore", "avgRating", "totalUsefulCount"], ascending=False)

    return jsonify({
        "status": "success",
        "condition": condition,
        "results": grouped.to_dict(orient="records")
    })

@app.route("/drugs-by-condition", methods=["GET"])
def drugs_by_condition():
    condition = request.args.get("condition", "").strip()

    if not condition:
        return jsonify({
            "status": "error",
            "message": "Condition is required",
            "drugs": []
        }), 400

    data = df[df["condition"].str.lower() == condition.lower()].copy()

    if data.empty:
        return jsonify({
            "status": "not_found",
            "message": "No drugs found for this condition",
            "drugs": []
        })

    grouped = (
        data.groupby("drugName")
        .agg(
            avgRating=("rating", "mean"),
            reviewCount=("review", "count"),
            totalUsefulCount=("usefulCount", "sum")
        )
        .reset_index()
        .sort_values(by=["reviewCount", "avgRating"], ascending=False)
    )

    drugs = []
    for _, row in grouped.iterrows():
        drugs.append({
            "id": str(row["drugName"]).lower().replace(" ", "_"),
            "name": row["drugName"],
            "avgRating": round(float(row["avgRating"]), 2),
            "reviewCount": int(row["reviewCount"]),
            "totalUsefulCount": int(row["totalUsefulCount"])
        })

    return jsonify({
        "status": "success",
        "condition": condition,
        "drugs": drugs
    })

def is_meaningful_review(review):
    """
    Check if review is meaningful (not just random characters)
    Returns: (is_valid, reason)
    """
    review = review.strip()
    
    # Check minimum length
    if len(review) < 15:
        return False, "Review must be at least 15 characters long"
    
    # Check if review has too many gibberish patterns
    # Pattern 1: Consecutive consonants (gibberish like "rgfvdefrf")
    if re.search(r'[bcdfghjklmnpqrstvwxyz]{7,}', review.lower()):
        return False, "Review contains too many consonants in a row. Please write a meaningful review."
    
    # Pattern 2: Repeated characters (like "aaaa", "1111")
    if re.search(r'(.)\1{4,}', review):
        return False, "Review contains too many repeated characters. Please write a meaningful review."
    
    # Check for actual English words (at least 3 real words)
    # Look for words with vowels (basic English pattern)
    words = re.findall(r'\b[a-zA-Z]{3,}\b', review)
    real_words = 0
    for word in words:
        # Check if word contains at least one vowel (likely a real word)
        if re.search(r'[aeiouy]', word.lower()):
            real_words += 1
    
    if real_words < 3:
        return False, f"Please write a more detailed review with real words (found only {real_words} valid words). Minimum 3 real words required."
    
    # Check for random text patterns (like "wertv 5678 xfrty")
    if re.search(r'\b[a-zA-Z]{5,}\s+\d+\s+[a-zA-Z]{5,}\b', review):
        return False, "Please write a coherent review instead of random characters and numbers."
    
    # Check for keyboard mash pattern (adjacent keys on keyboard)
    keyboard_mash = re.search(r'[qwertyuiop]{5,}|[asdfghjkl]{5,}|[zxcvbnm]{5,}', review.lower())
    if keyboard_mash:
        return False, "Please write a meaningful review (detected keyboard mash pattern)."
    
    return True, "Valid review"

@app.route("/save-feedback", methods=["POST"])
def save_feedback():
    global feedback_df
    
    data = request.get_json()

    if data is None:
        return jsonify({
            "status": "error",
            "message": "No JSON received"
        }), 400

    condition = str(data.get("condition", "")).strip()
    drug_id = str(data.get("drugId", "")).strip()
    drug_name = str(data.get("drugName", "")).strip()
    review = str(data.get("review", "")).strip()
    rating = data.get("rating", None)

    # Validate required fields
    if not condition or not drug_name or not review or rating is None:
        return jsonify({
            "status": "error",
            "message": f"Missing required fields. condition={condition}, drug_name={drug_name}, review={review}, rating={rating}"
        }), 400

    # Validate rating is between 1-10
    try:
        rating = float(rating)
        if rating < 1 or rating > 10:
            return jsonify({
                "status": "error",
                "message": "Rating must be between 1 and 10"
            }), 400
    except (ValueError, TypeError):
        return jsonify({
            "status": "error",
            "message": "Rating must be a valid number"
        }), 400

    # Validate review is meaningful
    is_valid, validation_message = is_meaningful_review(review)
    
    if not is_valid:
        return jsonify({
            "status": "error",
            "message": f"Invalid review: {validation_message}"
        }), 400

    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")

    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(FEEDBACK_FILE), exist_ok=True)
    file_exists = os.path.isfile(FEEDBACK_FILE)

    # Save to CSV with proper format
    with open(FEEDBACK_FILE, mode="a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(["condition", "drugId", "drugName", "review", "rating", "date", "time", "usefulCount"])
        writer.writerow([condition, drug_id, drug_name, review, rating, date_str, time_str, 0])

    # Update feedback_df if it exists
    if 'feedback_df' in globals():
        new_row = pd.DataFrame([{
            "condition": condition,
            "drugId": drug_id,
            "drugName": drug_name,
            "review": review,
            "rating": rating,
            "date": date_str,
            "time": time_str,
            "usefulCount": 0
        }])
        feedback_df = pd.concat([feedback_df, new_row], ignore_index=True)

    return jsonify({
        "status": "success",
        "message": "Feedback saved successfully. Thank you for your meaningful contribution!"
    })
# ---------------------------------------------------
# RUN APP
# ---------------------------------------------------
if __name__ == "__main__":
    print("\n" + "="*70)
    print("CONVERSATIONAL DRUG RECOMMENDATION SYSTEM")
    print("="*70)
    print("\nARCHITECTURE:")
    print("┌─────────────────────────────────────────────────────────────┐")
    print("│                    USER MESSAGE                              │")
    print("└─────────────────────────────────────────────────────────────┘")
    print("                              ↓")
    print("┌─────────────────────────────────────────────────────────────┐")
    print("│                   CONVERSATION MANAGER                       │")
    print("│  • Session Management  • History Tracking  • State Control  │")
    print("└─────────────────────────────────────────────────────────────┘")
    print("                              ↓")
    print("┌─────────────────────────────────────────────────────────────┐")
    print("│                     INTENT DETECTION                         │")
    print("│  • Greeting  • Symptoms  • Duration  • Severity  • Feedback │")
    print("└─────────────────────────────────────────────────────────────┘")
    print("                              ↓")
    print("┌─────────────────────────────────────────────────────────────┐")
    print("│                   DIALOGUE STATE TRACKER                     │")
    print("│  • Symptoms Collected  • Duration  • Severity  • Confidence │")
    print("└─────────────────────────────────────────────────────────────┘")
    print("                              ↓")
    print("┌─────────────────────────────────────────────────────────────┐")
    print("│                 SYMPTOM EXTRACTION & VALIDATION               │")
    print("│  • NLP Extraction  • Negation Detection  • BERT Validation  │")
    print("└─────────────────────────────────────────────────────────────┘")
    print("                              ↓")
    print("┌─────────────────────────────────────────────────────────────┐")
    print("│              FOLLOW-UP QUESTION GENERATOR                    │")
    print("│  • Duration  • Severity  • Additional Symptoms              │")
    print("└─────────────────────────────────────────────────────────────┘")
    print("                              ↓")
    print("┌─────────────────────────────────────────────────────────────┐")
    print("│              RANDOM FOREST PREDICTOR                         │")
    print("│           (Primary & Only Prediction Engine)                 │")
    print("└─────────────────────────────────────────────────────────────┘")
    print("                              ↓")
    print("┌─────────────────────────────────────────────────────────────┐")
    print("│              DRUG RECOMMENDATION ENGINE                      │")
    print("│  • Rating Analysis  • Review Count  • Feedback Integration  │")
    print("└─────────────────────────────────────────────────────────────┘")
    print("                              ↓")
    print("┌─────────────────────────────────────────────────────────────┐")
    print("│                   RESPONSE GENERATOR                         │")
    print("│      • Human-like Responses  • Suggestions  • Actions       │")
    print("└─────────────────────────────────────────────────────────────┘")
    print("                              ↓")
    print("┌─────────────────────────────────────────────────────────────┐")
    print("│                         USER                                 │")
    print("└─────────────────────────────────────────────────────────────┘")
    
    print("\n" + "="*70)
    print("CONVERSATIONAL FEATURES:")
    print("✓ Multi-turn dialogue with state management")
    print("✓ Intelligent intent detection")
    print("✓ Incremental symptom collection")
    print("✓ Dynamic follow-up questions")
    print("✓ Context-aware responses")
    print("✓ Session-based conversation tracking")
    print("✓ Human-like interaction")
    print("="*70)
    print("\nStarting server on http://localhost:5000")
    print("\nTest the conversational interface:")
    print("POST /chat")
    print('{"message": "I have a headache and feel tired"}')
    print("\n" + "="*70 + "\n")
    
    app.run(debug=True, port=5000)