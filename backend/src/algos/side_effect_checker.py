import re
import nltk

from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# ---------------------------------------------------
# STEP 0: DOWNLOAD NLTK RESOURCES
# ---------------------------------------------------
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("wordnet")
nltk.download("omw-1.4")

lemmatizer = WordNetLemmatizer()

# ---------------------------------------------------
# STEP 1: SIDE EFFECT DICTIONARY
# You can expand this list later
# ---------------------------------------------------
SIDE_EFFECT_KEYWORDS = {
    "nausea": ["nausea", "nauseous", "queasy", "sick"],
    "headache": ["headache", "migraine", "head pain"],
    "dizziness": ["dizzy", "dizziness", "lightheaded", "light headed"],
    "vomiting": ["vomit", "vomiting", "threw up", "throwing up"],
    "fatigue": ["fatigue", "tired", "exhausted", "weak", "sleepy"],
    "insomnia": ["insomnia", "could not sleep", "cant sleep", "can't sleep", "sleepless"],
    "rash": ["rash", "itching", "itchy", "skin irritation"],
    "diarrhea": ["diarrhea", "loose stool", "runny stomach"],
    "constipation": ["constipation", "constipated"],
    "dry_mouth": ["dry mouth", "mouth dry"],
    "weight_gain": ["weight gain", "gained weight", "put on weight"],
    "weight_loss": ["weight loss", "lost weight", "losing weight"],
    "anxiety": ["anxiety", "anxious", "panic"],
    "depression_mood": ["depressed", "depression", "low mood", "sad"],
    "sexual_side_effects": ["low libido", "sexual problem", "erection problem", "sexual dysfunction"],
    "stomach_pain": ["stomach pain", "abdominal pain", "stomach ache", "cramps"],
    "blurred_vision": ["blurred vision", "blurry vision"],
    "sweating": ["sweating", "sweat a lot", "night sweats"],
    "palpitations": ["palpitations", "heart racing", "fast heartbeat"],
    "cough": ["cough", "dry cough"]
}

# ---------------------------------------------------
# STEP 2: CLEANING + LEMMATIZATION
# ---------------------------------------------------
def clean_and_lemmatize(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    lemmatized_tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return " ".join(lemmatized_tokens)

# ---------------------------------------------------
# STEP 3: EXTRACT SIDE EFFECTS
# ---------------------------------------------------
def extract_side_effects(review_text):
    processed_text = clean_and_lemmatize(review_text)
    found_effects = []

    for effect_name, keywords in SIDE_EFFECT_KEYWORDS.items():
        for keyword in keywords:
            keyword_processed = clean_and_lemmatize(keyword)
            if keyword_processed in processed_text:
                found_effects.append(effect_name)
                break

    return sorted(set(found_effects)), processed_text

# ---------------------------------------------------
# STEP 4: TERMINAL TEST LOOP
# ---------------------------------------------------
print("Side Effect Checker")
print("Type a patient review and the script will detect likely side effects.")
print("Type 'exit' to quit.")
print("-" * 60)

while True:
    review = input("\nEnter review text: ").strip()

    if review.lower() == "exit":
        print("Exiting side effect checker.")
        break

    if not review:
        print("Please enter some review text.")
        continue

    side_effects, processed = extract_side_effects(review)

    print("\nProcessed review:")
    print(processed)

    if side_effects:
        print("\nPossible side effects detected:")
        for effect in side_effects:
            print(f"- {effect}")
    else:
        print("\nNo known side effects detected from the current keyword list.")

    print("-" * 60)