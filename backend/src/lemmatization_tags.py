import pandas as pd
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from nltk.corpus import wordnet

# Download required NLTK resources
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')

# Load dataset
df = pd.read_csv("data/testing/with_tags.csv")

# Safety: make sure tags is text
df["tags"] = df["tags"].fillna("").astype(str)

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# Convert NLTK POS tags to WordNet POS tags
def get_wordnet_pos(tag):
    if tag.startswith('J'):
        return wordnet.ADJ
    elif tag.startswith('V'):
        return wordnet.VERB
    elif tag.startswith('N'):
        return wordnet.NOUN
    elif tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN

# Lemmatization function
def lemmatize_text(text):
    words = text.split()
    pos_tags = nltk.pos_tag(words)

    lemmatized_words = [
        lemmatizer.lemmatize(word, get_wordnet_pos(tag))
        for word, tag in pos_tags
        if word not in stop_words
    ]

    return " ".join(lemmatized_words)

# Show before
print("Before:")
print(df["tags"].iloc[0])

# Apply lemmatization
df["tags"] = df["tags"].apply(lemmatize_text)

# Show after
print("\nAfter:")
print(df["tags"].iloc[0])

# Save output
df.to_csv("data/testing/lemmatized_tags.csv", index=False)

print("\nLemmatization with POS completed and saved.")