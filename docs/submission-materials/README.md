# Drug Recommendation System using Patient Reviews

## Project Intent

The primary objective of this project is to develop an intelligent machine learning-based system that classifies patient conditions (Depression, High Blood Pressure, and Type 2 Diabetes) and recommends suitable drugs based on patient reviews, ratings, and user feedback.

In modern healthcare, patients and clinicians face an overwhelming amount of medication options and anecdotal evidence online. This system addresses that challenge by:

- **Analyzing unstructured patient reviews** using Natural Language Processing (NLP) to extract meaningful insights about drug effectiveness and side effects.
- **Predicting appropriate drugs** based on a patient’s condition or symptoms.
- **Leveraging collaborative filtering** to recommend drugs that similar patients have found effective.
- **Reducing prescription errors** by providing data-driven, evidence-based suggestions derived from real-world patient experiences.

The ultimate goal is to support clinical decision-making and help patients make more informed choices about their medications, improving both safety and treatment outcomes.

## Dataset

- **Source**: Drug Review Dataset (test and train files)
- **Features**:
  - `drugName` (categorical): Name of the drug
  - `condition` (categorical): Patient's medical condition
  - `review` (text): Patient-written drug review
  - `rating` (numerical): 10-star patient satisfaction rating
  - `date` (date): Date of review
  - `usefulCount` (numerical): Number of users who found the review helpful

## Key Functionalities

1. **Data Cleaning & Preprocessing**
   - Handling missing values and outliers
   - Filtering for three target conditions: Depression, High Blood Pressure, Type 2 Diabetes
   - Text lemmatization using NLTK's WordNet Lemmatizer

2. **Feature Engineering**
   - Creation of a "tags" column combining drug name, condition, and review
   - Conversion of text to numerical vectors using CountVectorizer

3. **Model Development**
   - Random Forest Classifier for condition classification and drug prediction
   - Collaborative filtering for personalized recommendations
   - Evaluation using accuracy, precision, recall, F1-score, and confusion matrix

4. **Similarity**
   - Cosine Similarity, Jaccard Similarity

5. **Prediction Dashboard**
   - Allows input of patient condition/symptoms
   - Outputs recommended drug(s)
   - Displays relevant patient reviews to validate effectiveness

## Technologies Used

- **Python** (pandas, numpy, matplotlib)
- **NLTK** (lemmatization, text preprocessing)
- **Scikit-learn** (CountVectorizer, RandomForestClassifier, metrics)
- **VS Code** (development environment)

## How to Run

1. Clone this repository
2. Install required libraries: `pip install pandas numpy nltk scikit-learn matplotlib`
3. Download the NLTK WordNet corpus: `nltk.download('wordnet')`
5. Run the main notebook or script sequentially to load the virtual environment
