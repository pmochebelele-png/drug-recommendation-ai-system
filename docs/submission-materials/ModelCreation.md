# Model Creation Details

This document provides a step-by-step technical explanation of how the drug recommendation model was built, trained, and evaluated.


## 1. Data Gathering & Cleaning

### a. Missing Values
- Checked for null values across all columns (`drugName`, `condition`, `review`, `rating`, `date`, `usefulCount`).
- no missing values were found


### b. Outliers
- Analyzed `rating` (1–10 scale) and `usefulCount` using boxplots.
![alt text](backend/data/visualizing/outlier_rating.png)
![alt text](backend/data/visualizing/outlier_usefulcount.png)
all outliers were not removed since they show trend not misleading information



### c. Descriptive Analysis
- Generated summary statistics (mean, median, std) for `rating` and `usefulCount`.

- Created bar charts for top 10 most reviewed drugs.
![alt text](backend/data/visualizing/fig2_top_10_drugs.png)
- Plotted reviews per year (2010–2020).
![alt text](backend/data/visualizing/fig4_reviews_per_year.png)


## 2. Data Preprocessing

### a. Feature Extraction
- Created a new composite feature: **`tags`** = `condition` + " " + `review`.
- This combined field preserves context for the CountVectorizer.
- Target variable: `drugName` (the drug to recommend).
- Features: `tags` (text) and optionally `rating`, `usefulCount`.

### b. Feature Tuning
- Applied **lemmatization** using `WordNetLemmatizer` from NLTK to reduce words to base forms (for example, "taking" → "take").
- Removed stopwords (for example, "a", "the", "is") to reduce noise.
- Used **CountVectorizer** with parameters:
  - `max_features = 5000` (limit vocabulary size)
  - `ngram_range = (1,2)` (include unigrams and bigrams)
  - `stop_words = 'english'`
- Converted the `tags` column into a sparse document-term matrix.


## 3. Model Determination

**Chosen Model: Random Forest Classifier**

### Reasoning:
- **Handles high-dimensional sparse data** well (from CountVectorizer output).
- **Robust to overfitting** due to ensemble of decision trees.
- **Provides feature importance** scores, useful for interpreting which words drive predictions.
- **Performs well with mixed data types** (text-derived vectors + numerical ratings).
- Outperformed Logistic Regression and other models in initial benchmark tests (higher F1-score on validation set).


## 4. Model Training

1. Split data into **80% training** and **20% testing** sets.
2. Random Forest: RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)

    Logistic Regression: LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)

    LinearSVC: LinearSVC(max_iter=2000, random_state=42)

    Naive Bayes: MultinomialNB()

    Dummy Baseline: DummyClassifier(strategy="most_frequent", random_state=42)

3. Fitted each model on the training TF-IDF matrix (X_train)
4. Used predict() on validation set (X_val) to generate predictions

**Sample Training Code:**
```python
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(n_estimators=100, max_depth=20)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)