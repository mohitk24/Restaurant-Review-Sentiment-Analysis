# %% Load libraries
import re
import joblib
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from scipy import sparse
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    nltk.download(pkg, quiet=True)

# %% Load data
df = pd.read_csv("C:\\Users\\mohit\\Projects\\Restaurant\\Restaurant_Review.csv")

df.columns = df.columns.str.strip().str.lower()

df.head()

# %%

df.info()
# %% Data quality checks
print("Duplicate reviews:", df["review"].duplicated().sum())
print("Class balance:\n", df["liked"].value_counts())

df = df.dropna(subset=["review"]).copy()
df["review"] = df["review"].astype(str).str.strip()
df = df.drop_duplicates(subset="review").reset_index(drop=True)
print("\nAfter cleaning:", df.shape)

# %% 
df["char_count"] = df["review"].str.len()
df["word_count"] = df["review"].str.split().str.len()
df[["char_count", "word_count"]].describe()

# %% Visualize review lengths
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
sns.countplot(x="liked", data=df, ax=ax[0])
ax[0].set_title("Reviews by Liked (0 = negative, 1 = positive)")
sns.histplot(data=df, x="word_count", hue="liked", bins=30, kde=True, ax=ax[1])
ax[1].set_title("Word count by class")
plt.tight_layout()
plt.show()

# %% Lemmatization and stopword removal
lemmatizer = WordNetLemmatizer()

keep = {"no", "nor", "not", "very", "too", "more", "most", "only"}
stop_words = set(stopwords.words("english")) - keep

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = text.replace("’", "'")
    text = re.sub(r"won't", "will not", text)
    text = re.sub(r"can't", "can not", text)
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"[^a-z\s]", " ", text)

    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in stop_words and len(t) > 1]
    
    tokens = [lemmatizer.lemmatize(lemmatizer.lemmatize(t, "v"), "n") for t in tokens]
    return " ".join(tokens)

df["review_cleaned"] = df["review"].apply(clean_text)

# %% 
empty = (df["review_cleaned"].str.strip() == "").sum()
df = df[df["review_cleaned"].str.strip() != ""].reset_index(drop=True)

df[["review", "review_cleaned"]].head(5)

# %% 
for label in [0, 1]:
    words = " ".join(df.loc[df["liked"] == label, "review_cleaned"]).split()
    print("Negative" if label == 0 else "Positive", Counter(words).most_common(10))

# %%
X_train_txt, X_test_txt, y_train, y_test = train_test_split(
    df["review_cleaned"], df["liked"],
    test_size=0.2, random_state=42, stratify=df["liked"],
)
print(X_train_txt.shape, X_test_txt.shape)

# %%
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)

X_train = tfidf.fit_transform(X_train_txt)
X_test = tfidf.transform(X_test_txt)

print("Train matrix:", X_train.shape)
print("Test matrix:", X_test.shape)
print("Sparsity: {:.2%} zeros".format(1 - X_train.nnz / np.prod(X_train.shape)))

# %%
terms = tfidf.get_feature_names_out()
mean_scores = np.asarray(X_train.mean(axis=0)).ravel()
top = np.argsort(mean_scores)[::-1][:15]
print([(terms[i], round(mean_scores[i], 3)) for i in top])

# %% Pipeline
pipe = Pipeline([
    ("tfidf", TfidfVectorizer(sublinear_tf=True)),
    ("nb", MultinomialNB()),
])

param_grid = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__min_df": [1, 2],
    "nb__alpha": [0.05, 0.1, 0.3, 0.5, 1.0],
}

grid = GridSearchCV(pipe, param_grid, cv=10, scoring="accuracy", n_jobs=-1)
grid.fit(X_train_txt, y_train)

model = grid.best_estimator_
print("Best params:", grid.best_params_)
print(f"Best CV accuracy: {round(grid.best_score_*100, 2)}%")

# %% Evaluate on Test data
y_pred = model.predict(X_test_txt)
print(f"Test accuracy: {round(accuracy_score(y_test, y_pred)*100, 2)}%")
print(classification_report(y_test, y_pred, target_names=["Negative", "Positive"]))

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="YlGnBu",
            xticklabels=["Negative", "Positive"], yticklabels=["Negative", "Positive"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# %% Save Model
model_path = Path(r"C:\Users\mohit\Projects\Restaurant")
model_path.mkdir(parents=True, exist_ok=True)

joblib.dump(model, model_path / "model.joblib")

# %% Reload and predict on new text
loaded = joblib.load(model_path / "model.joblib")