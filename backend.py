import re
from pathlib import Path
import joblib
import nltk
import numpy as np
from fastapi import FastAPI
import uvicorn
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from pydantic import BaseModel, Field, field_validator

for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    nltk.download(pkg, quiet=True)

model_path = Path(__file__).parent / "model.joblib"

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

if not model_path.exists():
    raise RuntimeError(f"model.joblib not found at {model_path}. Run app.py first.")

model = joblib.load(model_path)
tfidf = model.named_steps["tfidf"]
nb = model.named_steps["nb"]
terms = tfidf.get_feature_names_out()
word_weights = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]

class ReviewIn(BaseModel):
    review: str = Field(..., max_length=2000)

    @field_validator("review")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Review cannot be blank")
        return v

class BatchIn(BaseModel):
    reviews: list[str] = Field(..., max_length=500)

    @field_validator("reviews")
    @classmethod
    def drop_blanks(cls, v: list[str]) -> list[str]:
        v = [r.strip()[:2000] for r in v if r and r.strip()]
        if not v:
            raise ValueError("Provide at least one non-blank review")
        return v

def analyze(review: str) -> dict:
    cleaned = clean_text(review)
    X = tfidf.transform([cleaned])

    if X.nnz == 0:
        return {"review": review, "label": "Unknown", "confidence": 0.0,
                "positive_prob": 0.5, "negative_prob": 0.5,
                "uncertain": True, "top_words": []}

    neg_p, pos_p = nb.predict_proba(X)[0]
    label = "Positive" if pos_p >= neg_p else "Negative"
    confidence = max(pos_p, neg_p)

    row = X.tocoo()
    impacts = row.data * word_weights[row.col]
    order = np.argsort(-np.abs(impacts))[:5]
    top_words = [{"word": str(terms[row.col[i]]), "impact": round(float(impacts[i]), 3)}
                 for i in order]

    return {"review": review, "label": label,
            "confidence": round(float(confidence), 4),
            "positive_prob": round(float(pos_p), 4),
            "negative_prob": round(float(neg_p), 4),
            "uncertain": bool(confidence < 0.60),
            "top_words": top_words}

app = FastAPI(title="Restaurant Review Sentiment API", version="1.0")

@app.get("/")
def home():
    return {"message": "API is running"}

@app.get("/health")
def health():
    return {"message": "ok", "model": type(nb).__name__}

@app.post("/predict")
def predict(body: ReviewIn):
    return analyze(body.review)

@app.post("/predict-batch")
def predict_batch(body: BatchIn):
    results = [analyze(r) for r in body.reviews]
    summary = {
        "total": len(results),
        "positive": sum(r["label"] == "Positive" for r in results),
        "negative": sum(r["label"] == "Negative" for r in results),
        "unknown": sum(r["label"] == "Unknown" for r in results),
    }
    return {"summary": summary, "results": results}

if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=8000)