import os
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

MODEL_DIR = os.getenv("MODEL_DIR", "model")

app = FastAPI(title="Feedback Triage API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


class Review(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


class Batch(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=500)


@lru_cache
def load_pipeline():
    from transformers import pipeline

    return pipeline("text-classification", model=MODEL_DIR)


def get_classifier():
    if not os.path.isdir(MODEL_DIR):
        raise HTTPException(503, f"Model folder '{MODEL_DIR}' not found")
    return load_pipeline()


def classify(clf, texts):
    results = clf(texts, truncation=True, max_length=256, batch_size=16)
    return [{"text": t, "label": r["label"], "score": r["score"]} for t, r in zip(texts, results)]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(review: Review, clf=Depends(get_classifier)):
    return classify(clf, [review.text])[0]


@app.post("/predict-batch")
def predict_batch(batch: Batch, clf=Depends(get_classifier)):
    return {"results": classify(clf, batch.texts)}
