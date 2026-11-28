# Feedback Triage

Sorts app reviews into **problem report**, **feature request** or **irrelevant**,
so a team can see what to fix or build without reading every review.

    CSV upload -> Next.js dashboard -> FastAPI -> fine-tuned DistilBERT

## 1. Train (Google Colab, T4 GPU)

Upload `ml/prepare_data.py` and `ml/train.py` to Colab, then run:

    !pip install -U transformers datasets accelerate
    !python prepare_data.py
    !python train.py
    !zip -r my-model.zip my-model

Download `my-model.zip`, unzip it, and put the model files in `api/model/`.

## 2. API (Codespaces or local Python)

    cd api
    pip install -r requirements.txt
    pytest
    uvicorn main:app --port 8000

## 3. Web (second terminal)

    cd web
    npm install
    npm run dev

Open http://localhost:3000 and upload a CSV with a `text` column.

In Codespaces, set `NEXT_PUBLIC_API_URL` to the forwarded URL of port 8000,
set `ALLOWED_ORIGINS` for the API to the forwarded URL of port 3000
(no trailing slash), and make port 8000 public while testing.

## Results

First run on a 1,000-review sample (test set of 150):

| Model | Macro F1 |
|---|---|
| TF-IDF + logistic regression | 0.82 |
| DistilBERT, 3 epochs | 0.82 |

The two were tied; feature request recall for DistilBERT was 0.56.
Full-data results: _to be added after running `train.py`_.

## Data

[Zero-shot Bilingual App Reviews Mining dataset](https://zenodo.org/records/11066414),
listed under the MIT License. English reviews only. Where a review is both a
problem and a feature request, it is labelled as a problem.

## Limitations

- Reviews come from three health and fitness apps, so results may not carry over to other apps.
- One label per review.
- The API has no authentication or rate limiting.

## Not built yet

LLM summaries per category, LLM vs fine-tuned comparison, deployment.
