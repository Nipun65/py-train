"""Train a TF-IDF baseline and DistilBERT on the same split. Run on a GPU (e.g. Colab)."""
import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments)

NAME = "distilbert-base-uncased"
LABELS = ["problem", "feature", "irrelevant"]


def metrics(p):
    return {"macro_f1": f1_score(p.label_ids, np.argmax(p.predictions, axis=1), average="macro")}


def report(title, y_true, y_pred):
    print(f"\n== {title} ==")
    print(classification_report(y_true, y_pred, target_names=LABELS))
    print(confusion_matrix(y_true, y_pred))


def main():
    df = pd.read_csv("reviews.csv")
    train_df, rest = train_test_split(df, test_size=0.3, stratify=df["label"], random_state=42)
    val_df, test_df = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=42)

    vec = TfidfVectorizer(ngram_range=(1, 2))
    base = LogisticRegression(max_iter=1000, class_weight="balanced")
    base.fit(vec.fit_transform(train_df["text"]), train_df["label"])
    report("TF-IDF baseline", test_df["label"], base.predict(vec.transform(test_df["text"])))

    tokenizer = AutoTokenizer.from_pretrained(NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        NAME, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={name: i for i, name in enumerate(LABELS)})

    def prep(frame):
        ds = Dataset.from_pandas(frame, preserve_index=False)
        return ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=256), batched=True)

    args = TrainingArguments(
        output_dir="out", num_train_epochs=4, per_device_train_batch_size=16,
        learning_rate=2e-5, eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="macro_f1",
        logging_steps=50, report_to="none")
    trainer = Trainer(model=model, args=args, train_dataset=prep(train_df),
                      eval_dataset=prep(val_df), processing_class=tokenizer,
                      compute_metrics=metrics)
    trainer.train()

    out = trainer.predict(prep(test_df))
    report("DistilBERT", test_df["label"], np.argmax(out.predictions, axis=1))
    trainer.save_model("my-model")


if __name__ == "__main__":
    main()
