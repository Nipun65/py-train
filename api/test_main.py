from fastapi.testclient import TestClient

from main import app, get_classifier


def fake_classifier(texts, **kwargs):
    return [{"label": "problem", "score": 0.9} for _ in texts]


app.dependency_overrides[get_classifier] = lambda: fake_classifier
client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_predict():
    res = client.post("/predict", json={"text": "it crashes"})
    assert res.status_code == 200
    assert res.json()["label"] == "problem"


def test_batch():
    res = client.post("/predict-batch", json={"texts": ["a", "b"]})
    assert [r["text"] for r in res.json()["results"]] == ["a", "b"]


def test_rejects_empty_input():
    assert client.post("/predict", json={"text": ""}).status_code == 422
    assert client.post("/predict-batch", json={"texts": []}).status_code == 422
