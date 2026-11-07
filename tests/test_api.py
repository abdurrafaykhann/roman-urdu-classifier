import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from ruc.serve.api import MAX_BATCH, MAX_CHARS, create_app  # noqa: E402

from .test_backends import tfidf_backend  # noqa: E402


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(tfidf_backend(), flag_threshold=0.5, api_key=""))


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_classify_shape_and_values(client):
    r = client.post("/classify", json={"text": "mera order kahan hai"})
    assert r.status_code == 200
    d = r.json()
    assert d["intent"] == "order_status" and 0 < d["intent_confidence"] <= 1 and 0 < d["mood_confidence"] <= 1
    assert d["language"] == "roman_urdu" and d["flag_for_human"] in (True, False) and d["model"]


def test_angry_message_is_flagged(client):
    d = client.post("/classify", json={"text": "bakwas service!!! nikammay log"}).json()
    assert d["mood"] == "angry" and d["flag_for_human"] is True and "angry" in d["reason"]
    assert client.post("/classify", json={"text": "cake kitne ka hai"}).json()["flag_for_human"] is False


def test_explain_option(client):
    d = client.post("/classify", json={"text": "mera order kahan hai", "explain": True}).json()
    e = d["explanation"]
    assert e["words"] == ["mera", "order", "kahan", "hai"] and len(e["scores"]) == 4 and e["task"] == "intent"
    assert "explanation" not in client.post("/classify", json={"text": "hi"}).json()


def test_urdu_script_and_emoji_do_not_crash(client):
    assert client.post("/classify", json={"text": "میرا آرڈر کہاں ہے؟"}).status_code == 200
    assert client.post("/classify", json={"text": "😡😡😡"}).status_code == 200


@pytest.mark.parametrize("payload", [{}, {"text": ""}, {"text": "   "}, {"text": "x" * (MAX_CHARS + 1)}, {"text": 5}, {"texts": ["a"]}])
def test_bad_input_is_rejected_with_422(client, payload):
    assert client.post("/classify", json=payload).status_code == 422


def test_batch(client):
    r = client.post("/classify/batch", json={"texts": ["mera order kahan hai", "cake kitne ka hai"]})
    assert r.status_code == 200 and [x["intent"] for x in r.json()["results"]] == ["order_status", "price_or_menu"]
    assert client.post("/classify/batch", json={"texts": []}).status_code == 422
    assert client.post("/classify/batch", json={"texts": ["a"] * (MAX_BATCH + 1)}).status_code == 422
    assert client.post("/classify/batch", json={"texts": ["ok", "  "]}).status_code == 422


def test_api_key_enforced_when_set():
    c = TestClient(create_app(tfidf_backend(), api_key="s3cret"))
    assert c.get("/health").status_code == 200  # health stays open for probes
    assert c.post("/classify", json={"text": "hi"}).status_code == 401
    assert c.post("/classify", json={"text": "hi"}, headers={"x-api-key": "wrong"}).status_code == 401
    assert c.post("/classify", json={"text": "hi"}, headers={"x-api-key": "s3cret"}).status_code == 200
