import pytest

from ruc.explain.ig import occlusion, rank_correlation, to_html, words_of
from ruc.models.tfidf import TfidfClassifier

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers import BertConfig, BertModel, BertTokenizerFast  # noqa: E402

from ruc.explain.ig import integrated_gradients  # noqa: E402
from ruc.models.encoder import EncoderClassifier, EncoderConfig, MultiTaskModel  # noqa: E402


@pytest.fixture(scope="module")
def clf(tmp_path_factory):
    d = tmp_path_factory.mktemp("v")
    words = ["where", "is", "my", "order", "cake", "price", "bad", "service", "thanks", "mera", "kahan", "hai"]
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words
    (d / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    tok = BertTokenizerFast(vocab_file=str(d / "vocab.txt"), do_lower_case=True)
    torch.manual_seed(0)
    bb = BertModel(BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64,
                              max_position_embeddings=32, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0))
    return EncoderClassifier(MultiTaskModel(bb, 32, 0.0), tok, EncoderConfig(max_len=16, use_normalizer=False), "cpu")


def test_words_of():
    assert words_of("mera  order\tkahan hai") == ["mera", "order", "kahan", "hai"]


@pytest.mark.parametrize("task", ["intent", "mood"])
def test_ig_shapes_target_and_completeness(clf, task):
    r = integrated_gradients(clf, "where is my order", task, steps=64)
    assert r["words"] == ["where", "is", "my", "order"] and len(r["scores"]) == 4 and len(r["raw_scores"]) == 4
    assert max(abs(s) for s in r["scores"]) <= 1.0 + 1e-9
    assert 0 <= r["prob"] <= 1
    assert r["delta"] < 0.05  # attributions add up to p(x) - p(baseline) within the integration error
    pred = clf.predict(["where is my order"])[0][task]
    assert r["target"] == pred
    forced = integrated_gradients(clf, "where is my order", "intent", target="payment", steps=8)
    assert forced["target"] == "payment"


def test_ig_handles_empty_unknown_and_long_input(clf):
    assert integrated_gradients(clf, "   ")["words"] == []
    r = integrated_gradients(clf, "zzzz qqqq", steps=4)
    assert len(r["scores"]) == 2
    long = integrated_gradients(clf, " ".join(["order"] * 50), steps=4)
    assert len(long["scores"]) == 50  # words past max_len get zero, not a crash
    assert all(s == 0 for s in long["raw_scores"][40:])


def test_ig_is_deterministic(clf):
    a = integrated_gradients(clf, "bad service", steps=16)
    b = integrated_gradients(clf, "bad service", steps=16)
    assert a["raw_scores"] == b["raw_scores"]


def _tfidf():
    rows = []
    for t in ["mera order kahan hai", "order kahan hai abhi", "kahan hai mera order bhai"]:
        rows.append({"text": t, "intent": "order_status", "mood": "neutral"})
    for t in ["cake kitne ka hai", "price of cake kya hai", "cake ka rate batao"]:
        rows.append({"text": t, "intent": "price_or_menu", "mood": "neutral"})
    for t in ["bakwas service hai", "bakwas order hai", "bakwas cake ghatiya"]:
        rows.append({"text": t, "intent": "complaint", "mood": "angry"})
    return TfidfClassifier(seed=1).fit(rows * 3)


def test_occlusion_finds_the_trigger_word():
    m = _tfidf()
    r = occlusion(m.predict, "mera order kahan hai", "intent")
    assert r["target"] == "order_status" and len(r["words"]) == 4
    assert r["words"][max(range(4), key=lambda i: r["scores"][i])] in ("kahan", "order")
    m_mood = occlusion(m.predict, "bakwas order", "mood")
    assert m_mood["words"][max(range(2), key=lambda i: m_mood["scores"][i])] == "bakwas"
    assert occlusion(m.predict, "")["words"] == []


def test_rank_correlation():
    assert rank_correlation([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert rank_correlation([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert rank_correlation([1], [1]) == 1.0 and rank_correlation([1, 1, 1], [1, 2, 3]) == 0.0


def test_html_is_escaped_and_signed():
    h = to_html(["<b>x", "ok"], [1.0, -0.5])
    assert "&lt;b&gt;x" in h and "46,160,67" in h and "215,58,73" in h and "<b>" not in h
