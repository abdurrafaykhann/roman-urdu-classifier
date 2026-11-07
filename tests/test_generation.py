import json

import pytest

from ruc.gen.generate import accept_message, done_ids, generate, parse_message_list
from ruc.gen.llm import Cache, CachedClient, RateLimitExhausted, _post_with_backoff
from ruc.gen.scenarios import SYSTEM, build_prompt, build_scenarios
from ruc.gen.templates import generate_templates
from ruc.labels import INTENTS, MOODS


class FakeClient:
    model = "fake-1"

    def __init__(self, replies=None, fail_after=None):
        self.calls = 0
        self.replies = replies
        self.fail_after = fail_after

    def complete(self, system, prompt):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise RateLimitExhausted("daily quota")
        self.calls += 1
        if self.replies is not None:
            return self.replies
        n = self.calls
        return json.dumps([f"mujhe cake {n} chahiye bhai", f"kya {n} patties hain", f"order number {n} kahan hai"])


# ---- scenarios ----
def test_scenarios_deterministic_unique_and_cover_all_intents():
    a, b = build_scenarios(13), build_scenarios(13)
    assert a == b and len({s.scenario_id for s in a}) == len(a)
    assert {s.intent for s in a} == set(INTENTS)
    assert {s.mood for s in a} <= set(MOODS)
    assert build_scenarios(14) != a


def test_prompt_contains_labels_and_forbids_pii():
    s = build_scenarios(13)[0]
    p = build_prompt(s, 7)
    assert "Write 7 DIFFERENT" in p and "JSON array" in p
    assert "real phone numbers" in SYSTEM


# ---- parsing and filtering ----
@pytest.mark.parametrize(
    "raw,expected",
    [
        ('["a", "b"]', ["a", "b"]),
        ('Here you go:\n```json\n["x y", " z "]\n```', ["x y", "z"]),
        ('Sure ["one", 2, "", "three"] done', ["one", "three"]),
        ('["one", "two", "thr', ["one", "two"]),  # cut off by a token limit: keep the complete items
        ("not json", []),
        ("", []),
        ('{"a": 1}', []),
    ],
)
def test_parse_message_list(raw, expected):
    assert parse_message_list(raw) == expected


def test_accept_message_rules():
    assert accept_message("cake kitne ka hai", "roman_urdu") == (True, "")
    assert accept_message("x", "english")[0] is False
    assert accept_message("call 03001234567 now", "english") == (False, "url_or_phone")
    assert accept_message("see https://x.com", "english") == (False, "url_or_phone")
    assert accept_message("hello there", "urdu_script") == (False, "not_urdu_script")
    assert accept_message("مجھے کیک چاہیے", "english") == (False, "unexpected_urdu_script")
    assert accept_message("مجھے کیک چاہیے", "urdu_script")[0]
    assert accept_message("a" * 501, "english")[0] is False


# ---- generation loop: cache, resume, quota ----
def test_generate_writes_labeled_rows_and_resumes(tmp_path):
    scen = [s for s in build_scenarios(13) if s.lang in ("roman_urdu", "english", "mixed")][:6]
    out = tmp_path / "syn.jsonl"
    c1 = FakeClient()
    st = generate(scen, c1, out, max_calls=3)
    assert st["scenarios_done"] == 3 and st["stopped"] == "max_calls" and c1.calls == 3
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert all(r["scenario_id"] and r["intent"] in INTENTS and r["mood"] in MOODS and r["source"] == "synthetic" for r in rows)
    assert len(done_ids(out)) == 3
    c2 = FakeClient()
    st2 = generate(scen, c2, out)
    assert c2.calls == 3 and st2["scenarios_done"] == 3  # only the unfinished three
    assert len(done_ids(out)) == 6


def test_generate_stops_cleanly_on_quota_and_keeps_work(tmp_path):
    scen = [s for s in build_scenarios(13) if s.lang != "urdu_script"][:5]
    out = tmp_path / "syn.jsonl"
    st = generate(scen, FakeClient(fail_after=2), out)
    assert st["scenarios_done"] == 2 and st["stopped"].startswith("rate_limit")
    assert len(done_ids(out)) == 2


def test_generate_counts_empty_and_rejected(tmp_path):
    scen = [s for s in build_scenarios(13) if s.lang == "english"][:2]
    st = generate(scen, FakeClient(replies="sorry I cannot"), tmp_path / "a.jsonl")
    assert st["empty_calls"] == 2 and st["scenarios_done"] == 0
    st = generate(scen, FakeClient(replies='["call 03001234567 please", "where is my order"]'), tmp_path / "b.jsonl")
    assert st["rejected"] == 2 and st["messages"] == 2


# ---- cache + pacing ----
def test_cache_persists_and_tolerates_truncated_line(tmp_path):
    p = tmp_path / "c.jsonl"
    c = Cache(p)
    k = Cache.key("m", "s", "p")
    c.put(k, "v")
    p.write_text(p.read_text(encoding="utf-8") + '{"k": "broken', encoding="utf-8")
    assert Cache(p).get(k) == "v" and len(Cache(p)) == 1


def test_cached_client_hits_cache_and_waits_between_real_calls(tmp_path):
    sleeps, t = [], [0.0]
    inner = FakeClient(replies='["a b"]')
    cc = CachedClient(inner, Cache(tmp_path / "c.jsonl"), min_interval=3.0, sleep=sleeps.append, clock=lambda: t[0])
    cc.complete("s", "p1")
    t[0] = 1.0
    cc.complete("s", "p2")  # real call 1s after the last: must wait about 2s
    assert sleeps and abs(sleeps[-1] - 2.0) < 1e-9
    n = inner.calls
    cc.complete("s", "p1")  # cached: no call, no sleep
    assert inner.calls == n and cc.hits == 1 and len(sleeps) == 1


def test_backoff_retries_then_gives_up():
    seq = [(429, {"retry-after": "7"}, {}), (503, {}, {}), (200, {}, {"ok": 1})]
    sleeps = []
    assert _post_with_backoff(lambda: seq.pop(0), 5, sleeps.append) == {"ok": 1}
    assert sleeps[0] == 7.0 and len(sleeps) == 2
    with pytest.raises(RateLimitExhausted):
        _post_with_backoff(lambda: (429, {}, {}), 2, lambda s: None)
    with pytest.raises(RuntimeError):
        _post_with_backoff(lambda: (401, {}, {"error": "bad key"}), 2, lambda s: None)


# ---- templates ----
def test_templates_deterministic_and_complete():
    a, b = generate_templates(per_template=4, seed=1), generate_templates(per_template=4, seed=1)
    assert a == b
    assert {r["intent"] for r in a} == set(INTENTS) and {r["lang"] for r in a} >= {"english", "roman_urdu", "urdu_script"}
    assert all(r["source"] == "template" and r["text"].strip() for r in a)
    assert not any("{" in r["text"] for r in a)  # every slot filled
