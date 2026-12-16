from __future__ import annotations

import orjson
import pytest
from fastapi.testclient import TestClient

from pinball.config import Sticky, Tier, load_config
from pinball.decide import Decider, Decision
from pinball.features import Features
from pinball.overlay import Active
from pinball.server import Metrics, create_app


@pytest.fixture
def metrics() -> Metrics:
    return Metrics.create()


@pytest.fixture
def client(metrics: Metrics) -> TestClient:
    return TestClient(create_app(Decider(load_config()), metrics))


def chat(text: str, **extra: object) -> bytes:
    return orjson.dumps({"model": "auto", "messages": [{"role": "user", "content": text}], **extra})


def test_check_returns_the_decision_on_any_path(client: TestClient):
    r = client.post("/v1/chat/completions", content=chat("Generate a title", max_tokens=20))
    assert r.status_code == 200
    assert r.json()["model"] == "claude-haiku-5.5"
    assert r.json()["tier"] == "light"


def test_tier_hint_header_is_honoured(client: TestClient):
    r = client.post("/check", content=chat("hi"), headers={"x-pinball-tier": "HEAVY"})
    assert r.json()["model"] == "claude-opus-5.5"


def test_unknown_hint_is_ignored(client: TestClient):
    r = client.post("/check", content=chat("hi"), headers={"x-pinball-tier": "ludicrous"})
    assert r.json()["tier"] == "light"


def test_min_tier_header_raises_the_tier_and_is_counted(client: TestClient):
    r = client.post("/check", content=chat("hi"), headers={"x-pinball-min-tier": "Standard"})
    assert (r.json()["tier"], r.json()["reason"]) == ("standard", "short,min_tier:standard")
    assert 'pinball_signals_total{signal="min_tier"} 1.0' in client.get("/metrics").text


def test_tier_header_beats_min_tier_header(client: TestClient):
    headers = {"x-pinball-tier": "light", "x-pinball-min-tier": "heavy"}
    r = client.post("/check", content=chat("hi"), headers=headers)
    assert r.json()["tier"] == "light"
    assert "min_tier" not in r.json()["reason"]


def test_unknown_min_tier_is_ignored(client: TestClient):
    r = client.post("/check", content=chat("hi"), headers={"x-pinball-min-tier": "ludicrous"})
    assert r.json()["tier"] == "light"
    assert "min_tier" not in r.json()["reason"]


DEBUG = "Find the root cause of this deadlock and refactor it\n```go\nmu.Lock()\n```"


def test_small_output_cap_keeps_a_heavy_score_on_standard_and_is_counted(client: TestClient):
    roomy = client.post("/check", content=chat(DEBUG, max_tokens=8000)).json()
    assert (roomy["tier"], roomy["model"]) == ("heavy", "claude-opus-5.5")
    r = client.post("/check", content=chat(DEBUG, max_tokens=600)).json()
    assert (r["tier"], r["model"], r["score"]) == ("standard", "claude-sonnet-5.5", roomy["score"])
    assert r["reason"] == roomy["reason"] + ",output_cap:standard"
    assert 'pinball_signals_total{signal="output_cap"} 1.0' in client.get("/metrics").text


def test_tier_headers_reach_heavy_despite_a_small_output_cap(client: TestClient):
    body = chat(DEBUG, max_tokens=600)
    forced = client.post("/check", content=body, headers={"x-pinball-tier": "heavy"}).json()
    assert (forced["tier"], forced["model"]) == ("heavy", "claude-opus-5.5")
    assert forced["reason"].endswith("hint:heavy") and "output_cap" not in forced["reason"]
    floored = client.post("/check", content=body, headers={"x-pinball-min-tier": "heavy"}).json()
    assert floored["tier"] == "heavy"
    assert floored["reason"].endswith("output_cap:standard,min_tier:heavy")


def test_unreadable_body_answers_200_with_empty_model(client: TestClient, metrics: Metrics):
    r = client.post("/check", content=b"not json")
    assert r.status_code == 200
    assert r.json()["model"] == ""
    assert r.json()["reason"] == "skip:body is not JSON"


class _Exploding(Decider):
    def decide(
        self,
        features: Features,
        hint: Tier | None = None,
        floor: Tier | None = None,
        prefer: str | None = None,
        remembered: Tier | None = None,
    ) -> Decision:
        raise RuntimeError("boom")


def test_internal_error_still_answers_200(metrics: Metrics):
    client = TestClient(create_app(_Exploding(load_config()), metrics))
    r = client.post("/check", content=chat("hi"))
    assert r.status_code == 200
    assert (r.json()["model"], r.json()["reason"]) == ("", "error")


def test_metrics_count_decisions(client: TestClient):
    client.post("/check", content=chat("Generate a title", max_tokens=20))
    text = client.get("/metrics").text
    assert 'pinball_decisions_total{model="claude-haiku-5.5",tier="light"} 1.0' in text
    assert 'pinball_signals_total{signal="light"}' in text


def test_healthz(client: TestClient):
    assert client.get("/healthz").json() == {"ok": True}


def test_large_body_uses_threadpool_path(client: TestClient):
    padding = "a" * 20000
    r = client.post("/check", content=chat(f"hello {padding}"))
    assert r.status_code == 200
    assert r.json()["model"] != ""


def test_reply_has_no_signals_by_default(client: TestClient):
    assert "signals" not in client.post("/check", content=chat("hi")).json()


def test_reply_signals_opt_in_lists_names_only(metrics: Metrics):
    app = create_app(Decider(load_config()), metrics, reply_signals=True)
    r = TestClient(app).post(
        "/check", content=chat("hi"), headers={"x-pinball-min-tier": "standard"}
    )
    assert r.json()["signals"] == ["short", "min_tier"]
    assert TestClient(app).post("/check", content=b"nope").json().get("signals") is None


def test_reply_has_score_and_est_tokens(client: TestClient):
    body = client.post("/check", content=chat("hi " * 500)).json()
    assert isinstance(body["score"], int) and body["est_tokens"] > 0


def test_reply_carries_normalized_effort_only_when_there_is_one(client: TestClient):
    r = client.post("/check", content=chat("Generate a title", reasoning_effort="none"))
    assert r.json()["reasoning_effort"] == "low"
    assert "reasoning_effort" not in client.post("/check", content=chat("hi")).json()


class _Swappable:
    """Stands in for a Reloader: `active` is replaced the way an overlay reload does."""

    def __init__(self, active: Active) -> None:
        self.active = active


def _convo(user: str, reply: str = "On it.", ask: str = "Go on", cap: int | None = None) -> bytes:
    """A conversation past its first reply (stickiness starts there); `cap`: its max_tokens."""
    msgs = [
        {"role": "user", "content": user},
        {"role": "assistant", "content": reply},
        {"role": "user", "content": ask},
    ]
    body: dict[str, object] = {"model": "auto", "messages": msgs, "tools": [{"type": "function"}]}
    if cap is not None:
        body["max_tokens"] = cap
    return orjson.dumps(body)


def test_sticky_session_does_not_step_down_after_a_threshold_reload(metrics: Metrics):
    cfg = load_config()
    stricter = cfg.model_copy(
        update={"thresholds": cfg.thresholds.model_copy(update={"standard": 3, "heavy": 5})}
    )
    swap = _Swappable(Active(Decider(cfg), {}, ""))
    c = TestClient(create_app(swap, metrics, sticky=Sticky(sessions=10)))  # type: ignore[arg-type]
    body = _convo("Please look at the logs of the failing job in staging, it is stuck again " * 3)
    assert c.post("/check", content=body).json()["tier"] == "standard"
    swap.active = Active(Decider(stricter), {}, "v2")  # alone, these thresholds say light
    r = c.post("/check", content=body).json()
    assert r["tier"] == "standard" and "min_tier:standard" in r["reason"]
    other = _convo("Please look at the logs of the failing job in production, same again " * 3)
    assert c.post("/check", content=other).json()["tier"] == "light"  # other conversation


def test_sticky_tells_conversations_with_the_same_opening_message_apart(metrics: Metrics):
    # Agent clients often open every conversation with the same injected user message.
    c = TestClient(create_app(Decider(load_config()), metrics, sticky=Sticky(sessions=10)))
    opening = "Context: the repo is ./app, follow AGENTS.md"
    heavy = "Investigate the root cause of this deadlock and refactor for concurrency"
    assert c.post("/check", content=_convo(opening, "Reading.", heavy)).json()["tier"] == "heavy"
    r = c.post("/check", content=_convo(opening, "Which file?", "Give me a title for this")).json()
    assert r["tier"] == "light" and "min_tier" not in r["reason"]


def test_sticky_starts_after_the_first_reply(metrics: Metrics):
    cfg = load_config()
    stricter = cfg.model_copy(
        update={"thresholds": cfg.thresholds.model_copy(update={"standard": 3, "heavy": 5})}
    )
    swap = _Swappable(Active(Decider(cfg), {}, ""))
    c = TestClient(create_app(swap, metrics, sticky=Sticky(sessions=10)))  # type: ignore[arg-type]
    first = orjson.dumps(
        {
            "model": "auto",
            "messages": [{"role": "user", "content": "Please look at the failing job " * 8}],
            "tools": [{"type": "function"}],
        }
    )
    assert c.post("/check", content=first).json()["tier"] == "standard"
    swap.active = Active(Decider(stricter), {}, "v2")
    assert c.post("/check", content=first).json()["tier"] == "light"  # nothing remembered


def test_sticky_keeps_the_model_when_the_tier_is_reordered(metrics: Metrics):
    cfg = load_config()
    order = {
        **cfg.tiers,
        Tier.STANDARD: ("claude-sonnet-5", "claude-sonnet-5.5", "gemini-3.8-flash"),
    }
    swap = _Swappable(Active(Decider(cfg), {}, ""))
    c = TestClient(create_app(swap, metrics, sticky=Sticky(sessions=10)))  # type: ignore[arg-type]
    body = _convo("Please look at the logs of the failing job in staging, it is stuck again " * 3)
    assert c.post("/check", content=body).json()["model"] == "claude-sonnet-5.5"
    swap.active = Active(Decider(cfg.model_copy(update={"tiers": order})), {}, "v2")
    r = c.post("/check", content=body).json()
    assert r["model"] == "claude-sonnet-5.5" and r["reason"].endswith("sticky")


def test_sticky_off_by_default_follows_the_reordered_tier(metrics: Metrics):
    cfg = load_config()
    order = {
        **cfg.tiers,
        Tier.STANDARD: ("claude-sonnet-5", "claude-sonnet-5.5", "gemini-3.8-flash"),
    }
    swap = _Swappable(Active(Decider(cfg), {}, ""))
    c = TestClient(create_app(swap, metrics))  # type: ignore[arg-type]
    body = _convo("Please look at the logs of the failing job in staging, it is stuck again " * 3)
    c.post("/check", content=body)
    swap.active = Active(Decider(cfg.model_copy(update={"tiers": order})), {}, "v2")
    assert c.post("/check", content=body).json()["model"] == "claude-sonnet-5"


def test_sticky_heavy_session_keeps_small_cap_requests_on_standard(metrics: Metrics):
    cfg = load_config()
    order = {**cfg.tiers, Tier.HEAVY: ("claude-opus-5", "claude-opus-5.5")}
    swap = _Swappable(Active(Decider(cfg), {}, ""))
    c = TestClient(create_app(swap, metrics, sticky=Sticky(sessions=10)))  # type: ignore[arg-type]
    ask = "Investigate the root cause of this deadlock in the scheduler"

    def post(cap: int | None = None) -> dict[str, object]:
        return c.post("/check", content=_convo(ask, cap=cap)).json()

    first = post()
    assert (first["tier"], first["model"]) == ("heavy", "claude-opus-5.5")
    swap.active = Active(Decider(cfg.model_copy(update={"tiers": order})), {}, "v2")
    # scored heavy, and scored standard (small_output) with heavy remembered: both stay standard
    for cap in (600, 100):
        r = post(cap)
        assert (r["tier"], r["model"]) == ("standard", "claude-sonnet-5.5")
        assert str(r["reason"]).endswith("output_cap:standard")
    # the session's memory is untouched: heavy again, on the model it had before the reorder
    back = post()
    assert (back["tier"], back["model"]) == ("heavy", "claude-opus-5.5")
    assert str(back["reason"]).endswith("sticky")


def test_repeat_flags_an_identical_last_message_after_the_threshold(metrics: Metrics):
    from pinball.config import Repeat

    c = TestClient(create_app(Decider(load_config()), metrics, repeat=Repeat(threshold=3)))
    reasons = [c.post("/check", content=chat("same")).json()["reason"] for _ in range(3)]
    assert [r.endswith("repeat:3") for r in reasons] == [False, False, True]
    assert 'pinball_signals_total{signal="repeat"} 1.0' in c.get("/metrics").text
    other = c.post("/check", content=chat("different")).json()["reason"]
    assert "repeat" not in other


def test_repeat_is_off_by_default_and_counts_per_caller(metrics: Metrics):
    from pinball.config import Repeat

    off = TestClient(create_app(Decider(load_config()), metrics))
    assert all(
        "repeat" not in off.post("/check", content=chat("x")).json()["reason"] for _ in range(6)
    )
    c = TestClient(create_app(Decider(load_config()), Metrics.create(), repeat=Repeat(threshold=2)))
    a = c.post("/check", content=chat("x"), headers={"x-agw-caller": "a"})
    b = c.post("/check", content=chat("x"), headers={"x-agw-caller": "b"})
    assert "repeat" not in a.json()["reason"] + b.json()["reason"]


def test_repeat_window_expires():
    from pinball.config import Repeat
    from pinball.repeat import Repeats

    now = [0.0]
    r = Repeats(Repeat(threshold=2, window_seconds=10), clock=lambda: now[0])
    assert r.hit("c", "t") == 1
    now[0] = 11.0
    assert r.hit("c", "t") == 1
