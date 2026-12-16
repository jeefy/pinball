"""Features -> Decision: a tier from heuristic signals, then a model that fits.

Stickiness without state: the per-message part of the score is the maximum
over every user-authored message in the conversation. Conversations only grow,
so that maximum never falls and a session never steps down a tier (no prompt
cache thrash). It can step up when the user asks for something harder. The
context-window fit and the context-size signal are monotonic for the same
reason (estimated prompt tokens only grow). Both replicas compute
the same answer for the same body.

One request can still be served lower: an output cap too small for a heavy
answer (scoring.heavy_min_output_tokens) keeps that request under heavy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final, assert_never

from pinball.config import (
    TIER_ORDER,
    Config,
    Scoring,
    Tier,
    WrappedUserMessage,
    keyword_entries,
    keyword_pattern,
)
from pinball.features import Effort, Features

_CODE: Final = re.compile(
    r"```|Traceback \(most recent call last\)|\bpanic: |^\s+at [\w.$<>]+\(",
    re.MULTILINE,
)

# reasoning_effort words, lowest to highest; none/minimal are raised to a model's lowest.
_EFFORT_RANK: Final = ("low", "medium", "high", "xhigh", "max")
_NO_EFFORT: Final = ("none", "minimal")


@dataclass(frozen=True, slots=True)
class Decision:
    model: str
    tier: Tier
    score: int
    signals: tuple[str, ...]
    est_tokens: int
    # reasoning_effort for the upstream; None = send no field (client sent none, or the
    # model rejects the field).
    reasoning_effort: str | None = None

    @property
    def reason(self) -> str:
        return ",".join(self.signals) or "none"


@dataclass(frozen=True, slots=True)
class _MessageScore:
    score: int
    signals: tuple[str, ...]


class Decider:
    def __init__(self, config: Config) -> None:
        self._config = config
        self._heavy = keyword_pattern(config.heavy_keywords)
        self._light = keyword_pattern(config.light_keywords)
        self._heavy_words = keyword_entries(config.heavy_keywords)
        self._light_words = keyword_entries(config.light_keywords)
        self._largest = max(config.models, key=lambda n: config.models[n].prompt_tokens)

    def decide(
        self,
        features: Features,
        hint: Tier | None = None,
        floor: Tier | None = None,
        prefer: str | None = None,
        remembered: Tier | None = None,
    ) -> Decision:
        """`floor`: the least tier the caller accepts (header). Stickiness: `remembered`,
        the tier the conversation was served on, is a floor too, and `prefer` is a model
        to keep if it is in the chosen tier and still fits."""
        texts = [_unwrap(t, self._config.wrapped_user_messages) for t in features.user_texts]
        message = max(
            (self._score_message(t) for t in texts if t is not None),
            key=lambda m: m.score,
            default=_MessageScore(0, ()),
        )
        request_score, request_signals = _score_request(features, self._config.scoring)
        score = message.score + request_score
        signals = [*message.signals, *request_signals]
        if any(t != u for t, u in zip(texts, features.user_texts, strict=True)):
            signals.append("wrapped")

        if hint is None:
            scored = self._tier_for(score)
            tier = _higher(scored, remembered)
            if tier is Tier.HEAVY and self._output_capped(features):
                # The score and the session's memory stop below heavy; a header still gets there.
                tier = Tier.STANDARD
                scored = min(scored, tier, key=TIER_ORDER.index)
                signals.append("output_cap:standard")
            tier = _higher(tier, floor)
            if tier is not scored:
                signals.append(f"min_tier:{tier}")
        else:
            tier = hint
            signals.append(f"hint:{hint}")

        est = features.est_prompt_tokens
        word = features.effort_word
        # Prefer a model that accepts the word; none/minimal are raised below, so they
        # never rule a model out, and when no model accepts the word it is clamped instead.
        wanted = None if word in _NO_EFFORT else word
        images = features.images > 0
        model, fit = self._pick(tier, est, images, features.api, wanted)
        if wanted is not None and not self._config.models[model].serves(features.api, wanted):
            wanted = None  # no model accepts it: clamped on the tier's model below
            model, fit = self._pick(tier, est, images, features.api)
        if (
            prefer
            and prefer != model
            and self._keeps(tier, prefer, est, images, features.api, wanted)
        ):
            model, fit = prefer, "sticky"
        if fit:
            signals.append(fit)
        effort = self._effort_for(model, word)
        return Decision(model, tier, score, tuple(signals), est, effort)

    def _effort_for(self, model: str, word: str | None) -> str | None:
        """The client's effort made acceptable to `model`; the routing signal is untouched."""
        accepted = self._config.models[model].efforts
        if word is None or accepted is None or word in accepted:
            return word  # nothing sent, unknown model, or already accepted
        ranked = [e for e in _EFFORT_RANK if e in accepted]
        if not ranked:
            return None  # the model rejects the field
        if word in _NO_EFFORT:
            return ranked[0]
        if word not in _EFFORT_RANK:
            return word  # unknown word: not ours to judge
        # nearest accepted word at or below the request, else the lowest accepted
        below = [e for e in ranked if _EFFORT_RANK.index(e) <= _EFFORT_RANK.index(word)]
        return below[-1] if below else ranked[0]

    def _tier_for(self, score: int) -> Tier:
        t = self._config.thresholds
        if score >= t.heavy:
            return Tier.HEAVY
        if score >= t.standard:
            return Tier.STANDARD
        return Tier.LIGHT

    def _output_capped(self, features: Features) -> bool:
        """The request leaves less output room than a heavy answer needs: reasoning counts
        against the cap, so a heavy model can use it up before it writes anything."""
        cap = features.max_output_tokens
        return cap is not None and 0 < cap < self._config.scoring.heavy_min_output_tokens

    def _keeps(
        self, tier: Tier, name: str, est_tokens: int, images: bool, api: str, effort: str | None
    ) -> bool:
        """`name` may stay (stickiness): still in `tier` (it may have left the pool after
        a reload), its window and inputs fit, and it serves the request like _pick needs."""
        cfg = self._config
        if name not in cfg.tier_models(tier):
            return False
        spec = cfg.models[name]
        return (
            est_tokens <= spec.prompt_tokens * cfg.headroom
            and (spec.vision or not images)
            and spec.serves(api, effort)
        )

    def _pick(
        self,
        tier: Tier,
        est_tokens: int,
        images: bool,
        api: str = "",
        effort: str | None = None,
    ) -> tuple[str, str]:
        """First model in `tier` (then higher, then lower tiers) that fits and serves the request.

        Window and vision first; a model that cannot serve the API shape or the
        reasoning_effort word is skipped. Lower tiers are a last resort so a
        request a whole tier cannot serve still lands on a model that can.
        """
        cfg = self._config
        primary = cfg.tier_models(tier)[0]
        i = TIER_ORDER.index(tier)
        order = (*TIER_ORDER[i:], *reversed(TIER_ORDER[:i]))
        for t in order:
            for name in cfg.tier_models(t):
                spec = cfg.models[name]
                if (
                    est_tokens <= spec.prompt_tokens * cfg.headroom
                    and (spec.vision or not images)
                    and spec.serves(api, effort)
                ):
                    return name, "" if name == primary else f"fit:{name}"
        return self._largest, f"fit:{self._largest}"

    def _score_message(self, text: str) -> _MessageScore:
        s = self._config.scoring
        score = 0
        signals: list[str] = []
        code = _CODE.search(text) is not None
        if code:
            score += s.code
            signals.append("code")

        heavy = sorted(
            {_listed(m, self._heavy_words) for m in self._heavy.finditer(text)}
            if self._heavy
            else ()
        )
        if heavy:
            counted = heavy[: s.max_heavy_keywords]
            score += s.heavy_keyword * len(counted)
            signals.extend(f"kw:{w}" for w in counted)

        n = len(text)
        if n >= s.very_long_chars:
            score += s.very_long
            signals.append("very_long")
        elif n >= s.long_chars:
            score += s.long
            signals.append("long")

        light = self._light.search(text) if self._light else None
        if light:
            score += s.light_keyword
            signals.append(f"light:{_listed(light, self._light_words)}")
        if n < s.short_chars and not code and not heavy:
            score += s.short
            signals.append("short")
        return _MessageScore(score, tuple(signals))


def _higher(tier: Tier, other: Tier | None) -> Tier:
    return tier if other is None else max(tier, other, key=TIER_ORDER.index)


def _listed(match: re.Match[str], words: tuple[str, ...]) -> str:
    """The listed keyword behind a keyword_pattern() match (`migrier*`, not `migrierten`)."""
    i = match.lastindex
    return (words[i - 1] if i else match.group(0)).lower()


def _unwrap(text: str, wrappers: tuple[WrappedUserMessage, ...]) -> str | None:
    """The part of a user message to score: all of it, the instruction inside
    client scaffolding, or None when the scaffolding carries no instruction."""
    for w in wrappers:
        if not text.startswith(w.prefix):
            continue
        for marker in w.instruction_markers:
            i = text.rfind(marker)
            if i >= 0:
                rest = text[i + len(marker) :]
                if w.instruction_end:
                    rest = rest.split(w.instruction_end, 1)[0]
                return rest.strip() or None
        return None
    return text


def _score_request(features: Features, s: Scoring) -> tuple[int, list[str]]:
    score = 0
    signals: list[str] = []
    if features.tools:
        score += s.tools
        signals.append("tools")
    match features.effort:
        case Effort.HIGH:
            score += s.effort_high
            signals.append("effort:high")
        case Effort.LOW:
            score += s.effort_low
            signals.append("effort:low")
        case Effort.MEDIUM | None:
            pass
        case unreachable:
            assert_never(unreachable)
    if (
        features.max_output_tokens is not None
        and features.max_output_tokens <= s.small_output_tokens
    ):
        score += s.small_output
        signals.append("small_output")
    if features.structured:
        score += s.structured
        signals.append("structured")
    est = features.est_prompt_tokens
    if s.very_large_context_tokens is not None and est >= s.very_large_context_tokens:
        score += s.very_large_context
        signals.append("context:very_large")
    elif s.large_context_tokens is not None and est >= s.large_context_tokens:
        score += s.large_context
        signals.append("context:large")
    return score, signals
