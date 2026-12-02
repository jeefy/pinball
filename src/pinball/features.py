"""Request body -> Features, for OpenAI chat completions, Anthropic Messages and
OpenAI Responses bodies alike.

Only counts and the text of user-authored messages leave this module. Tool
output, tool arguments, assistant turns and system prompts are measured
(prompt-size estimate) but never scored: an agent's `cat` of a file full of
the word "refactor" must not change the tier.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final

import orjson

type Json = dict[str, Json] | list[Json] | str | int | float | bool | None

# Roughly what one image costs on Copilot's Claude models (a ~1 MP image).
IMAGE_TOKENS = 1600
CHARS_PER_TOKEN = 3.5
THINKING_HIGH_BUDGET = 16000


class Effort(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


_EFFORT_WORDS: dict[str, Effort] = {
    "none": Effort.LOW,
    "minimal": Effort.LOW,
    "low": Effort.LOW,
    "medium": Effort.MEDIUM,
    "high": Effort.HIGH,
    "xhigh": Effort.HIGH,
    "max": Effort.HIGH,
}


@dataclass(frozen=True, slots=True)
class BodyError(Exception):
    """The body is not a JSON object; the caller falls back to the gateway default."""

    reason: str

    def __str__(self) -> str:
        return self.reason


@dataclass(frozen=True, slots=True)
class Features:
    model: str
    user_texts: tuple[str, ...]
    text_chars: int
    images: int
    tools: int
    tools_chars: int
    effort: Effort | None
    max_output_tokens: int | None
    structured: bool
    api: str = ""  # chat, responses or messages ("" = unknown)
    effort_word: str | None = None  # top-level reasoning_effort as sent
    # Text and ids of the first reply and the message after it ("" before the first
    # reply); with the first user message it tells conversations apart (stickiness).
    opening: str = ""
    # Digest of the last message or item (what the client just sent); identical
    # digests from one caller in a short span mean a loop or a retry (repeat detector).
    tail: str = ""

    @property
    def est_prompt_tokens(self) -> int:
        chars = self.text_chars + self.tools_chars
        return int(chars / CHARS_PER_TOKEN) + self.images * IMAGE_TOKENS


@dataclass(slots=True)
class _Acc:
    """Mutable accumulator for one walk over the body."""

    user_texts: list[str] = field(default_factory=list)
    text_chars: int = 0
    images: int = 0


def parse(body: bytes) -> Features:
    try:
        doc: Json = orjson.loads(body)
    except orjson.JSONDecodeError as e:
        raise BodyError("body is not JSON") from e
    if not isinstance(doc, dict):
        raise BodyError("body is not a JSON object")

    acc = _Acc()
    _walk_system(doc.get("system"), acc)
    _walk_system(doc.get("instructions"), acc)
    _walk_messages(doc.get("messages"), acc)
    _walk_messages(doc.get("input"), acc)

    tools = doc.get("tools") or doc.get("functions")
    tools_list = tools if isinstance(tools, list) else []
    model = doc.get("model")
    return Features(
        model=model if isinstance(model, str) else "",
        user_texts=tuple(acc.user_texts),
        text_chars=acc.text_chars,
        images=acc.images,
        tools=len(tools_list),
        tools_chars=len(orjson.dumps(tools_list)) if tools_list else 0,
        effort=_effort(doc),
        max_output_tokens=_max_output_tokens(doc),
        structured=_structured(doc),
        api=_api(doc),
        effort_word=_effort_word(doc),
        opening=_opening(doc.get("messages")) or _opening(doc.get("input")),
        tail=_tail(doc.get("messages")) or _tail(doc.get("input")),
    )


def _tail(value: Json) -> str:
    if not isinstance(value, list) or not value:
        return ""
    return hashlib.sha256(orjson.dumps(value[-1])).hexdigest()[:32]


_ID_KEYS: Final = ("id", "call_id", "tool_use_id", "tool_call_id")


def _opening(value: Json) -> str:
    """Text and ids of the first reply and the message after it, or "" before a reply.

    Written text plus tool-call ids (unique per conversation). Tool output is left
    out, since clients may trim old results. The message after the reply tells apart
    chats that open with the same exchange ("hi" -> "Hello!").
    """
    if not isinstance(value, list):
        return ""
    first = next((i for i, item in enumerate(value) if _is_reply(item)), None)
    if first is None:
        return ""
    marks: list[str] = []
    for item in value[first : first + 2]:
        _marks(item, marks)
    return "\n".join(marks)


def _is_reply(item: Json) -> bool:
    match item:
        case {"role": "assistant"} | {"type": "function_call"}:
            return True
        case _:
            return False


def _marks(item: Json, out: list[str]) -> None:
    """Written text and ids of one message or item (its blocks and tool calls included)."""
    if not isinstance(item, dict):
        return
    content, calls = item.get("content"), item.get("tool_calls")
    if item.get("role") in ("user", "assistant"):
        _content(content, _Acc(), out)
    parts = [item, *(content if isinstance(content, list) else ())]
    for part in (*parts, *(calls if isinstance(calls, list) else ())):
        if isinstance(part, dict):
            out.extend(str(part[k]) for k in _ID_KEYS if isinstance(part.get(k), str))


def _api(doc: dict[str, Json]) -> str:
    if "messages" in doc:
        # Anthropic Messages carries a top-level system or anthropic_version.
        return "messages" if "system" in doc or "anthropic_version" in doc else "chat"
    if "input" in doc or "instructions" in doc:
        return "responses"
    return ""


def _effort_word(doc: dict[str, Json]) -> str | None:
    match doc:
        case {"reasoning_effort": str(word)}:
            return word.lower()
        case {"reasoning": {"effort": str(word)}}:
            return word.lower()
        case _:
            return None


def _walk_system(value: Json, acc: _Acc) -> None:
    match value:
        case str(s):
            acc.text_chars += len(s)
        case list(blocks):
            for b in blocks:
                _block(b, acc, None)
        case _:
            pass


def _walk_messages(value: Json, acc: _Acc) -> None:
    match value:
        case str(s):
            # Responses API shorthand: `input` is the user's message.
            acc.text_chars += len(s)
            if s.strip():
                acc.user_texts.append(s)
        case list(items):
            for item in items:
                _message(item, acc)
        case _:
            pass


def _message(item: Json, acc: _Acc) -> None:
    match item:
        case {"role": "user", **rest}:
            texts: list[str] = []
            _content(rest.get("content"), acc, texts)
            joined = "\n".join(t for t in texts if t.strip())
            if joined:
                acc.user_texts.append(joined)
        case {"role": str(), **rest}:
            _content(rest.get("content"), acc, None)
            _measure(rest.get("tool_calls"), acc)
        case dict():
            # Responses API items without a role (function_call, *_output, reasoning).
            _block(item, acc, None)
        case _:
            pass


def _content(content: Json, acc: _Acc, user: list[str] | None) -> None:
    match content:
        case str(s):
            acc.text_chars += len(s)
            if user is not None:
                user.append(s)
        case list(blocks):
            for b in blocks:
                _block(b, acc, user)
        case _:
            pass


def _block(block: Json, acc: _Acc, user: list[str] | None) -> None:
    """One content block. `user` collects user-authored text; None elsewhere."""
    match block:
        case str(s):
            acc.text_chars += len(s)
            if user is not None:
                user.append(s)
        case {"type": "text" | "input_text" | "output_text", "text": str(t)}:
            acc.text_chars += len(t)
            if user is not None:
                user.append(t)
        case {"type": "image_url" | "image" | "input_image"}:
            acc.images += 1
        case {"type": "tool_result", **rest}:
            _content(rest.get("content"), acc, None)
        case {"type": "function_call_output", **rest}:
            _content(rest.get("output"), acc, None)
        case {"type": "thinking", "thinking": str(t)}:
            acc.text_chars += len(t)
        case {"type": "document" | "file" | "audio" | "input_audio"}:
            acc.images += 1
        case {"type": "tool_use", **rest}:
            _measure(rest.get("input"), acc)
        case {"type": "function_call", **rest}:
            _measure(rest.get("arguments"), acc)
        case _:
            pass


def _measure(value: Json, acc: _Acc) -> None:
    match value:
        case None:
            pass
        case str(s):
            acc.text_chars += len(s)
        case _:
            acc.text_chars += len(orjson.dumps(value))


def _effort(doc: dict[str, Json]) -> Effort | None:
    match doc:
        case {"reasoning_effort": str(word)}:
            return _EFFORT_WORDS.get(word.lower())
        case {"reasoning": {"effort": str(word)}}:
            return _EFFORT_WORDS.get(word.lower())
        case {"output_config": {"effort": str(word)}}:
            return _EFFORT_WORDS.get(word.lower())
        case {"thinking_config": {"thinking_budget": int(budget)}}:
            return Effort.HIGH if budget >= THINKING_HIGH_BUDGET else Effort.MEDIUM
        case {"thinking": {"budget_tokens": int(budget)}}:
            return Effort.HIGH if budget >= THINKING_HIGH_BUDGET else Effort.MEDIUM
        case {"thinking": {"type": "enabled", "budget_tokens": int(budget)}}:
            return Effort.HIGH if budget >= THINKING_HIGH_BUDGET else Effort.MEDIUM
        case _:
            return None


def _max_output_tokens(doc: dict[str, Json]) -> int | None:
    for key in ("max_completion_tokens", "max_output_tokens", "max_tokens"):
        value = doc.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _structured(doc: dict[str, Json]) -> bool:
    match doc:
        case {"response_format": {"type": "json_object" | "json_schema"}}:
            return True
        case {"text": {"format": {"type": "json_object" | "json_schema"}}}:
            return True
        case _:
            return False
