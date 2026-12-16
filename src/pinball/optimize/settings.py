"""Optimizer settings from the environment, and the price table by provider and model."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Final, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

CALLER: Final = "eval-replay"
JUDGE_CALLER: Final = "eval-replay-judge"
DEFAULT_JUDGES: Final = ("judge-opus", "judge-argon")


class PriceTier(BaseModel):
    """Rates of a request whose prompt is over `context_over` tokens (the whole request)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    context_over: int = Field(ge=0)
    input: float = Field(ge=0)
    output: float = Field(ge=0)


class Price(BaseModel):
    """USD per million tokens, with optional higher rates for longer prompts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input: float = Field(ge=0)
    output: float = Field(ge=0)
    tiers: tuple[PriceTier, ...] = ()

    @model_validator(mode="after")
    def _tiers_rise(self) -> Self:
        # The spend cap reserves a call at its token bound: that is the worst case
        # only while a longer prompt is never cheaper per token.
        over, rate_in, rate_out = -1, self.input, self.output
        for t in self.tiers:
            if t.context_over <= over:
                raise ValueError("tiers must be ordered by rising context_over")
            if t.input < rate_in or t.output < rate_out:
                raise ValueError("a tier's rates must not be below those of a shorter prompt")
            over, rate_in, rate_out = t.context_over, t.input, t.output
        return self

    def rates(self, input_tokens: int) -> tuple[float, float]:
        """(input, output) rates of a request with this many prompt tokens."""
        rate = (self.input, self.output)
        for t in self.tiers:
            if input_tokens > t.context_over:
                rate = (t.input, t.output)
        return rate


# Published rates, USD per million tokens, keyed by provider and then by that
# provider's model id (Copilot ids use dots, Anthropic API ids dashes, OpenRouter
# ids are <vendor>/<model>). A price belongs to the provider that bills it: a
# pair without an entry is priced with the default below, never with another
# provider's rate. These are list rates, not invoices (a Copilot plan's included
# credits are not subtracted); they bound the nightly spend and compare models
# by cost.
#
# Sources, all read on 2026-12-16:
#   copilot:    https://docs.github.com/en/copilot/reference/copilot-billing/models-and-pricing
#   anthropic:  https://platform.claude.com/docs/en/about-claude/pricing
#   openrouter: https://openrouter.ai/api/v1/models (the public model list; its
#               pricing fields are USD per token, multiplied by 1,000,000 here,
#               and a pricing.overrides entry with min_prompt_tokens is a tier;
#               only the four models below are covered)
#
# A model its source lists no rate for is left out. On that date this was the
# case for Copilot's gemini-4-argon, gemini-3.8-flash, claude-opus-5 and
# claude-fable-5. Gateway aliases (the default judges) have no published rate
# either: price them, and any other id, with PINBALL_OPT_PRICES.
#
# Convergence's internal/models/catalog.go holds the same input and output
# rates. tests/test_optimize_prices.py pins a digest of this table and
# convergence pins the same value: change both repos together.
PROVIDER_PRICES: Final[dict[str, dict[str, Price]]] = {
    "copilot": {
        "claude-haiku-4.5": Price(input=1.0, output=5.0),
        "claude-haiku-5.5": Price(
            input=0.10,
            output=0.50,
            tiers=(PriceTier(context_over=100_000, input=0.50, output=2.50),),
        ),
        "claude-sonnet-4.6": Price(input=3.0, output=15.0),
        "claude-sonnet-5": Price(input=2.0, output=10.0),
        "claude-sonnet-5.5": Price(input=2.0, output=10.0),
        "claude-opus-4.8": Price(input=5.0, output=25.0),
        "claude-opus-5.5": Price(input=4.0, output=20.0),
        "claude-fable-5.1": Price(input=10.0, output=50.0),
        "claude-fable-5.2": Price(input=8.0, output=40.0),
        "gemini-4-carbon": Price(input=4.0, output=20.0),
        "gemini-4-hydrogen": Price(input=1.5, output=7.5),
        "gemini-4-neon": Price(input=3.0, output=15.0),
        "kimi-k3": Price(input=3.0, output=15.0),
    },
    "anthropic": {
        "claude-haiku-4-5": Price(input=1.0, output=5.0),
        "claude-haiku-4-5-20251001": Price(input=1.0, output=5.0),
        "claude-haiku-5-5": Price(
            input=0.10,
            output=0.50,
            tiers=(PriceTier(context_over=100_000, input=0.50, output=2.50),),
        ),
        "claude-sonnet-4-5": Price(input=3.0, output=15.0),
        "claude-sonnet-4-5-20250929": Price(input=3.0, output=15.0),
        "claude-sonnet-4-6": Price(input=3.0, output=15.0),
        "claude-sonnet-5": Price(input=2.0, output=10.0),
        "claude-sonnet-5-5": Price(input=2.0, output=10.0),
        "claude-opus-4-5": Price(input=5.0, output=25.0),
        "claude-opus-4-5-20251101": Price(input=5.0, output=25.0),
        "claude-opus-4-6": Price(input=5.0, output=25.0),
        "claude-opus-4-7": Price(input=5.0, output=25.0),
        "claude-opus-4-8": Price(input=5.0, output=25.0),
        "claude-opus-5": Price(input=5.0, output=25.0),
        "claude-opus-5-5": Price(input=4.0, output=20.0),
        "claude-fable-5": Price(input=10.0, output=50.0),
        "claude-fable-5-1": Price(input=10.0, output=50.0),
        "claude-fable-5-2": Price(input=8.0, output=40.0),
    },
    "openrouter": {
        "anthropic/claude-haiku-5.5": Price(
            input=0.10,
            output=0.50,
            tiers=(PriceTier(context_over=100_000, input=0.50, output=2.50),),
        ),
        "anthropic/claude-sonnet-5.5": Price(input=2.0, output=10.0),
        "anthropic/claude-opus-5.5": Price(input=4.0, output=20.0),
        "google/gemini-4-neon": Price(input=3.0, output=15.0),
    },
}
# The packaged pool lists Copilot ids. PINBALL_OPT_PRICE_PROVIDER selects another
# table, or none of them for a provider without one: every id is then priced by
# the PINBALL_OPT_PRICES file or with the default.
DEFAULT_PRICE_PROVIDER: Final = "copilot"
NO_PRICE_PROVIDER: Final = "none"
DEFAULT_PRICES: Final[dict[str, Price]] = PROVIDER_PRICES[DEFAULT_PRICE_PROVIDER]
# An id without an entry is priced above every published rate, so it never looks cheap.
UNKNOWN_PRICE: Final = Price(input=15.0, output=75.0)


class PriceTable(BaseModel):
    """The prices of one provider's models; any other id costs `default`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: str = DEFAULT_PRICE_PROVIDER  # whose published rates `models` starts from
    models: dict[str, Price] = DEFAULT_PRICES
    default: Price = UNKNOWN_PRICE

    def cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        rate_in, rate_out = self.models.get(model, self.default).rates(input_tokens)
        return (input_tokens * rate_in + output_tokens * rate_out) / 1_000_000

    def unpriced(self, models: Iterable[str]) -> list[str]:
        """The ids priced with `default` because the table has no entry for them."""
        return sorted({m for m in models if m not in self.models})


class _PriceFile(BaseModel):
    """PINBALL_OPT_PRICES: entries laid over the provider's table, and the default."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    models: dict[str, Price] = {}
    default: Price = UNKNOWN_PRICE


def load_prices(path: Path | None, provider: str = DEFAULT_PRICE_PROVIDER) -> PriceTable:
    """The provider's published rates, with a YAML file
    `{models: {id: {input, output, tiers}}, default: {...}}` on top."""
    tables = {**PROVIDER_PRICES, NO_PRICE_PROVIDER: {}}
    if provider not in tables:
        known = ", ".join(sorted(tables))
        raise ValueError(f"PINBALL_OPT_PRICE_PROVIDER: no price table for {provider!r} ({known})")
    base = tables[provider]
    if path is None:
        return PriceTable(provider=provider, models=base)
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    override = _PriceFile.model_validate(raw)
    return PriceTable(
        provider=provider, models={**base, **override.models}, default=override.default
    )


class RankSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    min_samples: int = Field(default=10, ge=1)  # non-agentic agreed comparisons
    shrink_k: float = Field(default=20.0, ge=0)  # pseudo-samples of the current-order prior
    prior_top: float = Field(default=0.75, ge=0, le=1)  # prior quality of position 0
    prior_step: float = Field(default=0.05, ge=0)  # prior drop per position
    cost_weight: float = Field(default=0.1, ge=0)  # penalty per (cost / tier median cost)
    margin: float = Field(default=0.02, ge=0)  # score gap needed to swap neighbours
    max_moves: int = Field(default=2, ge=0)  # adjacent swaps per tier per night
    agentic_share_high: float = Field(default=0.5, ge=0, le=1)
    agentic_max_moves: int = Field(default=1, ge=0)


class RevertSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    hours: float = Field(default=6.0, gt=0)
    error_margin: float = Field(default=0.5, ge=0)  # relative rise in non-2xx share
    error_floor: float = Field(default=0.01, ge=0)  # absolute rise that is always noise
    cost_margin: float = Field(default=0.25, ge=0)  # relative rise in cost per request
    min_requests: int = Field(default=50, ge=1)  # per window


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    db_dsn: str = ""
    gateway_url: str = ""
    gateway_timeout: float = Field(default=300.0, gt=0)
    budget_usd: float = Field(default=20.0, ge=0)
    overlay_path: Path | None = None
    config_path: Path | None = None
    audit_path: Path | None = None
    state_path: Path | None = None
    judges: tuple[str, ...] = DEFAULT_JUDGES
    model_prefix: str = ""  # candidates reach the gateway as <prefix><pool-id>
    workers: int = Field(default=4, ge=1)
    pair_deadline: float = Field(default=180.0, gt=0)  # seconds per (sample, candidate)
    tier_weights: dict[str, float] = {}  # budget share per tier; missing tier: 1.0
    prices: PriceTable = PriceTable()
    rank: RankSettings = RankSettings()
    revert: RevertSettings = RevertSettings()

    @property
    def audit_file(self) -> Path | None:
        if self.audit_path is not None or self.overlay_path is None:
            return self.audit_path
        return self.overlay_path.with_name("optimize-audit.jsonl")

    @property
    def state_file(self) -> Path | None:
        if self.state_path is not None or self.overlay_path is None:
            return self.state_path
        return self.overlay_path.with_name(self.overlay_path.name + ".state.json")


_RANK_ENV: Final = {
    "PINBALL_OPT_MIN_SAMPLES": "min_samples",
    "PINBALL_OPT_SHRINK_K": "shrink_k",
    "PINBALL_OPT_COST_WEIGHT": "cost_weight",
    "PINBALL_OPT_SWAP_MARGIN": "margin",
    "PINBALL_OPT_MAX_MOVES": "max_moves",
    "PINBALL_OPT_AGENTIC_SHARE_HIGH": "agentic_share_high",
    "PINBALL_OPT_AGENTIC_MAX_MOVES": "agentic_max_moves",
}
_REVERT_ENV: Final = {
    "PINBALL_OPT_REVERT_HOURS": "hours",
    "PINBALL_OPT_REVERT_ERROR_MARGIN": "error_margin",
    "PINBALL_OPT_REVERT_ERROR_FLOOR": "error_floor",
    "PINBALL_OPT_REVERT_COST_MARGIN": "cost_margin",
    "PINBALL_OPT_REVERT_MIN_REQUESTS": "min_requests",
}
_TOP_ENV: Final = {
    "PINBALL_OPT_DB_DSN": "db_dsn",
    "PINBALL_OPT_GATEWAY_URL": "gateway_url",
    "PINBALL_OPT_GATEWAY_TIMEOUT": "gateway_timeout",
    "PINBALL_OPT_BUDGET_USD": "budget_usd",
    "PINBALL_OVERLAY_PATH": "overlay_path",
    "PINBALL_CONFIG": "config_path",
    "PINBALL_OPT_AUDIT_PATH": "audit_path",
    "PINBALL_OPT_STATE_PATH": "state_path",
    "PINBALL_OPT_WORKERS": "workers",
    "PINBALL_OPT_MODEL_PREFIX": "model_prefix",
    "PINBALL_OPT_PAIR_DEADLINE": "pair_deadline",
}


def _pick(env: Mapping[str, str], names: Mapping[str, str]) -> dict[str, str]:
    return {field: env[var] for var, field in names.items() if env.get(var)}


def settings_from_env(env: Mapping[str, str]) -> Settings:
    data: dict[str, object] = dict(_pick(env, _TOP_ENV))
    data["rank"] = RankSettings.model_validate(_pick(env, _RANK_ENV))
    data["revert"] = RevertSettings.model_validate(_pick(env, _REVERT_ENV))
    if env.get("PINBALL_OPT_JUDGES"):
        data["judges"] = tuple(j for j in env["PINBALL_OPT_JUDGES"].split(",") if j)
    if env.get("PINBALL_OPT_TIER_WEIGHTS"):  # light=1,standard=1,heavy=2
        pairs = (w.partition("=") for w in env["PINBALL_OPT_TIER_WEIGHTS"].split(",") if w)
        data["tier_weights"] = {t.strip(): v for t, _, v in pairs}
    prices = env.get("PINBALL_OPT_PRICES")
    provider = env.get("PINBALL_OPT_PRICE_PROVIDER") or DEFAULT_PRICE_PROVIDER
    data["prices"] = load_prices(Path(prices) if prices else None, provider)
    return Settings.model_validate(data)
