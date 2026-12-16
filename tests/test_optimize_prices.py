"""The optimizer price table: published rates by provider and model."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError
from test_optimize import run, traffic

from pinball.optimize.settings import (
    DEFAULT_PRICE_PROVIDER,
    DEFAULT_PRICES,
    NO_PRICE_PROVIDER,
    PROVIDER_PRICES,
    UNKNOWN_PRICE,
    Price,
    PriceTable,
    PriceTier,
    load_prices,
    settings_from_env,
)

# SHA-256 of canonical_table(). Convergence pins the same value for the table its
# insights estimates use (TestPriceTableDigest in internal/insights/cost_test.go),
# which keeps the two tables in sync without either test suite reaching the network.
# When a price changes, change both tables and both digests.
PRICE_TABLE_DIGEST = "8144695c0bc9c4cfca48958b5218529fef1944e7da00997d6b83526f445763b7"
M = 1_000_000


def _num(x: float) -> str:
    return f"{x:.6f}".rstrip("0").rstrip(".")


def canonical_table() -> str:
    """One sorted line per pair: `provider/model input output[ >context_over input output]`."""
    lines = []
    for provider, models in PROVIDER_PRICES.items():
        for model, price in models.items():
            parts = [f"{provider}/{model}", _num(price.input), _num(price.output)]
            for tier in price.tiers:
                parts += [f">{tier.context_over}", _num(tier.input), _num(tier.output)]
            lines.append(" ".join(parts))
    return "\n".join(sorted(lines)) + "\n"


def write_prices(tmp_path: Path, doc: dict[str, Any]) -> Path:
    path = tmp_path / "my-prices.yaml"
    path.write_text(yaml.safe_dump(doc))
    return path


def test_price_table_digest_matches_convergence():
    text = canonical_table()
    assert hashlib.sha256(text.encode()).hexdigest() == PRICE_TABLE_DIGEST, (
        "update convergence's internal/models/catalog.go and both pinned digests together."
        f" Canonical table:\n{text}"
    )


def test_default_table_is_the_copilot_one():
    assert DEFAULT_PRICE_PROVIDER == "copilot"
    assert DEFAULT_PRICES is PROVIDER_PRICES["copilot"]
    for table in (PriceTable(), load_prices(None), settings_from_env({}).prices):
        assert (table.provider, table.models, table.default) == (
            "copilot",
            PROVIDER_PRICES["copilot"],
            UNKNOWN_PRICE,
        )
    # an empty variable is an unset one, as for every other optimizer setting
    assert settings_from_env({"PINBALL_OPT_PRICE_PROVIDER": ""}).prices.provider == "copilot"


@pytest.mark.parametrize(
    ("provider", "model"),
    [("anthropic", "claude-opus-5-5"), ("openrouter", "anthropic/claude-opus-5.5")],
)
def test_provider_from_the_environment(provider: str, model: str):
    table = settings_from_env({"PINBALL_OPT_PRICE_PROVIDER": provider}).prices
    assert table.provider == provider and table.models == PROVIDER_PRICES[provider]
    assert table.cost(model, M, M) == pytest.approx(4 + 20)


def test_unknown_provider_is_refused():
    wanted = (
        r"PINBALL_OPT_PRICE_PROVIDER: no price table for 'openai' "
        r"\(anthropic, copilot, none, openrouter\)"
    )
    with pytest.raises(ValueError, match=wanted):
        settings_from_env({"PINBALL_OPT_PRICE_PROVIDER": "openai"})


def test_provider_none_prices_only_what_the_file_lists(tmp_path: Path):
    table = settings_from_env({"PINBALL_OPT_PRICE_PROVIDER": NO_PRICE_PROVIDER}).prices
    assert (table.provider, table.models, table.default) == ("none", {}, UNKNOWN_PRICE)
    assert table.cost("claude-opus-5.5", M, M) == pytest.approx(15 + 75)  # no Copilot rate
    path = write_prices(tmp_path, {"models": {"gpt-9": {"input": 2, "output": 8}}})
    table = load_prices(path, NO_PRICE_PROVIDER)
    assert table.cost("gpt-9", M, M) == pytest.approx(10)
    assert table.unpriced(["gpt-9", "claude-opus-5.5"]) == ["claude-opus-5.5"]


@pytest.mark.parametrize(
    ("provider", "priced", "other_spelling"),
    [
        ("copilot", "claude-opus-5.5", "claude-opus-5-5"),
        ("anthropic", "claude-opus-5-5", "claude-opus-5.5"),
        ("openrouter", "anthropic/claude-opus-5.5", "claude-opus-5.5"),
    ],
)
def test_a_pair_without_an_entry_never_gets_another_providers_rate(
    provider: str, priced: str, other_spelling: str
):
    table = load_prices(None, provider)
    assert table.cost(priced, M, M) == pytest.approx(4 + 20)
    # the other providers' ids are not in this table, whatever they cost there
    others = {m for p, models in PROVIDER_PRICES.items() if p != provider for m in models}
    for model in (other_spelling, *sorted(others - set(table.models))):
        assert table.cost(model, M, M) == pytest.approx(15 + 75)
    assert table.unpriced([priced, "claude-opus-9", priced, "judge-opus"]) == [
        "claude-opus-9",
        "judge-opus",
    ]


def test_unknown_price_is_not_below_any_published_rate():
    for models in PROVIDER_PRICES.values():
        for model, price in models.items():
            for rate_in, rate_out in [(price.input, price.output)] + [
                (t.input, t.output) for t in price.tiers
            ]:
                assert rate_in <= UNKNOWN_PRICE.input and rate_out <= UNKNOWN_PRICE.output, model


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("copilot", "claude-haiku-5.5"),
        ("anthropic", "claude-haiku-5-5"),
        ("openrouter", "anthropic/claude-haiku-5.5"),
    ],
)
def test_prompt_length_tier(provider: str, model: str):
    price = PROVIDER_PRICES[provider][model]
    assert price.rates(100_000) == (0.10, 0.50)  # the threshold itself is the base tier
    assert price.rates(100_001) == (0.50, 2.50)  # the whole request, not only the excess
    table = load_prices(None, provider)
    assert table.cost(model, 100_000, 1_000) == pytest.approx(0.0105)
    assert table.cost(model, 100_001, 1_000) == pytest.approx(0.0525005)


def test_cost_never_falls_with_the_prompt_length():
    # Budget.reserve prices a call at its token bound: that must be the worst case.
    steps = [0, 1, 99_999, 100_000, 100_001, 200_000, 1_000_000]
    for provider in PROVIDER_PRICES:
        table = load_prices(None, provider)
        for model in table.models:
            costs = [table.cost(model, n, 4_096) for n in steps]
            assert costs == sorted(costs), (provider, model)


@pytest.mark.parametrize(
    "tiers",
    [
        [{"context_over": 100, "input": 0.5, "output": 5}],  # input below the base rate
        [{"context_over": 100, "input": 2, "output": 1}],  # output below the base rate
        [
            {"context_over": 200, "input": 2, "output": 4},
            {"context_over": 100, "input": 3, "output": 5},
        ],  # not ordered
        [
            {"context_over": 100, "input": 2, "output": 4},
            {"context_over": 100, "input": 3, "output": 5},
        ],  # same threshold twice
        [
            {"context_over": 100, "input": 3, "output": 5},
            {"context_over": 200, "input": 2, "output": 5},
        ],  # falls again
        [{"context_over": -1, "input": 2, "output": 4}],
        [{"context_over": 100, "input": 2, "output": 4, "cache": 1}],  # unknown key
    ],
)
def test_tiers_must_rise(tiers: list[dict[str, float]]):
    with pytest.raises(ValidationError):
        Price.model_validate({"input": 1, "output": 2, "tiers": tiers})


def test_several_tiers_pick_the_highest_one_reached():
    price = Price(
        input=1,
        output=2,
        tiers=(
            PriceTier(context_over=100, input=2, output=4),
            PriceTier(context_over=200, input=2, output=5),
        ),
    )
    assert [price.rates(n) for n in (100, 101, 200, 201)] == [(1, 2), (2, 4), (2, 4), (2, 5)]


def test_price_file_is_laid_over_the_provider_table(tmp_path: Path):
    path = write_prices(
        tmp_path,
        {
            "models": {
                "judge-opus": {"input": 4, "output": 20},  # the format before tiers
                "claude-opus-5.5": {"input": 1, "output": 2},
                "long": {
                    "input": 1,
                    "output": 2,
                    "tiers": [{"context_over": 10, "input": 3, "output": 4}],
                },
            },
            "default": {"input": 7, "output": 9},
        },
    )
    table = load_prices(path)
    assert table.provider == "copilot"
    assert table.cost("judge-opus", M, M) == pytest.approx(24)
    assert table.cost("claude-opus-5.5", M, M) == pytest.approx(3)  # the file wins
    assert table.cost("claude-sonnet-5.5", M, M) == pytest.approx(12)  # the rest stays
    assert table.cost("long", 10, M) == pytest.approx(2.00001)
    assert table.cost("long", 11, M) == pytest.approx(4.000033)
    assert table.cost("nobody", M, M) == pytest.approx(16)
    assert table.unpriced(["judge-opus", "long", "nobody"]) == ["nobody"]


@pytest.mark.parametrize("doc", [{"default": {"input": 1, "output": 1}}, {}, None])
def test_price_file_without_models_keeps_the_selected_provider(tmp_path: Path, doc: Any):
    path = tmp_path / "my-prices.yaml"
    path.write_text("" if doc is None else yaml.safe_dump(doc))
    table = load_prices(path, "anthropic")
    assert table.provider == "anthropic" and table.models == PROVIDER_PRICES["anthropic"]
    assert "claude-opus-5.5" not in table.models  # a Copilot id
    assert table.default == (Price(input=1, output=1) if doc else UNKNOWN_PRICE)
    env = {"PINBALL_OPT_PRICES": str(path), "PINBALL_OPT_PRICE_PROVIDER": "anthropic"}
    assert settings_from_env(env).prices == table


@pytest.mark.parametrize(
    "doc",
    [
        {"modles": {}},
        {"provider": "anthropic"},  # the provider comes from the environment
        {"models": {"m": {"input": 1}}},
        {"models": {"m": {"input": -1, "output": 1}}},
        {"models": {"m": {"input": 1, "output": 1, "cache_read": 0.1}}},
    ],
)
def test_price_file_is_validated(tmp_path: Path, doc: dict[str, Any]):
    with pytest.raises(ValidationError):
        load_prices(write_prices(tmp_path, doc))


def test_dry_run_names_the_provider_and_the_ids_without_a_price(tmp_path: Path):
    code, out = run(tmp_path, ["run", "--dry-run", "--per-tier", "10"], traffic(), None)
    plan = json.loads(out)
    assert code == 0 and plan["prices_are_estimates"] is True
    assert plan["price_provider"] == "copilot"
    assert plan["unpriced_models"] == ["judge-argon", "judge-opus", "s2", "s3"]

    path = write_prices(
        tmp_path,
        {"models": {m: {"input": 1, "output": 1} for m in ("judge-argon", "judge-opus", "s2")}},
    )
    env = {"PINBALL_OPT_PRICES": str(path), "PINBALL_OPT_PRICE_PROVIDER": "anthropic"}
    code, out = run(tmp_path, ["run", "--dry-run", "--per-tier", "10"], traffic(), None, **env)
    plan = json.loads(out)
    assert code == 0 and plan["price_provider"] == "anthropic"
    assert plan["unpriced_models"] == ["s3"]
