import pytest

from ibf.llm.compliance import validate_translation_days
from ibf.llm.settings import LLMSettings
from ibf.pipeline import executor
from ibf.config.models import ForecastConfig, LocationConfig, AreaConfig
from ibf.pipeline.executor import _location_translation_language, _area_translation_language


def test_translation_language_precedence() -> None:
    config = ForecastConfig(
        translation_language="German",
        locations=[
            LocationConfig(name="Primary", translation_language="Spanish"),
            LocationConfig(name="Fallback"),
        ],
        areas=[
            AreaConfig(name="Area", locations=["Primary"], translation_language="French"),
            AreaConfig(name="DefaultArea", locations=["Fallback"]),
        ],
    )

    assert _location_translation_language(config.locations[0], config) == "Spanish"
    assert _location_translation_language(config.locations[1], config) == "German"

    assert _area_translation_language(config.areas[0], config) == "French"
    assert _area_translation_language(config.areas[1], config) == "German"


def test_translation_language_defaults() -> None:
    config = ForecastConfig()
    location = LocationConfig(name="Primary")
    area = AreaConfig(name="Area", locations=["Primary"])

    assert _location_translation_language(location, config) is None
    assert _area_translation_language(area, config) is None

_SOURCE = "**Sunday 31 January:** Rain.\n\n**Monday 1 February:** Dry."
_TRANSLATED = "**Rātapu 31 Hānuere:** He ua.\n\n**Rāhina 1 Pēpuere:** He rā paki."


@pytest.mark.parametrize("bad", [
    "**Rātapu 31 Hānuere:** He ua.",
    _TRANSLATED.replace("Rāhina 1", "Rātapu 31"),
    _TRANSLATED.replace("He rā paki.", ""),
    _TRANSLATED + "\n\n**Rātū 2 Pēpuere:** He ua.",
])
def test_daily_translation_rejects_missing_duplicate_empty_or_extra_days(bad):
    with pytest.raises(ValueError):
        validate_translation_days(_SOURCE, bad)


def test_incomplete_translation_retries_then_falls_back(monkeypatch):
    primary = LLMSettings("unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M", "local", "lmstudio")
    fallback = LLMSettings("other", "local", "lmstudio")
    config = ForecastConfig(translation_llm_fallback="lms:other")
    monkeypatch.setattr(executor, "resolve_llm_settings", lambda *_: fallback)
    monkeypatch.setattr(executor, "_snapshot_prompt", lambda *_: None)
    calls = []

    def generate(prompt, system, settings, *, reasoning, thinking_level, require_complete):
        calls.append((settings.model, reasoning, require_complete))
        return _TRANSLATED if settings is fallback else _TRANSLATED.split("\n")[0]

    monkeypatch.setattr(executor, "generate_forecast_text", generate)
    result, _, used = executor._maybe_translate(_SOURCE, "Māori", config, primary)
    assert result == _TRANSLATED
    assert used is fallback
    assert calls == [(primary.model, {"reasoning_effort": "low"}, True)] * 2 + [
        (fallback.model, None, True),
    ]


@pytest.mark.parametrize(("kind", "level"), [("location", "high"), ("area", "xhigh")])
def test_local_qwen4_forecast_sends_configured_effort(monkeypatch, kind, level):
    settings = LLMSettings("unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M", "local", "lmstudio")
    monkeypatch.setattr(executor, "_snapshot_prompt", lambda *_: None)
    calls = []

    def generate(prompt, system, settings, *, reasoning, **kwargs):
        calls.append(reasoning)
        return _SOURCE

    monkeypatch.setattr(executor, "generate_forecast_text", generate)
    executor._generate_text_with_fallback(
        ForecastConfig(), "forecast", "system", primary_settings=settings,
        primary_choice=None, fallback_choice=None, snapshot_kind=kind,
        snapshot_name="test", operation_label=kind,
        reasoning_enabled=True, reasoning_level=level,
    )
    assert calls == [{"reasoning_effort": level}]
