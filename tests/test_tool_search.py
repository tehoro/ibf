"""Regression checks for model-chosen impact-context search calls."""

import json
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest
import requests
from openai.types.chat import ChatCompletionMessage
from pydantic import ValidationError

from ibf.api import tool_search
from ibf.api.context_research import ContextResearchError
from ibf.config import ForecastConfig
from ibf.llm import LLMSettings


def _message(calls=()):
    return ChatCompletionMessage(
        role="assistant",
        content="Done" if not calls else None,
        tool_calls=list(calls) or None,
    )


def _call(call_id, query):
    return {
        "type": "function",
        "id": call_id,
        "function": {
            "name": "web_search",
            "arguments": json.dumps({"query": query, "bucket": "exposure"}),
        },
    }


def _lookup(tmp_path):
    return tool_search.research_with_tools(
        LLMSettings("qwen", "local", "lmstudio", base_url="http://localhost:8000/v1"),
        "Ōtaki",
        "location",
        (),
        "Ōtaki, New Zealand",
        datetime(2026, 12, 6, tzinfo=timezone.utc),
        None,
        tmp_path,
    )


def _model(monkeypatch, messages):
    monkeypatch.setattr(tool_search, "_validate_lm_studio_model", lambda *args: None)
    client = MagicMock()
    monkeypatch.setattr(tool_search, "OpenAI", lambda **kwargs: client)
    chat = client.__enter__.return_value.chat.completions.create
    chat.side_effect = [MagicMock(choices=[MagicMock(message=m)]) for m in messages]
    return chat


def test_parallel_search_feedback_and_unicode_evidence(monkeypatch, tmp_path):
    chat = _model(
        monkeypatch,
        [
            _message([_call("a", "Ōtaki river"), _call("b", "Ōtaki river")]),
            _message(),
        ],
    )
    entry = "Title: Ōtaki River\nURL: https://example.org/river\nPublished: N/A\nHighlights:\nŌtaki\u2028floodplain."
    packet = {"id": 1, "result": {"content": [{"type": "text", "text": entry}]}}
    response = requests.Response()
    response.status_code = 200
    response.headers["Content-Type"] = "text/event-stream"
    response._content = (
        "data: " + json.dumps(packet, ensure_ascii=False) + "\n\n"
    ).encode()
    search = MagicMock(return_value=response)
    monkeypatch.setattr(tool_search.requests, "post", search)
    research = _lookup(tmp_path)
    search.assert_called_once()
    assert (
        search.call_args.kwargs["json"]["params"]["arguments"]["query"] == "Ōtaki river"
    )
    assert [
        m["tool_call_id"]
        for m in chat.call_args.kwargs["messages"]
        if m["role"] == "tool"
    ] == ["a", "b"]
    assert research.evidence[0].passages == ["Ōtaki\u2028floodplain."]
    assert json.loads(research.evidence_paths[0].read_text())["query"] == "Ōtaki river"


def test_ungrounded_model_reply_fails_closed(monkeypatch, tmp_path):
    _model(monkeypatch, [_message()])
    with pytest.raises(ContextResearchError, match="no usable evidence"):
        _lookup(tmp_path)


def test_tool_search_requires_explicit_local_model():
    with pytest.raises(ValidationError, match="lms:"):
        ForecastConfig(context_provider="tool-search")


def test_model_cannot_exceed_search_budget_in_one_turn(monkeypatch, tmp_path):
    calls = [_call(str(i), f"query {i}") for i in range(tool_search.MAX_SEARCHES + 2)]
    _model(monkeypatch, [_message(calls)])
    search = MagicMock(return_value=[])
    monkeypatch.setattr(tool_search, "_exa_search", search)
    with pytest.raises(ContextResearchError, match="no usable evidence"):
        _lookup(tmp_path)
    assert search.call_count == tool_search.MAX_SEARCHES
