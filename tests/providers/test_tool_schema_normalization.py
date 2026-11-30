"""Tests for per-model outbound tool-schema normalization."""

from __future__ import annotations

from typing import Any

import pytest

from nanobot.providers.anthropic_provider import AnthropicProvider
from nanobot.providers.openai_compat_provider import OpenAICompatProvider
from nanobot.providers.registry import find_by_name
from nanobot.providers.tool_schema import (
    adapt_tool_definitions,
    flatten_null_unions,
    model_lacks_union_type_support,
)


def _mimo_provider(default_model: str = "mimo-v2.6-flash") -> OpenAICompatProvider:
    spec = find_by_name("xiaomi_mimo")
    assert spec is not None
    return OpenAICompatProvider(
        api_key="test-key",
        default_model=default_model,
        spec=spec,
    )


def _build(
    provider: OpenAICompatProvider,
    tools: list[dict[str, Any]] | None,
    model: str | None,
) -> dict[str, Any]:
    return provider._build_kwargs(
        messages=[{"role": "user", "content": "hello"}],
        tools=tools,
        model=model,
        max_tokens=100,
        temperature=0.7,
        reasoning_effort=None,
        tool_choice=None,
    )


def _tool_with_nullable_count() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Look up a value",
            "parameters": {
                "type": "object",
                "properties": {"count": {"type": ["integer", "null"]}},
                "required": ["count"],
            },
        },
    }


def _nullable_count_type(tool: dict[str, Any]) -> object:
    return tool["function"]["parameters"]["properties"]["count"]["type"]


def test_flash_flattens_nullable_types() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "nested",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "count": {"type": ["integer", "null"]},
                        "labels": {
                            "type": "array",
                            "items": {"type": ["string", "null"]},
                        },
                        "nested": {
                            "type": "object",
                            "properties": {"flag": {"type": ["boolean", "null"]}},
                        },
                    },
                },
            },
        },
    ]

    adapted = adapt_tool_definitions(tools, "mimo-v2.6-flash")

    assert adapted is not None
    properties = adapted[0]["function"]["parameters"]["properties"]
    assert properties["count"]["type"] == "integer"
    assert properties["labels"]["items"]["type"] == "string"
    assert properties["nested"]["properties"]["flag"]["type"] == "boolean"
    # Non-nullable schema structure is unchanged.
    assert adapted[0]["function"]["parameters"]["type"] == "object"
    # The caller's cached definitions remain untouched.
    assert tools[0]["function"]["parameters"]["properties"]["count"]["type"] == [
        "integer",
        "null",
    ]


def test_alias_model_is_covered() -> None:
    alias = "xiaomi_mimo/mimo-v2.6-flash[1m]"
    tools = [_tool_with_nullable_count()]

    assert model_lacks_union_type_support(alias) is True
    adapted = adapt_tool_definitions(tools, alias)

    assert adapted is not None
    assert adapted is not tools
    assert _nullable_count_type(adapted[0]) == "integer"
    # A pro alias is not gated and keeps the same object.
    assert model_lacks_union_type_support("xiaomi_mimo/mimo-v2.6-pro") is False
    assert adapt_tool_definitions(tools, "xiaomi_mimo/mimo-v2.6-pro") is tools


@pytest.mark.parametrize(
    "model",
    [
        pytest.param("mimo-v2.6-pro", id="pro"),
        pytest.param("mimo-v2.6-pro-ultraspeed", id="pro-ultraspeed"),
        pytest.param("deepseek-flash", id="deepseek-flash"),
        pytest.param(None, id="none"),
    ],
)
def test_other_models_return_original_tools(model: str | None) -> None:
    tools = [_tool_with_nullable_count()]

    assert adapt_tool_definitions(tools, model) is tools
    # Flash is the contrasting gated case.
    assert adapt_tool_definitions(tools, "mimo-v2.6-flash") is not tools


def test_multi_type_arrays_drop_only_null() -> None:
    node = {
        "multi": {"type": ["integer", "string", "null"]},
        "plain_multi": {"type": ["integer", "string"]},
        "null_only": {"type": ["null"]},
    }

    flatten_null_unions(node)

    assert node["multi"]["type"] == ["integer", "string"]
    assert node["plain_multi"]["type"] == ["integer", "string"]
    assert node["null_only"]["type"] == ["null"]


def test_registry_definitions_are_not_mutated() -> None:
    cached_definitions = [_tool_with_nullable_count()]

    adapted = adapt_tool_definitions(cached_definitions, "mimo-v2.6-flash")

    assert adapted is not None
    assert adapted is not cached_definitions
    assert adapted[0] is not cached_definitions[0]
    assert (
        adapted[0]["function"]["parameters"]
        is not cached_definitions[0]["function"]["parameters"]
    )
    assert _nullable_count_type(adapted[0]) == "integer"
    assert _nullable_count_type(cached_definitions[0]) == ["integer", "null"]


def test_openai_build_kwargs_flattens_for_flash() -> None:
    tools = [_tool_with_nullable_count()]
    provider = _mimo_provider()

    flash_kwargs = _build(provider, tools, "mimo-v2.6-flash")
    pro_kwargs = _build(provider, tools, "mimo-v2.6-pro")

    assert _nullable_count_type(flash_kwargs["tools"][0]) == "integer"
    assert flash_kwargs["tools"] is not tools
    assert _nullable_count_type(pro_kwargs["tools"][0]) == ["integer", "null"]
    assert pro_kwargs["tools"] is tools
    assert _nullable_count_type(tools[0]) == ["integer", "null"]


def test_anthropic_convert_tools_flattens_input_schema() -> None:
    tools = [{**_tool_with_nullable_count(), "cache_control": {"type": "ephemeral"}}]

    flash_tools = AnthropicProvider._convert_tools(tools, "mimo-v2.6-flash")
    pro_tools = AnthropicProvider._convert_tools(tools, "mimo-v2.6-pro")

    assert flash_tools is not None
    assert pro_tools is not None
    flash_schema = flash_tools[0]["input_schema"]
    pro_schema = pro_tools[0]["input_schema"]
    assert flash_schema["properties"]["count"]["type"] == "integer"
    assert flash_tools[0]["cache_control"] == {"type": "ephemeral"}
    assert pro_schema["properties"]["count"]["type"] == ["integer", "null"]
    # The input definitions are never mutated.
    assert tools[0]["function"]["parameters"]["properties"]["count"]["type"] == [
        "integer",
        "null",
    ]
