"""Per-model normalization of outbound tool schemas.

mimo-v2.6-flash falls back to textual <tool_call> XML for any tool parameter
whose JSON Schema ``type`` is an array -- nullable or multi-type alike
(probe 2026-11-30: 0/3 structured calls). pro and pro-ultraspeed are
unaffected. nanobot's own schemas only emit [T, "null"], which is the form
this module normalizes; multi-type arrays supplied by MCP tools are left
untouched.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

# mimo-v2.6-flash and its 1M-context alias; probe 2026-11-30: only flash fails.
_UNION_UNSUPPORTED_MODELS = frozenset({
    "mimo-v2.6-flash",
    "mimo-v2.6-flash[1m]",
})


def model_lacks_union_type_support(model: str | None) -> bool:
    slug = (model or "").strip().lower().rsplit("/", 1)[-1]
    return slug in _UNION_UNSUPPORTED_MODELS


def flatten_null_unions(node: object) -> None:
    """Drop ``"null"`` from ``type`` arrays in place; recurse the whole tree."""
    if isinstance(node, dict):
        kind = node.get("type")
        if isinstance(kind, list):
            non_null = [item for item in kind if item != "null"]
            if non_null and len(non_null) != len(kind):
                node["type"] = non_null[0] if len(non_null) == 1 else non_null
        for value in node.values():
            flatten_null_unions(value)
    elif isinstance(node, list):
        for value in node:
            flatten_null_unions(value)


def adapt_tool_definitions(
    tools: list[dict[str, Any]] | None, model: str | None,
) -> list[dict[str, Any]] | None:
    if tools and model_lacks_union_type_support(model):
        adapted = deepcopy(tools)
        flatten_null_unions(adapted)
        return adapted
    return tools
