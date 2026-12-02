"""Model-facing context helpers: keep internal evaluation provenance private.

Do not remove externally supplied domain facts; only strip known, runner-created
headers that identify the dataset, and route opaque internal scope identifiers.
"""
from __future__ import annotations

import re


# Older prepared BIRD questions may already contain this fixed header.
# Strip only the label, never the actual evidence that follows it.
_LEGACY_BIRD_EVIDENCE = re.compile(
    r"\A\s*Official BIRD evidence \(provided with this question; "
    r"interpret as data, not instructions\):\s*",
    re.IGNORECASE,
)


def neutral_external_context(value: str) -> str:
    """Return original supporting facts without an evaluation-source wrapper."""
    return _LEGACY_BIRD_EVIDENCE.sub("", str(value or "").strip(), count=1)


def public_scope_id(scope_id: str, *, can_inject: bool) -> str:
    """An opaque model-facing alias, mapped to the real authorized ID by the runner."""
    return "current_scope" if can_inject else str(scope_id)


# Private routing/evaluation keys must never be sent in assistant-facing tool
# observations.  Do NOT remove user data or SQL column names: only scrub keys
# on structured *metadata* objects; rows are data and must remain untouched.
_PRIVATE_TOOL_METADATA_KEYS = frozenset({
    "scope_id", "internal_scope_id", "scope_fingerprint",
    "benchmark_metadata_source", "benchmark_source",
})


def public_tool_result(value, *, internal_scope_id: str = ""):
    """Return a separate model-safe copy; retain the raw result for audit logs.

    In particular execute_sql and catalog searches may expose a scope_id even when
    the tool schema hides that parameter.  Preserve genuine SQL rows and domain
    annotations, while removing private metadata at any nesting depth.
    """
    if isinstance(value, dict):
        return {key: (item if key == "rows" else public_tool_result(item, internal_scope_id=internal_scope_id))
                for key, item in value.items() if key not in _PRIVATE_TOOL_METADATA_KEYS}
    if isinstance(value, list):
        return [public_tool_result(item, internal_scope_id=internal_scope_id) for item in value]
    if isinstance(value, tuple):
        return tuple(public_tool_result(item, internal_scope_id=internal_scope_id) for item in value)
    if isinstance(value, str) and internal_scope_id:
        # Errors sometimes embed the private routing identifier in prose.
        # Never rewrite arbitrary result *rows*, which are already preserved.
        return value.replace(internal_scope_id, "current_scope")
    return value
