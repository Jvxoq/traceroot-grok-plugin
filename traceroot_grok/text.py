"""Helpers shared by the recording hooks and the span builder.

No third-party imports: recording hooks run under plain python3.
"""

from __future__ import annotations

import hashlib
import json

# Token counts on the stop and subagentStop hooks -> span attribute. Each is a total
# for the whole turn. input_tokens includes the cache tokens, as traceroot expects.
TOKEN_ATTRS = {
    "input_tokens": "llm.token_count.prompt",
    "output_tokens": "llm.token_count.completion",
    "cache_read_tokens": "llm.token_count.prompt_details.cache_read",
    "cache_write_tokens": "llm.token_count.prompt_details.cache_write",
    "reasoning_tokens": "llm.token_count.completion_details.reasoning",
}
TOOL_EVENTS = ("postToolUse", "postToolUseFailure")


def event_ns(event: dict) -> int:
    return int(event.get("ts_ns") or 0)


def head(text) -> str:
    """The start of text on one line, at most 200 characters."""
    return " ".join(str(text or "").split())[:200]


def middle_truncate(s, max_chars: int) -> str:
    """Keep the head and tail of s within max_chars, eliding the middle."""
    if s is None:
        return ""
    if not isinstance(s, str):
        s = json.dumps(s, default=str)
    if len(s) <= max_chars:
        return s
    half = max(max_chars, 0) // 2
    tail = s[-half:] if half else ""  # s[-0:] is the whole string
    return f"{s[:half]}\n…[{len(s)} chars, middle elided]…\n{tail}"


def canonical_input(v) -> str:
    """One string per input value: a JSON string and its parsed dict compare equal."""
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except Exception:
            return v
    return json.dumps(v, sort_keys=True, default=str)


def input_hash(v) -> str:
    """Stands in for a tool input too long to keep (see handle_record)."""
    # "surrogatepass": text cut in the middle of an emoji is not valid UTF-8.
    return hashlib.sha256(canonical_input(v).encode(errors="surrogatepass")).hexdigest()
