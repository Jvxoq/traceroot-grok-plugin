"""Read one Grok daemon turn from its transcript, tool hooks, and usage file.

Byte offsets delimit the turn. The transcript has neither times nor tool results.
These readers do no state writes or network calls and run on plain Python.
"""

from __future__ import annotations

import json
from pathlib import Path

from .grok_transcript import Update
from .text import TOKEN_ATTRS, middle_truncate
from .transcript import Turn, assistant_step, user_text

_USAGE_FIELDS = dict(
    zip(
        TOKEN_ATTRS,
        (
            "inputTokens",
            "outputTokens",
            "cachedReadTokens",
            "cacheCreationTokens",
            "reasoningTokens",
        ),
    )
)


def _object(value) -> dict:
    return value if isinstance(value, dict) else {}


def _json(raw):
    try:
        return json.loads(raw)
    except (TypeError, ValueError, RecursionError):
        return None


def _records(path, start: int, end: int | None):
    if path is None or type(start) is not int or start < 0:
        return
    try:
        with open(path, "rb") as file:
            size = file.seek(0, 2)
            limit = size if end is None else min(end, size)
            if limit <= start:
                return
            if start:
                file.seek(start - 1)
                if file.read(1) != b"\n":
                    # The preceding range ended in the middle of this line.
                    file.readline(limit - file.tell())
            else:
                file.seek(start)
            while file.tell() < limit:
                raw = file.readline(limit - file.tell())
                if not raw.endswith(b"\n"):
                    break
                record = _json(raw.decode("utf-8", errors="replace"))
                if isinstance(record, dict):
                    yield record
    except (OSError, TypeError, ValueError, OverflowError):
        return


def _usage(path, turn_id: str) -> tuple[dict, str]:
    if path is None or not turn_id:
        return {}, ""
    try:
        data = _object(_json(Path(path).read_bytes()))
    except (OSError, TypeError, ValueError):
        return {}, ""
    rows = data.get("turns")
    if not isinstance(rows, list):
        return {}, ""
    direct_ids = {turn_id, f"failed:{turn_id}", f"unfinished:{turn_id}"}
    extra_prefix = f"usage:{turn_id}:"
    counts: dict = {}
    model = ""
    seen = set()
    for value in rows:
        row = _object(value)
        row_id = row.get("turnId")
        if not isinstance(row_id, str) or row_id in seen:
            continue
        direct = row_id in direct_ids
        if not direct and not row_id.startswith(extra_prefix):
            continue
        seen.add(row_id)
        for key, field in _USAGE_FIELDS.items():
            n = row.get(field)
            if type(n) is int and 0 <= n <= 2**63 - 1 - counts.get(key, 0):
                counts[key] = counts.get(key, 0) + n
        name = row.get("primaryModelId")
        if isinstance(name, str) and name and (direct or not model):
            model = name
    return counts, model


def read_updates(
    path,
    start: int = 0,
    end: int | None = None,
    *,
    events=(),
    usage_path=None,
    turn_id: str = "",
    ended: bool = False,
) -> Update:
    """Read the complete messages in [start, end), plus matching results and counts."""
    out = Update(complete=ended)
    prompt = None
    steps = []
    for rec in _records(path, start, end):
        role = rec.get("role")
        if role == "user" and prompt is None:
            text = user_text(rec)
            if not text.startswith("Stop hook feedback:"):
                prompt = text
        elif role == "assistant":
            steps.append(assistant_step(rec, keep_ids=True))
    if prompt is not None or steps:
        out.turn = Turn(0, prompt or "", steps, ended=ended, strict_tool_ids=True)
        out.answer = next((step.text for step in reversed(steps) if step.text), "")
        ids = {call["id"] for step in steps for call in step.tool_calls if "id" in call}
        out.events = [event for event in events if event.get("tool_use_id") in ids]
    if ended:
        out.usage, out.model = _usage(usage_path, turn_id)
    return out


def _shell_output(result: dict):
    prompt = _object(_json(result.get("output_for_prompt")))
    if isinstance(prompt.get("output"), str):
        return prompt["output"]
    output = result.get("output")
    if isinstance(output, list):
        try:
            return bytes(output).decode("utf-8", errors="replace")
        except (TypeError, ValueError, OverflowError):
            return ""
    return output if isinstance(output, str) else None


def _subagent_answer(success: dict) -> str | None:
    steps = success.get("conversationSteps")
    if isinstance(steps, list):
        for step in reversed(steps):
            answer = _object(_object(step).get("assistantMessage")).get("text")
            if isinstance(answer, str) and answer:
                return answer
    return None


def tool_event(payload: dict, *, failed: bool, ts_ns: int, max_chars: int) -> dict | None:
    """Normalize one tool result. Preserve its id for a strict transcript join."""
    tool_id = payload.get("toolUseId") or payload.get("tool_use_id")
    if not isinstance(tool_id, str) or not tool_id:
        return None
    raw = payload.get("toolResult", payload.get("tool_response"))
    result = _object(raw)
    output = raw
    exit_code = None
    child_id = ""
    if result.get("type") == "Bash":
        output = _shell_output(result)
        exit_code = result.get("exit_code")
    elif isinstance(_object(result.get("FileContent")).get("content"), str):
        output = result["FileContent"]["content"]
    else:
        success = _object(result.get("success"))
        if isinstance(success.get("agentId"), str) and success["agentId"]:
            child_id = success["agentId"]
            output = _subagent_answer(success)

    duration = payload.get("durationMs", payload.get("duration_ms"))
    reason = payload.get("error") or payload.get("error_message")
    event = {
        "event": "postToolUseFailure" if failed else "postToolUse",
        "tool_use_id": tool_id,
        "ts_ns": ts_ns,
        "duration": duration if type(duration) in (int, float) and 0 <= duration < 10**15 else 0,
    }
    if failed and reason is not None:
        output = reason
    try:
        event["tool_output"] = middle_truncate(output, max_chars)
    except (TypeError, ValueError, RecursionError):
        event["tool_output"] = ""
    if type(exit_code) is int:
        event["metadata"] = {"exit_code": exit_code}
    if child_id:
        event["subagent_id"] = child_id
    return event
