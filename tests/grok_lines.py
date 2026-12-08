"""Transcript lines and files in the shape the Grok CLI's own source code writes them.

No live CLI run made these. They follow the Rust types in the CLI's public repo: the
envelope, the ids in _meta, the tool call fields, turn_completed and meta.json.
"""

import json
import os
from datetime import UTC, datetime

SID = "s1"
TID = "turn-1"
MODEL = "grok-code"


def _line(at, body, method="session/update", sid=SID, **meta):
    meta = {"eventId": "e", "agentTimestampMs": at // 10**6, **meta}
    return {
        "timestamp": at // 10**9,
        "method": method,
        "params": {"sessionId": sid, "update": body, "_meta": meta},
    }


def _agent(at, body, turn, started):
    # started is the model call's start, which all lines of one step share.
    return _line(at, body, promptId=turn, streamStartMs=started, totalTokens=10)


def user(at, text="Do the work.", index=0, model=MODEL):
    """One prompt block. index=None is text typed while a turn runs."""
    meta = {"modelId": model} if index is None else {"modelId": model, "promptIndex": index}
    content = {"type": "text", "text": text}
    body = {"sessionUpdate": "user_message_chunk", "content": content, "_meta": meta}
    return _line(at, body)


def says(at, text, started=1, turn=TID, kind="agent_message_chunk"):
    content = {"type": "text", "text": text}
    return _agent(at, {"sessionUpdate": kind, "content": content}, turn, started)


def thinks(at, text, started=1, turn=TID):
    return says(at, text, started, turn, "agent_thought_chunk")


def call(at, cid, name="read_file", started=1, turn=TID, **args):
    """The first line of a tool call: the model's own name and arguments."""
    body = {
        "sessionUpdate": "tool_call",
        "toolCallId": cid,
        "title": name,
        "status": "pending",
        "rawInput": args,
        "_meta": {"x.ai/tool": {"name": name}},
    }
    return _agent(at, body, turn, started)


def result(at, cid, text="", raw=None, failed=False, started=1, turn=TID):
    """The line that ends a tool call. A denied call has text and no raw output."""
    body = {
        "sessionUpdate": "tool_call_update",
        "toolCallId": cid,
        "status": "failed" if failed else "completed",
    }
    if text:
        body["content"] = [{"type": "content", "content": {"type": "text", "text": text}}]
    if raw is not None:
        body["rawOutput"] = raw
    return _agent(at, body, turn, started)


def _xai(at, body, **meta):
    return _line(at, body, "_x.ai/session/update", **meta)


def done(at, turn=TID, stop="end_turn", error=None, cancel=None, **usage):
    """turn_completed. usage takes the CLI's own names, like inputTokens=100."""
    body = {"sessionUpdate": "turn_completed", "prompt_id": turn, "stop_reason": stop}
    if error:
        body["error_kind"] = error
    if usage:
        body["usage"] = usage
    return _xai(at, body, **({"cancellationCategory": cancel} if cancel else {}))


def spawned(at, sub="sub-1", child="child-1", turn=TID, **over):
    body = {
        "sessionUpdate": "subagent_spawned",
        "subagent_id": sub,
        "child_session_id": child,
        "parent_session_id": SID,
        "parent_prompt_id": turn,
        "subagent_type": "explore",
        "description": "look",
        **over,
    }
    return _xai(at, body)


def started_raw(sub="sub-1"):
    """What a spawn_subagent call gives back at once for a background subagent."""
    text = f"Subagent started in background.\nsubagent_id: {sub}\ndescription: look"
    return {"type": "Text", "text": text}


def finished_raw(sub="sub-1", output="found it"):
    """What a spawn_subagent call gives back when it waited for the subagent."""
    return {"type": "SubagentCompleted", "output": output, "subagent_id": sub}


def iso(at):
    when = datetime.fromtimestamp(at // 10**9, UTC)
    return f"{when:%Y-%m-%dT%H:%M:%S}.{at % 10**9:09d}Z"


def transcript(home, session=SID, folder="%2Frepo"):
    return home / "sessions" / folder / session / "updates.jsonl"


def append(path, *lines, mtime=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.writelines(json.dumps(line) + "\n" for line in lines)
    if mtime:
        os.utime(path, ns=(mtime, mtime))


def save_meta(home, started_at, sub="sub-1", child="child-1", status="completed", **over):
    """The parent's record of one subagent. The CLI rewrites it when the subagent ends."""
    meta = {
        "subagent_id": sub,
        "parent_session_id": SID,
        "child_session_id": child,
        "subagent_type": "explore",
        "description": "look",
        "prompt": "Look around.",
        "status": status,
        "started_at": iso(started_at),
        "effective_model_id": "grok-mini",
        **over,
    }
    path = transcript(home).parent / "subagents" / sub / "meta.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta))
