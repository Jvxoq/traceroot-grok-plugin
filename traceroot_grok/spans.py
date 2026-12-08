"""Build the backdated span tree for one Grok turn.

Tree:
  AGENT "Grok Turn"        input = user prompt, output = final answer
    LLM  <model>             one per assistant line in the transcript
      TOOL <tool_name>       one per tool_use block, nested under its LLM step
        AGENT "Grok Subagent"   if the call started one, with its own LLM > TOOL tree

The transcript gives the structure, including tool results and thinking on the
shell route. Turn records carry event timing and token totals.
"""

from __future__ import annotations

import json
from collections import deque

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from . import app
from .subagents import is_background, is_over
from .text import (
    TOKEN_ATTRS,
    TOOL_EVENTS,
    canonical_input,
    event_ns,
    input_hash,
    middle_truncate,
)
from .transcript import Step, turn_from_dict

SDK_NAME = "traceroot-grok-plugin"
SDK_VERSION = "0.1.0"  # keep in sync with .grok-plugin/plugin.json

OI: dict[str, str] = {
    "KIND": "openinference.span.kind",
    "INPUT": "input.value",
    "OUTPUT": "output.value",
    "MODEL": "llm.model_name",
    "GEN_MODEL": "gen_ai.response.model",
    "TOOL_NAME": "tool.name",
    "GEN_TOOL": "gen_ai.tool.name",
    "TOOL_CALL_ID": "gen_ai.tool.call.id",
    "SESSION": "session.id",
}


def _span_text(s, max_chars: int) -> str:
    """Cut s to size. Half an emoji becomes "?", or the exporter drops the whole text."""
    return middle_truncate(s, max_chars).encode(errors="replace").decode()


def _same_input(event: dict, call_input) -> bool:
    if call_input is None:
        return False  # a missing input proves nothing
    if (fingerprint := event.get("tool_input_hash")) and fingerprint == input_hash(call_input):
        return True
    # Also for a cut input: a turn built from events holds the same cut copy.
    a = event.get("tool_input")
    return a == call_input or (a is not None and canonical_input(a) == canonical_input(call_input))


def match_tool_events(turn, tool_events: list[dict]) -> dict:
    """Map (step_index, call_index) -> hook event.

    A call with an id (the CLI transcript) pairs only with the event that has
    that tool_use_id. Without an id, every call takes, in
    order, the first unused event with the same name and input, then one with
    the same input alone, as a hook can name a tool differently. Then a call
    still unpaired takes an event by tool name, but only when it is the one
    unpaired call and that is the one unused event with that name. If counts
    then line up, the rest pair by position. Events are sorted by end time,
    which is not call order for tools that ran in parallel, so two same-name
    calls are never paired by name or position: a span with no output beats a
    span with another call's output.
    """
    unused = sorted(tool_events, key=event_ns)
    calls = {(si, ci): c for si, s in enumerate(turn.steps) for ci, c in enumerate(s.tool_calls)}
    out: dict = {}

    def pair(key, i: int) -> None:
        out[key] = unused.pop(i)
        del calls[key]

    for key, c in list(calls.items()):
        if not c.get("id"):
            continue
        same = next((i for i, e in enumerate(unused) if e.get("tool_use_id") == c["id"]), None)
        if same is not None:
            pair(key, same)
        else:
            del calls[key]  # an id never falls back to a guess

    if turn.strict_tool_ids:
        return out

    for any_name in (False, True):
        for key, c in list(calls.items()):
            same = (
                i
                for i, e in enumerate(unused)
                if (any_name or e.get("tool_name") == c.get("name"))
                and _same_input(e, c.get("input"))
            )
            if (i := next(same, None)) is not None:
                pair(key, i)

    names = [c.get("name") for c in calls.values()]
    for key, c in list(calls.items()):
        same = [i for i, e in enumerate(unused) if e.get("tool_name") == c.get("name")]
        if len(same) == 1 and names.count(c.get("name")) == 1:
            pair(key, same[0])

    names = [c.get("name") for c in calls.values()]
    if len(names) == len(unused) == len(set(names)):
        out.update(zip(calls, unused))
    return out


def _tool_times(e: dict | None, floor_ns: int) -> tuple[int, int] | None:
    if not e:
        return None
    end = max(int(e.get("ts_ns") or floor_ns), floor_ns)
    try:
        dur_ns = int(float(e.get("duration") or 0) * 1_000_000)
    except (TypeError, ValueError):
        dur_ns = 0
    return max(end - dur_ns, floor_ns), end


def _usage_attrs(
    usage: dict | None, last_step: bool, running: bool = False, exact: bool = False
) -> dict:
    """Token attributes for one LLM span: the turn's totals on its last step, 0 on the others.

    traceroot sums tokens over spans and estimates them from the text of an LLM
    span that has none, so without the zeros its guesses would add to the real
    totals. With no counts from the app, every span is left to that estimate.
    exact: after a subagent split, 0 is a real count and must be sent.
    The counts come when the turn ends, so a running turn sends 0.
    """
    if running:
        return {TOKEN_ATTRS[k]: 0 for k in ("input_tokens", "output_tokens")}
    counts = {
        k: v for k, v in (usage or {}).items() if type(v) is int and v >= 0 and (exact or v > 0)
    }
    if not counts or (
        not exact and not counts.get("input_tokens") and not counts.get("output_tokens")
    ):
        return {}
    totals = {"input_tokens": 0, "output_tokens": 0}
    if last_step:
        totals.update(counts)
    attrs = {attr: totals[k] for k, attr in TOKEN_ATTRS.items() if k in totals}
    return {**attrs, f"{app.TAG}.usage.scope": "turn"} if last_step else attrs


def _last_text(turn) -> str | None:
    return next((s.text for s in reversed(turn.steps) if s.text), None)


def _task_event(sub: dict) -> dict:
    """Stand in for a Task call's missing postToolUse with what its subagent left."""
    stop = sub["stop"]
    timed = [e for e in sub["events"] if e.get("ts_ns")]
    end_ns = event_ns(stop) or max(map(event_ns, timed), default=0)
    duration = stop.get("duration_ms")
    if not duration and timed:
        duration = (end_ns - min(_tool_times(e, 0)[0] for e in timed)) / 1_000_000
    return {
        "event": "postToolUseFailure" if stop.get("status") == "error" else "postToolUse",
        "ts_ns": end_ns,
        "duration": duration,
        "tool_output": stop.get("summary") or _last_text(turn_from_dict(sub["turn"])),
        "error_message": stop.get("error_message"),
    }


def build_turn_spans(
    tracer,
    ids,
    turn,
    events: list[dict],
    session_id: str,
    model: str,
    status: str,
    stop_ns: int,
    max_chars: int,
    sub: dict | None = None,
    parent=None,
    sub_start_ns: int = 0,
    usage: dict | None = None,
    live: bool = False,
    running: bool = False,
    exact: bool = False,
    cost: float | None = None,
    hold: bool = False,
) -> int:
    """Build one turn's tree. For a subagent, sub is its record and parent its TOOL span.

    live: the trace is not over, so spans that can still change go in ids.unfinished.
    running: this turn itself is not over, and stop_ns is its last sign of life.
    exact: 0 token counts are real (after a subagent split).
    cost: the turn's cost in USD, on its last LLM span.
    hold: no span of this tree goes out yet. A subagent with no Task call to nest under
    would be sent with the turn's start, and a later send could not move it.
    """
    # A subagent's spans are named after the subagent, not after the call that started
    # it: with two calls of one prompt, which call is whose can change between builds.
    prefix = f"sub:{sub['id']}:{turn.index}:" if sub else ""

    def start(place: str, name: str, span_kind: str, start_ns: int, attrs: dict, parent=None):
        span = tracer.start_span(
            name,
            start_time=ids.place(prefix + place, start_ns),
            context=None if parent is None else trace.set_span_in_context(parent),
            attributes={
                OI["KIND"]: span_kind,
                OI["SESSION"]: session_id,
                # Tells the backend which client sent the span.
                "traceroot.sdk.name": SDK_NAME,
                "traceroot.sdk.version": SDK_VERSION,
                **attrs,
            },
        )
        if hold:
            ids.unfinished.add(span.context.span_id)
        return span

    prompt_ev = next((e for e in events if e.get("event") == "beforeSubmitPrompt"), {})
    response_ev = next((e for e in reversed(events) if e.get("event") == "afterAgentResponse"), {})
    tool_events = [e for name in TOOL_EVENTS for e in events if e.get("event") == name]
    matches = match_tool_events(turn, tool_events)

    # Turn start: prompt hook time, else the earliest thing we know about. A tool
    # cannot start before the turn. Events with no time are skipped: 0 is 1970.
    timed = [event_ns(e) for e in events if e.get("ts_ns")]
    tool_starts = [_tool_times(e, 0)[0] for e in tool_events if e.get("ts_ns")]
    start_ns = sub_start_ns or event_ns(prompt_ev) or min([*timed, stop_ns])
    start_ns = min([start_ns, *tool_starts])
    final_ns = max(event_ns(response_ev) or stop_ns, start_ns)

    user_text = turn.user_text or prompt_ev.get("prompt") or ""
    final_text = _last_text(turn) or response_ev.get("text")

    label = app.TAG
    root_attrs = {OI["INPUT"]: _span_text(user_text, max_chars)}
    root_attrs[f"{label}.{'subagent' if sub else 'turn'}.status"] = status or "unknown"
    if sub:
        root_attrs[f"{label}.subagent.id"] = sub["id"]
        root_attrs[f"{label}.subagent.type"] = str(sub["type"] or "unknown")
    else:
        root_attrs[f"tag.{label}"] = True
    if final_text:
        root_attrs[OI["OUTPUT"]] = _span_text(final_text, max_chars)
    root_name = app.SUBAGENT if sub else app.TURN
    root = start("root", root_name, "AGENT", start_ns, root_attrs, parent)
    if live and (running or not sub):
        ids.unfinished.add(root.context.span_id)

    def end(span, end_ns: int) -> None:
        span.end(end_time=max(end_ns, span.start_time))  # a resent span keeps its old start

    model_name = model or app.AGENT
    boundary = extent_ns = start_ns
    input_delta: dict | None = {"role": "user", "content": user_text}

    # Token counts need an LLM span to sit on, also when the transcript has no step.
    thoughts = deque(
        sorted(
            (e for e in events if e.get("event") == "afterAgentThought" and e.get("text")),
            key=event_ns,
        )
    )
    # Every step so far is over, so the next step's start time is certain.
    certain = True
    steps = turn.steps or (
        [Step(final_text or "")] if thoughts or _usage_attrs(usage, True, exact=exact) else []
    )

    def build_child(
        child, parent_span, began_ns: int, t_end: int, at_work: bool, hold: bool = hold
    ) -> int:
        last_ns = max(map(event_ns, child["events"]), default=0)
        model_id = child["model"]
        return build_turn_spans(
            tracer,
            ids,
            turn_from_dict(child["turn"]),
            child["events"],
            session_id,
            model_name if model_id in ("", "unknown", "inherit") else str(model_id),
            child["stop"].get("status") or child["turn"].get("status") or "",
            event_ns(child["stop"]) or max(child.get("end_ns", 0), t_end, last_ns),
            max_chars,
            sub=child,
            parent=parent_span,
            sub_start_ns=began_ns,
            usage=child.get("usage", child["stop"]),
            live=live,
            running=at_work,
            exact=child.get("exact_zeros", exact),
            cost=child.get("cost_total"),
            hold=hold,
        )

    for si, step in enumerate(steps):
        children = [c.get("subagent") for c in step.tool_calls]  # absent in older stored turns
        # The event of a Task in the background only says that it started.
        at_work = [
            bool(live and child and not is_over(child))
            and ((si, ci) not in matches or is_background(step.tool_calls[ci]))
            for ci, child in enumerate(children)
        ]
        step_events = [
            matches.get((si, ci)) or (_task_event(child) if child and not at_work[ci] else {})
            for ci, child in enumerate(children)
        ]
        tool_times = [_tool_times(e, boundary) for e in step_events]
        last_step = si == len(steps) - 1
        # The model finished before its first tool ran.
        no_tools_end = max(final_ns, boundary) if last_step else boundary
        llm_end = min((t[0] for t in tool_times if t), default=no_tools_end)

        output = step.text
        if step.tool_calls:
            calls = [{"name": c["name"], "input": c.get("input")} for c in step.tool_calls]
            output = {"role": "assistant", "content": step.text, "tool_calls": calls}
        llm_attrs = {
            OI["MODEL"]: model_name,
            OI["GEN_MODEL"]: model_name,
            OI["OUTPUT"]: _span_text(output, max_chars),
            **_usage_attrs(usage, last_step, running, exact),
        }
        if last_step and cost is not None:
            llm_attrs["llm.cost.total"] = cost
        if step.thinking:
            llm_attrs[f"{label}.thinking"] = _span_text(step.thinking, max_chars)
        else:
            step_thoughts = []
            if last_step or any(tool_times):
                # The last step takes all that is left: a turn built from events has one step.
                while thoughts and (last_step or event_ns(thoughts[0]) <= llm_end):
                    thought = thoughts.popleft()
                    if last_step or event_ns(thought) >= boundary:
                        step_thoughts.append(thought)
            if step_thoughts:
                llm_attrs[f"{label}.thinking"] = _span_text(
                    "\n".join(e["text"] for e in step_thoughts), max_chars
                )
                durations = [e.get("duration_ms") for e in step_thoughts]
                durations = [
                    v for v in durations if type(v) in (int, float) and 0 <= v < float("inf")
                ]
                if durations:
                    llm_attrs[f"{label}.thinking.duration_ms"] = sum(durations)
        if input_delta:
            llm_attrs[OI["INPUT"]] = _span_text(input_delta, max_chars)
        llm_span = start(f"step:{si}", model_name, "LLM", boundary, llm_attrs, root)
        step_over = not running or not last_step
        # When a subagent began is only known from its Task call's own event.
        if not (certain and step_over) or (running and sub and si == 0):
            ids.unfinished.add(llm_span.context.span_id)

        results = []
        boundary = llm_end
        step_end = llm_end
        for ci, (call, ev, times) in enumerate(zip(step.tool_calls, step_events, tool_times)):
            t_start, t_end = times or (llm_end, llm_end)
            failed = ev.get("event") == "postToolUseFailure"
            tool_id = str(ev.get("tool_use_id") or call.get("id") or "")
            tool_output = ev.get("tool_output")
            child = children[ci]
            if failed:
                tool_output = tool_output or ev.get("error_message") or ev.get("error")
            elif child and not at_work[ci] and not tool_output:
                tool_output = _last_text(turn_from_dict(child["turn"]))
            tool_output = _span_text(tool_output, max_chars)
            tool_attrs = {
                OI["TOOL_NAME"]: call["name"],
                OI["GEN_TOOL"]: call["name"],
                # _span_text keeps a string as is; ApplyPatch input is patch text.
                OI["INPUT"]: _span_text(call.get("input"), max_chars),
                OI["OUTPUT"]: tool_output,
            }
            if tool_id:
                tool_attrs[OI["TOOL_CALL_ID"]] = tool_id
            if ev.get("metadata"):
                tool_attrs["traceroot.span.metadata"] = json.dumps(ev["metadata"])
            place = f"step:{si}:call:{ci}"
            tool_span = start(place, call["name"], "TOOL", t_start, tool_attrs, llm_span)
            if at_work[ci] or not certain or not (ev or step_over):
                ids.unfinished.add(tool_span.context.span_id)
            if failed:
                reason = _span_text(tool_output, 200)
                if ev.get("failure_type"):
                    reason = f"{ev['failure_type']}: {reason}"
                tool_span.set_status(Status(StatusCode.ERROR, reason))
            tool_end = t_end
            if child:
                tool_end = max(t_end, build_child(child, tool_span, t_start, t_end, at_work[ci]))
            end(tool_span, tool_end)
            extent_ns = max(extent_ns, tool_end)
            step_end = max(step_end, tool_end)
            boundary = max(boundary, t_end)
            results.append({"tool_call_id": tool_id, "content": tool_output})

        # A background child extends its parent span without blocking the next step.
        end(llm_span, step_end if turn.strict_tool_ids else boundary)
        certain = certain and step_over
        input_delta = {"role": "tool", "tool_results": results} if results else None

    # Subagents with no sure tool call go straight under the turn.
    for child in getattr(turn, "subagents", None) or []:
        extent_ns = max(
            extent_ns, build_child(child, root, start_ns, start_ns, not is_over(child), live)
        )

    if status == "error":
        reason = (sub or {}).get("error") or f"{root_name} ended with status=error"
        root.set_status(Status(StatusCode.ERROR, reason))
    end_ns = max(stop_ns, final_ns, boundary, extent_ns)
    end(root, end_ns)
    return end_ns
