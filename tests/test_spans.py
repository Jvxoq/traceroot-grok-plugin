from traceroot_grok import spans, transcript


def _turn(*calls):
    return transcript.Turn(
        index=0, user_text="", steps=[transcript.Step(text="", tool_calls=list(calls))]
    )


def _event(ts_ns, name, **fields):
    return {"event": "postToolUse", "ts_ns": ts_ns, "tool_name": name, **fields}


def test_match_by_input_works_when_events_arrive_out_of_order():
    shell_ev = _event(2, "Shell", tool_input={"command": "ls"})
    glob_ev = _event(1, "Glob", tool_input={"glob_pattern": "*"})
    turn = _turn(
        {"name": "Shell", "input": {"command": "ls"}},
        {"name": "Glob", "input": {"glob_pattern": "*"}},
    )
    out = spans.match_tool_events(turn, [glob_ev, shell_ev])
    assert out[(0, 0)] is shell_ev
    assert out[(0, 1)] is glob_ev


def test_match_falls_back_to_tool_name_when_input_differs():
    ev = _event(1, "Shell", tool_input={"command": "pwd"})
    turn = _turn({"name": "Shell", "input": {"command": "ls"}})
    assert spans.match_tool_events(turn, [ev])[(0, 0)] is ev


def test_parallel_same_name_calls_with_unmatched_input_get_no_output():
    # b.py finished first, so end-time order is the reverse of call order.
    b_ev = _event(1, "Read", tool_input="b")
    a_ev = _event(2, "Read", tool_input="a")
    turn = _turn(
        {"name": "Read", "input": {"path": "a.py"}},
        {"name": "Read", "input": {"path": "b.py"}},
    )
    assert spans.match_tool_events(turn, [b_ev, a_ev]) == {}


def test_missing_input_does_not_count_as_a_match():
    no_input = _event(1, "Shell")
    read_ev = _event(2, "Read")
    turn = _turn({"name": "Read", "input": None}, {"name": "Shell", "input": None})
    out = spans.match_tool_events(turn, [no_input, read_ev])
    assert out[(0, 0)] is read_ev
    assert out[(0, 1)] is no_input


def test_match_falls_back_to_position_when_names_differ_but_counts_match():
    ev = _event(1, "Other", tool_input={"x": 1})
    turn = _turn({"name": "Read", "input": {"path": "a"}})
    assert spans.match_tool_events(turn, [ev])[(0, 0)] is ev


def test_unmatched_shell_event_pairs_with_no_call():
    """Which of two Shell calls ran is unknown; the first must not take the output."""
    ev = _event(1, "Shell", tool_input={"command": "whoami"})
    turn = _turn(
        {"name": "Shell", "input": {"command": "ls"}},
        {"name": "Shell", "input": {"command": "pwd"}},
    )

    assert spans.match_tool_events(turn, [ev]) == {}


def test_same_input_goes_to_the_tool_with_the_same_name():
    delete_ev = _event(1, "Delete", tool_input={"path": "a"})
    read_ev = _event(2, "Read", tool_input={"path": "a"})
    calls = [{"name": name, "input": {"path": "a"}} for name in ("Read", "Delete")]

    assert spans.match_tool_events(_turn(*calls), [delete_ev]) == {(0, 1): delete_ev}
    assert spans.match_tool_events(_turn(*calls), [delete_ev, read_ev]) == {
        (0, 0): read_ev,
        (0, 1): delete_ev,
    }
