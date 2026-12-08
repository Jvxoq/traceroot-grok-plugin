"""Shared checks for the subagents in a turn."""


def is_spawn_name(name) -> bool:
    """True for a tool that starts a subagent: Task or the shell route's names for it."""
    return name in ("Task", "task", "spawn_subagent")


def is_background(call: dict) -> bool:
    """True if this tool call started a subagent that can outlive the turn."""
    args = call.get("input")
    if not isinstance(args, dict) or not is_spawn_name(call.get("name")):
        return False
    run = args.get("run_in_background")
    # The Grok CLI spawns subagents in the background unless told otherwise.
    return run is True or (call["name"] != "Task" and run is None)


def is_over(child: dict) -> bool:
    """True if a linked subagent has finished."""
    return bool(child.get("over"))
