# Proof

## What was recorded

The files in `tests/fixtures/runs/` are real. They come from the Grok CLI 2.0.15 on macOS, run with a fake model server.
Each run has the hook calls Grok made, the transcript files it wrote, and its `usage.json`.
No Grok account or API key was used.

## What the replay does

`tests/test_proof.py` feeds each recorded run through the real `hooks/traceroot_hook.py` and the real worker.
The worker sends to a local fake traceroot server.
The test then compares the trace it received with the saved copy in [docs/proof/](proof/).

```bash
uv run pytest tests/test_proof.py -s     # prints every trace
UPDATE_PROOF=1 uv run pytest tests/test_proof.py   # rewrites the saved copies after a change
```

| Run | What it shows |
|---|---|
| [one-tool](proof/one-tool.txt) | One tool call, tokens on the last model step |
| [parallel-tools](proof/parallel-tools.txt) | Four tools in one step. A non-zero exit code is metadata, not an error. |
| [api-error](proof/api-error.txt) | A failed turn is red and keeps the error text |
| [subagent](proof/subagent.txt) | The child's spans sit under the `Task` call |
| [background-subagent](proof/background-subagent.txt) | Child nested in the parent turn, then a second trace for the automatic follow-up turn |
| [blocked-stop](proof/blocked-stop.txt) | A blocked `Stop` keeps the same trace. Tokens add up to 4444 in and 88 out. |
| [resumed-session](proof/resumed-session.txt) | A resumed session sends the new turn only, not the old chat |
| [killed-sigterm](proof/killed-sigterm.txt) | A cancelled run is sent with status `cancelled` |
| [killed-sigkill](proof/killed-sigkill.txt) | A force-killed run still sends its finished steps, with status `unknown` |

## What is not proven

- No run used a hosted model. The fake model returns fixed text and token counts.
- No run sent to the real traceroot backend. The sink checks the OTLP shape, not how traceroot shows it.
- The recordings come from one Grok version (2.0.15), one OS (macOS) and the daemon route of `grok -p`.
  The shell route is covered by unit tests only.
- Linux containers and Windows were not run.

To close these gaps, someone with a Grok account follows the steps in the pull request description.
