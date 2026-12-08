# traceroot-grok-plugin

Sends one [traceroot](https://traceroot.ai) trace for every Grok CLI turn.
A trace holds the prompt, each model step, each tool call with its result, subagents, token counts and errors.

## Install

```bash
grok plugin install traceroot-ai/traceroot-grok-plugin --trust
export TRACEROOT_GROK_API_KEY=<your traceroot key>
```

Then use `grok` as usual. Open traceroot to see the traces.

## Headless runs and CI

Do these when you build the machine image, not in the job:

```bash
python3 hooks/traceroot_setup.py   # downloads the worker's packages, prints "ready"
```

Then run the job with a longer end-of-session wait. Grok gives the last hook only 1.5 s by default.

```bash
export GROK_SESSION_END_HOOKS_TIMEOUT_MS=10000
grok --no-auto-update -p "Fix the failing test" --always-approve
```

If `~/.grok` is read-only, set `GROK_HOME` to a folder you can write to.
The hooks need only plain `python3` (3.9 or newer). The worker needs Python 3.11 or newer, and `uv` installs it.

## Settings

| Setting | Meaning |
|---|---|
| `TRACEROOT_GROK_API_KEY` | Your traceroot key |
| `TRACEROOT_GROK_HOST_URL` | Self-hosted traceroot. Default is `https://app.traceroot.ai` |
| `TRACEROOT_ENABLED=false` | Turn tracing off |
| `TRACEROOT_PLUGIN_DEBUG=true` | Write `debug.log` in the state folder |

The same values can sit in `~/.grok/traceroot.json`.

## How it works

Hooks only save a small note and wake a background worker. They never slow down or change a Grok run.
The worker builds the spans and sends them to traceroot over OTLP/HTTP.
Anything that fails to send stays on disk for 7 days and goes out on the next run.

## What you trust when you install

Grok runs a plugin's hooks only after you trust it, and `--trust` does that.
Hooks run as your user, outside Grok's sandbox.
This plugin has 9 hook entries in [`hooks/grok-hooks.json`](hooks/grok-hooks.json).
Each one runs `python3 hooks/traceroot_hook.py`, which saves a small note under the state folder (`~/.grok/state/traceroot`) and starts a background worker.
The worker reads Grok's transcript files and sends spans to your traceroot host.
It writes nothing back into Grok, and the hooks fail open: they always exit 0, so a tracing error never stops Grok.
The source is in [`traceroot_grok/`](traceroot_grok/).

## Sending and retries

The worker sends each finished step right away and the turn's root span last.
A send that traceroot rejects, or one that cannot connect, stays on disk for 7 days.
The next `grok` run in the same home folder sends it again with the same span ids, so nothing shows up twice.
A run killed with SIGKILL runs no end hook, so its next run finishes the turn and marks it `unknown`.
Set `TRACEROOT_PLUGIN_DEBUG=true` to see these steps in `debug.log`.

## Privacy

Your traceroot host receives what appears in the traces: prompts, the model's answers, tool inputs and outputs (these can hold commands and file contents), model names, token counts, and the git repo and branch.
Long values are cut in the middle at 20000 characters. Change this with `TRACEROOT_PLUGIN_MAX_CHARS`.
If your tools handle secrets, their inputs and outputs are part of the trace.
Set `TRACEROOT_ENABLED=false` to turn tracing off.

## Check that it works

No Grok account is needed to run the tests or the replay:

```bash
uv run pytest                          # all checks
uv run pytest tests/test_proof.py -s   # replay 9 recorded Grok runs and print each trace
```

See [docs/PROOF.md](docs/PROOF.md) for what these runs prove and what they do not.

## License

Apache-2.0
