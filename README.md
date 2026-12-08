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

## Check that it works

No Grok account is needed to run the tests or the replay:

```bash
uv run pytest                          # all checks
uv run pytest tests/test_proof.py -s   # replay 9 recorded Grok runs and print each trace
```

See [docs/PROOF.md](docs/PROOF.md) for what these runs prove and what they do not.

## License

Apache-2.0
