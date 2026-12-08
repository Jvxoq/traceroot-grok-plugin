"""Check that the worker's packages are importable.

Only the setup command runs this. A hook never needs the third-party packages,
so they stay out of the hook's own path.
"""


def packages_status() -> str:
    """'ready', or the first package that cannot be imported."""
    try:
        import traceroot  # noqa: F401
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (  # noqa: F401
            OTLPSpanExporter,
        )
        from opentelemetry.sdk.trace import TracerProvider  # noqa: F401
    except Exception as e:
        return f"missing {type(e).__name__}: {e}"
    return "ready"
