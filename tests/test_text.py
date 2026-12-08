import pytest

from traceroot_grok.text import middle_truncate

LONG = "HEAD" + "m" * 100 + "TAIL"


@pytest.mark.parametrize("limit", [-5, 0, 1])
def test_tiny_limit_never_returns_input(limit):
    """A limit of 0 or 1 once returned the whole text, so nothing was cut."""
    out = middle_truncate(LONG, limit)

    assert (LONG in out, "TAIL" in out) == (False, False)
