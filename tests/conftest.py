"""Test session settings.

TORENIA_REQUIRE_ALL_TESTS=1 turns any skipped test into a failed run, so that a job meant to run every test (the
model and training tests included) cannot pass while some of them silently skip.
"""

from __future__ import annotations

import os

import pytest


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Fail the run when every test was required and some were skipped."""
    if os.environ.get("TORENIA_REQUIRE_ALL_TESTS") != "1":
        return

    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is None:
        return

    skipped = reporter.stats.get("skipped", [])
    if skipped and exitstatus == 0:
        reporter.write("\n")
        reporter.write_line(f"TORENIA_REQUIRE_ALL_TESTS=1: {len(skipped)} skipped tests fail the run", red=True)
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
