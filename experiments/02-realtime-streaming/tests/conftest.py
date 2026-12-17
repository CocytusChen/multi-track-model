"""Use a temporary runtime root when the test runner has no configured root."""

import os
from tempfile import TemporaryDirectory

import pytest


def pytest_sessionstart(session):
    if os.environ.get("RTSTREAM_ROOT"):
        return
    directory = TemporaryDirectory(prefix="rtstream-tests-")
    environment = pytest.MonkeyPatch()
    environment.setenv("RTSTREAM_ROOT", directory.name)
    session.config.add_cleanup(directory.cleanup)
    session.config.add_cleanup(environment.undo)
