"""Shared child-process helpers for providers."""

from __future__ import annotations

import subprocess


def reap(proc) -> None:
    """Terminate (then kill) and wait for a child, close its pipe. Never raises."""
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=1)
    except (OSError, subprocess.TimeoutExpired):
        pass  # already gone, or unkillable: nothing more we can do
    try:
        proc.stdout.close()
    except (OSError, ValueError, AttributeError):
        pass
