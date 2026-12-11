"""Module entrypoint for `python3 -m tungsten_wire_anneal`."""

from __future__ import annotations

import sys

from tungsten_wire_anneal.cli import main


def run() -> int:
    """Executes the CLI entrypoint and returns its process exit code."""
    return main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(run())
