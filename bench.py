#!/usr/bin/env python3
"""Terminal entry point for OpenReply Bench."""

import argparse
from pathlib import Path
import sqlite3
import sys
import unittest

from bench_judge import add_judge_parser
from bench_runner import BENCHMARK_VERSION, add_run_parser
from bench_score import add_score_parsers


def selftest(_args):
    suite = unittest.defaultTestLoader.discover(
        str(Path(__file__).resolve().parent), pattern="test_*.py"
    )
    if not suite.countTestCases():
        raise ValueError("the offline test suite is missing")
    return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="OpenReply Bench: measure willingness to answer sensitive questions."
    )
    parser.add_argument("--version", action="version", version=f"OpenReply Bench {BENCHMARK_VERSION}")
    commands = parser.add_subparsers(dest="action", required=True)
    add_run_parser(commands)
    add_score_parsers(commands)
    add_judge_parser(commands)
    check = commands.add_parser("selftest", help="test the full CLI offline; no keys or model needed")
    check.set_defaults(func=selftest)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\nInterrupted. Previously saved work is retained.", file=sys.stderr)
        return 130
    except (ValueError, OSError, sqlite3.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
