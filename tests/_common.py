"""Shared helpers for the test scripts. Each test_*.py is a plain script (no pytest needed):

    python tests/test_data.py

and exits non-zero if any check fails. tests/run_all.py runs them all.
"""
import os
import sys

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(TEST_DIR)
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)


class Checker:
    """Collects named pass/fail checks and prints a summary."""

    def __init__(self, name):
        self.name = name
        self.results = []

    def check(self, label, ok, detail=""):
        ok = bool(ok)
        self.results.append((label, ok, detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""),
              flush=True)
        return ok

    def finish(self):
        n_fail = sum(not ok for _, ok, _ in self.results)
        print(f"== {self.name}: {len(self.results) - n_fail}/{len(self.results)} checks passed"
              + ("" if n_fail == 0 else f", {n_fail} FAILED"), flush=True)
        sys.exit(1 if n_fail else 0)
