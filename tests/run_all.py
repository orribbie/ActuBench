"""Run every test script and summarize.

    python tests/run_all.py [--quick]

--quick skips the synthetic-recovery fits (about 1 minute per motor on 14 cores).
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = [
    ("test_data.py", [], False),
    ("test_stickslip.py", [], False),
    ("test_baseline.py", [], False),
    ("test_actuator.py", [], False),
    ("test_toolkit.py", [], False),
    ("test_synthetic_recovery.py", ["--motor", "rs06"], True),
    ("test_synthetic_recovery.py", ["--motor", "rs03"], True),
]


def main():
    quick = "--quick" in sys.argv
    results = []
    for script, args, slow in TESTS:
        if quick and slow:
            continue
        print(f"\n######## {script} {' '.join(args)}", flush=True)
        t0 = time.time()
        rc = subprocess.call([sys.executable, os.path.join(HERE, script)] + args, cwd=HERE)
        results.append((f"{script} {' '.join(args)}".strip(), rc, time.time() - t0))
    print("\n######## summary")
    for name, rc, dt in results:
        print(f"  {'PASS' if rc == 0 else 'FAIL'}  {name:45s} {dt:6.1f}s")
    sys.exit(1 if any(rc for _, rc, _ in results) else 0)


if __name__ == "__main__":
    main()
