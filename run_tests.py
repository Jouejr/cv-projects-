"""Run the test suite of every project and print one summary.

    python run_tests.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    projects = sorted(p.parent for p in ROOT.glob("Tier */*/tests"))
    failed = 0
    for project in projects:
        # each project has its own run.py / evaluate.py, so each gets its own process
        r = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=project,
                           capture_output=True, text=True)
        lines = r.stdout.strip().splitlines() or r.stderr.strip().splitlines() or ["no output"]
        ok = r.returncode == 0
        summary = next((l for l in reversed(lines) if " passed" in l or " failed" in l), lines[-1])
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {project.name:32s} {summary.strip('= ')}", flush=True)
        if not ok:
            print(r.stdout + r.stderr)
    print(f"\n{len(projects) - failed} of {len(projects)} projects pass")
    return 1 if failed or not projects else 0


if __name__ == "__main__":
    sys.exit(main())
