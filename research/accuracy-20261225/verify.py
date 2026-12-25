"""Run the four independent research unit-test suites, without any media."""
from pathlib import Path
import os
import subprocess
import sys

base = Path(__file__).resolve().parent
env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
suites = ("audio", "geometry", "optical", "state")
for suite in suites:
    print(f"== {suite} ==", flush=True)
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-p", "test_*.py"],
                   cwd=base / suite, env=env, check=True)
print("All four suites passed.", flush=True)
