"""Shared setup for the results-builder test suite.

Nothing here needs the IEEE-CIS dataset, the trained model or a recorded
benchmark run: every test synthesises its own run directory in the harness's
output format and feeds it to the aggregation code. That is deliberate, and for
the same reason the service's own suite is built that way — the runs live in
docs/benchmark_runs/, which is gitignored, so a test that depended on one could
never pass on a fresh clone.
"""
import sys
from pathlib import Path

ANALYSIS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = ANALYSIS_DIR.parent
SERVICE_DIR = REPO_ROOT / "services" / "inference"

# build_results.py sits flat in analysis/ and imports the service's flat modules
# off sys.path, exactly as the service's own conftest.py does. Both directories
# go on the path so the tests can import either side of that boundary.
sys.path.insert(0, str(ANALYSIS_DIR))
sys.path.insert(0, str(SERVICE_DIR))
