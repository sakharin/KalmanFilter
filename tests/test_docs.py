import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
GUIDE = ROOT / "docs" / "kalman_filter.md"


def python_blocks():
    if not GUIDE.exists():
        return []
    return re.findall(r"^```python\n(.*?)^```$", GUIDE.read_text(), re.M | re.S)


def test_guide_has_examples():
    assert len(python_blocks()) >= 4


@pytest.mark.parametrize("code", python_blocks())
def test_guide_example_runs_on_its_own(code):
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={"PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
