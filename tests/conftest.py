import os
import sys
from pathlib import Path

# Must be set before any eval_harness imports trigger Settings()
os.environ.setdefault("ANTHROPIC_API_KEY", "test-key-not-real")

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
