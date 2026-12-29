import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))
os.environ.setdefault("MODEL_NAME", "google-cloud/claude-opus-5-5")
os.environ.setdefault("OPENAI_API_KEY", "offline-test-key")
