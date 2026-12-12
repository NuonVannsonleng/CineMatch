"""CineMatch backend package."""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:  # make the standalone `ml` package importable
    sys.path.insert(0, str(_ROOT))
