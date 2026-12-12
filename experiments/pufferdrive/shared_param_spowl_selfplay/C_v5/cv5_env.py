"""The native C_v4 self-play environment with C_v5-local build and split metadata."""
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
from C_v4 import environment as cv4_env
from C_v4.environment import CV4Collector


class CV5Env(cv4_env.CV4Env):
    def __init__(self, *args, **kwargs):
        # The legacy environment writes its compiled bridge and split manifest at ROOT.
        # Both paths are resolved synchronously during construction.
        with patch.object(cv4_env, "ROOT", HERE):
            super().__init__(*args, **kwargs)
