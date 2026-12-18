"""Run only self-play training/evaluation with the frozen all-vehicle bridge."""
from pathlib import Path
import os,runpy,sys
from unittest.mock import patch
import local04
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    sys.argv.pop(0)
    with patch.object(local04,'root',ROOT):
        local04.activate()
        os.chdir(ROOT)
        if sys.argv[0]=='-':
            exec(sys.stdin.read())
        else:
            runpy.run_path(sys.argv[0],run_name='__main__')
