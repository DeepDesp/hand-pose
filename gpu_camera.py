"""Run with a CUDA-enabled Python, reusing the local lightweight installation."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent/'.venv/Lib/site-packages'))

if __name__=='__main__':
    from hand import run
    run('0',gpu=True)
