"""Train the independent Go2W depth task."""
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OMP_NUM_THREADS", "1")

from go2w_supermimic.vision.train import main

if __name__ == "__main__":
  main()
