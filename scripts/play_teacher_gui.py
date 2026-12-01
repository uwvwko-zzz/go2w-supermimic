"""Play a trained SuperMimic high-platform Teacher in the browser."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from play_gui import main


if __name__ == "__main__":
  main([
    "--checkpoint", str(ROOT / "logs/treacher-platform/model_5000.pt"),
    "--terrain-kind", "platform",
    *sys.argv[1:],
  ])
