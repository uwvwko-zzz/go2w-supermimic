"""Camera contract saved in every vision checkpoint (provisional mount, not calibrated hardware)."""
from dataclasses import asdict, dataclass
import math

PLATFORM_HEIGHTS = (.10, .20, .30, .40, .50, .60)
VISION_PLATFORM_HEIGHTS = tuple(cm / 100 for cm in range(10, 61, 5))
PLATFORM_EDGE = 1.5
VISION_KINDS = ('flat', 'up', 'down', 'platform', 'slope', 'rubble', 'platform_down')
VISION_MAX_SLOPE_DEG = 20.
VISION_STEP_HEIGHTS = (.02, .04, .08, .12, .16, .20, .25)

VISION_LEVELS = len(VISION_PLATFORM_HEIGHTS)
VISION_LEVEL_COUNTS = {kind: (
  len(VISION_STEP_HEIGHTS) if kind in ('up', 'down') else
  VISION_LEVELS if kind in ('platform', 'platform_down') else 6
) for kind in VISION_KINDS}


@dataclass(frozen=True)
class DepthConfig:
  width: int = 32
  height: int = 18
  fovy_deg: float = 60.
  pitch_down_deg: float = 20.
  position: tuple = (.32, 0., .08)
  near: float = .1
  far: float = 4.
  noise_std: float = .003
  dropout: float = .002

  def __post_init__(self):
    if self.width < 4 or self.height < 4 or not 0 < self.fovy_deg < 170:
      raise ValueError('Invalid depth resolution/FOV')
    if not 0 < self.near < self.far or self.noise_std < 0 or not 0 <= self.dropout < 1:
      raise ValueError('Invalid depth range/noise')
    if len(self.position) != 3 or not all(math.isfinite(x) for x in (*self.position, self.pitch_down_deg)):
      raise ValueError('Invalid camera mount')

  def to_dict(self):
    return asdict(self)
