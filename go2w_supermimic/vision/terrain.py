"""Vision-only high platforms; keep the six-column blind course ABI intact."""
from dataclasses import dataclass
import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import TerrainOutput, TerrainGeometry
from go2w_supermimic.env.terrain import CourseCfg

from .config import PLATFORM_EDGE, PLATFORM_HEIGHTS
TASK_CONTRACT = 'vision-platform5cm-stairs25-supported-ascent-v9'
BASE_CONTACT_THRESHOLD = 100.


@dataclass
class HighPlatformCfg(CourseCfg):
  kind: str = 'platform'
  platform_heights: tuple[float, ...] = PLATFORM_HEIGHTS

  def function(self, difficulty, spec, rng):
    h = self.platform_heights[min(len(self.platform_heights) - 1, max(0, round(difficulty * self.difficulty_steps)))]
    sx, sy = self.size
    body = spec.body('terrain')
    geoms = []
    def box(pos, size):
      geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size)
      geoms.append(TerrainGeometry(geom=geom, color=(.45,.45,.40,1.)))
    box((sx/2, sy/2, -.1), (sx/2, sy/2, .1))
    # Two broad solid landings around a 3 m central approach. No intermediate
    # risers: 60 cm means one vertical face, not a sum of smaller stairs.
    spawn = sx/2 if self.bidirectional else 1.
    start = spawn + 1.5
    box(((start+sx)/2, sy/2, h/2), ((sx-start)/2, sy/2, h/2))
    if self.bidirectional:
      end = spawn - 1.5
      box((end/2, sy/2, h/2), (end/2, sy/2, h/2))
    return TerrainOutput(origin=np.array([spawn, sy/2, 0.]), geometries=geoms)


@dataclass
class DownPlatformCfg(HighPlatformCfg):
  kind: str = 'platform_down'

  def function(self, difficulty, spec, rng):
    height = self.platform_heights[min(len(self.platform_heights) - 1, max(0, round(difficulty * self.difficulty_steps)))]
    sx, sy = self.size
    body = spec.body('terrain')
    ground = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                           pos=(sx / 2, sy / 2, -.1), size=(sx / 2, sy / 2, .1))
    platform = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                             pos=(sx / 2, sy / 2, height / 2),
                             size=(PLATFORM_EDGE, sy / 2, height / 2))
    return TerrainOutput(origin=np.array([sx / 2, sy / 2, height]),
                         geometries=[TerrainGeometry(geom=g, color=(.45,.45,.40,1.))
                                     for g in (ground, platform)])
