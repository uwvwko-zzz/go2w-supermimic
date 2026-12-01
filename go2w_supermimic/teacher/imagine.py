"""Course rewards evaluated on SuperMimic's predicted robot state and pose."""
import torch

from go2w_supermimic.core.terrain import TerrainField
from go2w_supermimic.core.world_model import GRAVITY
from .env import GAP_WIDTHS, PLATFORM_HEIGHTS
from .platform import APPROACH, approach_command, gap_lane_cost, landing_probability


class TeacherTerrainField(TerrainField):
  # All course start planes share z=0. Keep state height continuous across edges.
  relative_state_height = False

  @classmethod
  def for_task(cls, env, task, level):
    field = cls.from_env(env, preserve_negative=True)
    origins = env.scene.terrain.terrain_origins
    field.course_origins = origins[:, 1]
    field.flat_y = origins[0, 0, 1]
    field.tile_half_width = env.cfg.scene.terrain.terrain_generator.size[1] / 2
    sizes = PLATFORM_HEIGHTS if task == "platform" else GAP_WIDTHS
    field.sizes = field.h.new_tensor(sizes if level is None else (sizes[level],))
    field.platform = task == "platform"
    return field

  def course(self, pose):
    # Use the initial pose to select a tile and keep it fixed during rollout.
    row = (pose[:, :1] - self.course_origins[:, 0]).abs().argmin(dim=1)
    obstacle = (pose[:, 1] - self.flat_y).abs() >= self.tile_half_width
    return self.course_origins[row], self.sizes[row], obstacle

  def reward_terms(self, terms, course, nxt, next_pose, contacts, survival, command):
    origin, size, obstacle = course
    obstacle = obstacle & approach_command(command)
    x, y = (next_pose[:, :2] - origin[:, :2]).unbind(1)
    relative_height = nxt[:, 0] - origin[:, 2]
    cont = survival * torch.sigmoid((relative_height - .10) / .05)
    in_lane = torch.sigmoid((1.5 - y.abs()) / .08) * torch.sigmoid((x + 1.) / .08)
    cont = cont * torch.where(obstacle, in_lane, 1.)
    terms["terminated"] = 1. - cont
    if self.platform:
      return cont
    offset = torch.stack((x, y, relative_height), dim=1)
    cleared = obstacle * landing_probability(
      offset, APPROACH + size, 0., nxt[:, GRAVITY][:, 2], contacts[:, :4]
    )
    terms["gap_lane_deviation"] = gap_lane_cost(y, next_pose[:, 2], obstacle)
    terms["course_success"] = cleared
    return cont * (1. - cleared)
